#include "qvac_grid/layers/layer_boundary/construction.h"
#include "qvac_grid/model_executor/forward_batch.h"
#include "qvac_grid/distributed/nccl_group.h"
#include "qvac_grid/entrypoints/http_json.h"
#include <ATen/Parallel.h>
#include <iostream>
using namespace qvac_grid;
using namespace qvac_grid::layer_boundary;
using V = json::Value;
V run(const V& c) {
  auto n = [&](const char* k) { return int(c.at(k).number()); };
  auto f = [&](const char* k) { return c.at(k).boolean(); };
  V::Array events, paths, selections;
  StageConstruction options;
  options.enters_stack=f("enter"); options.is_branch=f("branch");
  options.terminal=f("terminal"); options.finishes_directly=f("direct");
  options.has_row_transport=f("transport"); options.writes_at_handoff=f("handoff");
  options.exit_config.tp_size=n("width");
  options.exit_config.post_experts_single_sum=true;
  options.variants.attn_tp_size=n("width");
  int active=0;
  options.variants.sp_active=[&](const auto&) {return active & 1;};
  options.variants.input_scattered=[&](const auto&) {return active & 2;};
  options.variants.batch_shards_over_cp=[&](const auto&) {return active & 4;};
  auto group=NcclGroup::create_process_group(0,0,1,ncclUniqueId{});
  options.boundary.resolve=[=](auto) {return group;};
  options.boundary.attn_tp_size=n("width");
  options.boundary.tp_size=n("width");
  options.boundary.sum=[](auto h,auto,auto&,bool){return h;};
  options.attn_input_fusions=[&](const auto& p,auto) {
    events.emplace_back(p.enters_stack ? std::string("attn_enter") : std::string("attn"));
    return std::vector<CarriedFusion>{};
  };
  options.ffn_input_fusions=[&](const auto& p) {
    events.emplace_back(p.terminal ? std::string("ffn_terminal") : std::string("ffn"));
    return std::vector<FfnInputFusion>{};
  };
  std::map<BatchVariant,VariantEdges> edges;
  if(f("next"))options.next_input_rows.emplace();
  for(int i=0;i<5;++i) if(n("mask") & (1<<i)) {
    auto v=static_cast<BatchVariant>(i);
    EdgeContract in,out;
    auto layout=Layout{std::uint8_t(i%2?5:1)};
    in.produced.layout=in.need.layout=in.residual=in.residual_to=layout;
    in.produced.group=SumGroup::ATTN_TP;
    in.produced.always_partial=f("partial");
    out=in; out.produced.always_partial=false;
    out.produced.may_defer_to_next=true;
    auto update=std::make_shared<ResidualUpdate>(*plain_add());
    update->applied_at_exit=f("write");out.produced.update=update;
    edges.emplace(v,VariantEdges{in,out,f("adapter") ?
        AttentionInputAdapter([](auto h,auto&,const auto&){return h;}) : nullptr});
    if(f("capture"))options.capture_preserves_residual[v]=[](const auto&,auto&){return true;};
    if(options.next_input_rows && !(n("missing_next") & (1<<i)))
      options.next_input_rows->emplace(v,Layout{std::uint8_t(7-i)});
  }
  auto plan=StagePlan(f("ffn")?StageKind::FFN:StageKind::ATTENTION,{},edges,options);
  // Mutating the caller's table must not mutate the bound plan.
  edges.clear(); options.capture_preserves_residual.clear();
  for(const auto& [v,p]:plan.paths) {
    const auto& e=p.entry; const auto& x=p.exit;
    paths.emplace_back(V::Array{V(double(int(v))),V(double(e.input_rows.sharded)),
      V(e.requires_branch_input),V(bool(e.attn_input_adapter)),V(bool(e.capture_preserves_residual)),
      V(bool(e.declared_sum)),V(bool(p.output_move)),V(p.writes_at_handoff),
      V(x.writes_residual),V(x.may_defer_sum),V(x.defers_mixer_sum),V(x.single_sum)});
  }
  for(active=0;active<8;++active)for(int rows:{0,3,4}) {
    ForwardBatch b;b.input_ids=at::empty({rows},at::kLong);
    V path, fused, branch;
    try {path=V(double(plan.path_for(b).entry.input_rows.sharded));}catch(const std::logic_error&){}
    try {fused=V(double(plan.fused_input_rows(b).sharded));}catch(const std::logic_error&){}
    try {auto [a,r,o]=plan.branch_rows(b);branch=V(V::Array{V(double(a.sharded)),V(double(r.sharded)),V(double(o.sharded))});}catch(const std::logic_error&){}
    selections.emplace_back(V::Array{V(double(int(plan.variant(b)))),path,fused,branch});
  }
  V incoming,sliced;
  try{incoming=V(double(plan.incoming_residual_rows().sharded));}catch(const std::logic_error&){}
  try{sliced=V(plan.input_on_attn_tp_slices());}catch(const std::logic_error&){}
  bool branch_error=false;
  if(f("branch") && plan.paths.contains(BatchVariant::ORDINARY)) {
    active=0;ForwardBatch b;b.input_ids=at::zeros({4},at::kLong);
    StageBoundary stage(plan,{StageKind::FFN,{}});
    try{stage.prepare(at::ones({4}),b);}catch(const std::logic_error&){branch_error=true;}
  }
  return V(V::Object{{"events",V(std::move(events))},{"paths",V(std::move(paths))},
    {"selections",V(std::move(selections))},{"incoming",incoming},{"sliced",sliced},
    {"branch_error",V(branch_error)}});
}
int main(){at::set_num_threads(1);std::string line;while(std::getline(std::cin,line)){
  try{std::cout<<http_json::serialize_json(run(json::parse(line)))<<'\n';}
  catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}}
