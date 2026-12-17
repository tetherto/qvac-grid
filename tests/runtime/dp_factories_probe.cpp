#include "qvac_grid/layers/layer_boundary/factories.h"
#include "qvac_grid/entrypoints/http_json.h"
#include <ATen/Parallel.h>
#include "qvac_grid/distributed/nccl_group.h"
#include "qvac_grid/model_executor/forward_batch.h"
#include <iostream>
using namespace qvac_grid;
using namespace qvac_grid::layer_boundary;
using V = json::Value;
V number(int n) { return V(double(n)); }
V update_facts(Update u) {
  return u ? V(V::Array{V(u->is_plain_add), V(u->applied_at_exit), V(u->outlives_layer),
                        V(u->writes_stream), V(u->quantized_sum)}) : V{};
}
V read_facts(Read r) { return V(V::Array{V(r->is_plain_norm), V(r->reads_before_dp_gather), V(r->reads_after_attn_tp_gather)}); }
V edge_value(const EdgeContract& e) {
  const auto& o = e.produced;
  return V(V::Array{number(o.layout.sharded), o.group ? number(int(*o.group)) : V{},
    V(o.always_partial), V(o.may_defer_to_next), V(o.may_reduce_scatter), V(o.may_reduce_scatterv),
    update_facts(o.update), V(bool(o.transform)), V(o.in_token_order), V(bool(o.sum_impl)),
    number(e.need.layout.sharded), number(e.need.gathered_by_compute), read_facts(e.need.read),
    V(e.need.in_token_order), number(e.residual.sharded), number(e.residual_to.sharded),
    V(e.residual_joins_sum), e.arriving_plain_add ? V(*e.arriving_plain_add) : V{}, V(e.arrives_written)});
}
V edges_value(const Edges& edges) {
  V::Array result;
  for(const auto& [v,e]:edges)result.emplace_back(V::Array{number(int(v)),edge_value(e)});
  return V(std::move(result));
}
FactoryConfig config(const V& c) {
  FactoryConfig f;
  auto n=[&](const char* k){return int(c.at(k).number());};
  auto b=[&](const char* k){return c.at(k).boolean();};
  f.tp_size=n("tp");f.attn_tp_size=n("atp");f.attn_dp_size=n("dp");f.attn_cp_size=n("cp");
  f.moe_dp_size=n("mdp");f.moe_dense_tp_size=n("dense");
  f.attn_dp_enabled=b("dp_on");f.disable_attn_tp_gather=b("unpadded");
  f.enable_prefill_cp=b("prefill_cp");f.enable_attn_tp_input_scattered=b("scattered");
  f.moe_a2a_none=b("a2a_none");f.moe_input_scattered=b("moe_local");f.layernorm_sp=b("sp");
  f.cp_gathers_over_attn_cp=b("cp_gather");f.cp_reduce_scatter=b("cp_rs");
  f.moe_cp_allgather=b("moe_cp");f.enable_cp_tp_group_sharing=b("sharing");
  f.enable_two_batch_overlap=b("tbo");f.use_ag_after_qlora=b("ag");
  f.boundary_reduction=c.at("strategy").string();return f;
}
Declaration declaration(const V& c, const FactoryConfig& f) {
  auto n=[&](const char* k){return int(c.at(k).number());};
  auto b=[&](const char* k){return c.at(k).boolean();};
  auto s=b("ffn")?ffn_declaration():attention_declaration();
  s.sparse=b("sparse");s.terminal=b("terminal");
  auto u=std::make_shared<ResidualUpdate>();
  const int mask=n("update");
  u->is_plain_add=mask&1;u->applied_at_exit=mask&2;u->outlives_layer=mask&4;
  u->writes_stream=mask&8;u->quantized_sum=mask&16;s.update=u;
  auto r=std::make_shared<ResidualReadout>();
  r->is_plain_norm=n("read")&1;r->reads_before_dp_gather=n("read")&2;
  r->reads_after_attn_tp_gather=n("read")&4;s.read=r;
  s.reduction=b("partial")?ProducerReduction::ALWAYS_PARTIAL:ProducerReduction::EXIT_SCOPED;
  s.gathers_attn_tp_input=b("gathers");s.tp_group=static_cast<SumGroup>(n("group"));
  if(n("ordinary")>=0)s.ordinary_tp_group=static_cast<SumGroup>(n("ordinary"));
  s.in_token_order=b("ordered");if(n("dense")>=0)s.dense_tp_size=n("dense");
  if(n("exit")>=0)s.exit_rows=static_cast<ExitRows>(n("exit"));
  s.writes_at_handoff=b("handoff");s.output_complete=b("complete");s.output_on_cp_shards=b("cp_output");
  if(n("transform")>=0)s.output_transform=StageDeclaration::OutputTransform{[](auto h){return h;},bool(n("transform"))};
  if(b("sum"))s.sum_impl=SumImplementation{[](auto h,auto&){return h;},{}};
  if(n("transport")>=0){
    RowTransport t;
    for(auto v:active_variants(f)){
      if(n("transport")==3 && v!=BatchVariant::ORDINARY)continue;
      auto a=stack_arrival(v,f).produced.layout;
      t.rows[v]={a,{},n("transport")==1?Layout{7}:a,SumGroup::ATTN_TP,{}};
      if(n("transport")==2)t.rows[v].source=Layout{7};
    }
    s.row_transport=std::move(t);
  }
  auto result=b("ffn")?declare_ffn(s,b("next_sparse")):declare_attn(s);
  return b("facts")?facts_of(result):result;
}
V run_stack(const V& c) {
  const auto f=config(c.at("config"));
  auto group=NcclGroup::create_process_group(0,0,1,ncclUniqueId{});
  StageConstruction runtime;
  runtime.boundary.resolve=runtime.runtime.resolve=[=](auto){return group;};
  runtime.boundary.tp_size=runtime.exit_config.tp_size=f.tp_size;
  runtime.boundary.attn_tp_size=runtime.variants.attn_tp_size=f.attn_tp_size;
  runtime.exit_config.dp_attention=f.attn_dp_enabled;
  runtime.exit_config.post_experts_single_sum=true;
  runtime.boundary.sum=[](auto h,auto,auto&,bool){return h;};
  FinalReadFacts final;final.accepts_pending_update=[&](auto){return c.at("accepts").boolean();};
  final.reads_attn_tp_slices=c.at("slice").boolean();
  auto neighbour=[&](const char* key) {
    std::vector<LayerStack::Neighbour> result;
    if(!c.at(key).is_null())result.push_back([d=declaration(c.at(key),f)]{return std::vector<Declaration>{d};});
    return result;
  };
  LayerStack stack(f,runtime,final,neighbour("before"),neighbour("after"));
  std::vector<std::shared_ptr<StageBoundary>> returned;
  for(const auto& a:c.at("appends").array()) {
    std::vector<StageItem> items;
    for(const auto& d:a.at("stages").array())items.push_back({declaration(d,f),{}, {}});
    int from=int(a.at("from").number());
    auto added=stack.append_stages(std::move(items),from<0?Declaration{}:returned.at(from)->declaration(),"fixture");
    returned.insert(returned.end(),added.begin(),added.end());
  }
  stack.close();
  V::Array result;
  for(const auto& b:returned) {
    const auto& d=*b->declaration();const auto& p=b->plan();
    V::Array edges,capture;
    for(const auto& [v,e]:p.edges)edges.emplace_back(V::Array{number(int(v)),edge_value(e.incoming),edge_value(e.outgoing)});
    for(const auto& [v,path]:p.paths)capture.emplace_back(bool(path.entry.capture_preserves_residual));
    result.emplace_back(V::Object{{"terminal",V(d.terminal)},
      {"previous",d.previous?number(int(d.previous->kind)):V{}},{"branch",V(bool(d.prepared_from))},
      {"exit",d.exit_rows?number(int(*d.exit_rows)):V{}},{"handoff",V(d.writes_at_handoff)},
      {"enter",V(p.enters_stack)},{"direct",V(p.finishes_directly)},
      {"edges",V(std::move(edges))},{"capture",V(std::move(capture))}});
  }
  return V(V::Object{{"stages",V(std::move(result))}});
}
V run(const V& c) {
  if(c.object().contains("appends"))return run_stack(c);
  const auto f=config(c.at("config"));
  std::vector<Declaration> line;
  for(const auto& s:c.at("stages").array())line.push_back(declaration(s,f));
  auto before=c.at("before").is_null()?Declaration{}:declaration(c.at("before"),f);
  auto after=c.at("after").is_null()?Declaration{}:declaration(c.at("after"),f);
  FinalReadFacts final;final.accepts_pending_update=[&](auto){return c.at("accepts").boolean();};
  final.reads_attn_tp_slices=c.at("slice").boolean();
  if(c.at("handoff").boolean()){
    before=handed_off(before,f);line.back()=handed_off(line.back(),f);
  }
  if(c.at("end").boolean())line.back()=ended(line.back(),final);
  auto connections=connect_line(line,f,before,after,{},final);
  V::Array result;
  for(const auto& e:connections)result.emplace_back(V::Array{edges_value(e.exits),edges_value(e.entries)});
  V fork;
  if(c.at("fork").boolean()){
    V::Array rows;
    for(const auto& [v,a]:fork_input(connections.front(),f))
      rows.emplace_back(V::Array{number(int(v)),number(a.produced.layout.sharded),number(a.residual.sharded)});
    fork=V(std::move(rows));
  }
  return V(V::Object{{"connections",V(std::move(result))},{"fork",fork}});
}
void ownership_test() {
  auto resource=std::make_shared<int>(7);std::weak_ptr<int> weak=resource;
  auto s=ffn_declaration();auto r=std::make_shared<ResidualReadout>();
  r->read=[resource](auto h,const auto&,const auto&){return ReadResult{h,h};};s.read=r;
  auto u=std::make_shared<ResidualUpdate>();u->is_plain_add=true;
  u->update=[resource](auto h,auto){return h;};s.update=u;
  s.output_transform=StageDeclaration::OutputTransform{[resource](auto h){return h;},true};
  s.sum_impl=SumImplementation{[resource](auto h,auto&){return h;},{}};
  RowTransport t;t.bind=[resource](auto,auto&,const auto&,const auto&,const auto&){return std::shared_ptr<ComputeTransport>{};};s.row_transport=t;
  auto original=declare_ffn(s), facts=facts_of(original);
  {
    auto con=StageConnection{original,{}, {}, {}};
    original.reset();s=ffn_declaration();r.reset();u.reset();t={};resource.reset();
    if(weak.expired())throw std::runtime_error("connection lost declaration ownership");
  }
  if(!weak.expired())throw std::runtime_error("facts retained model state");
  if(facts->read->read || facts->update->update || facts->sum_impl->run || facts->row_transport->bind)
    throw std::runtime_error("facts retained executable state");
}
void stack_lifecycle_test() {
  static_assert(!std::is_copy_constructible_v<LayerStack>);
  static_assert(!std::is_copy_assignable_v<LayerStack>);
  FactoryConfig config; StageConstruction runtime;
  auto group=NcclGroup::create_process_group(0,0,1,ncclUniqueId{});
  runtime.boundary.resolve=runtime.runtime.resolve=[=](auto){return group;};
  runtime.boundary.sum=[](auto h,auto,auto&,bool){return h;};
  auto norm=[](auto h,auto r,const auto&) -> ReadResult {
    auto sum=r.defined()?h+r:h;return {sum,sum};
  };
  LayerStack stack(config,runtime);
  auto stages=stack.append_stages({{declare_attn(),norm,{}},{declare_ffn(),norm,{}}});
  bool early=false;
  try {stages[0]->plan();}catch(const std::logic_error&){early=true;}
  if(!early)throw std::runtime_error("unclosed stage accepted execution");
  stack.close();
  ForwardBatch batch;batch.input_ids=at::zeros({2},at::kLong);
  residual_batch::start(batch);
  auto h=at::ones({2,3});
  auto input=std::get<at::Tensor>(stages[0]->prepare(h,batch));
  auto output=stages[0]->finish(input*2,batch);
  input=std::get<at::Tensor>(stages[1]->prepare(output,batch));
  output=stages[1]->finish(input*3,batch);
  auto result=residual_batch::fold(output,batch);
  if(!at::equal(result,at::full_like(h,12)))throw std::runtime_error("stack residual arithmetic mismatch");
  bool twice=false;try {stack.close();}catch(const std::logic_error&){twice=true;}
  if(!twice)throw std::runtime_error("stack allowed rebinding");
  LayerStack invalid(config,runtime);
  auto okay=invalid.append_stages({{declare_attn(),norm,{}}});
  auto bad=ffn_declaration();
  auto update=std::make_shared<ResidualUpdate>(*plain_add());update->is_plain_add=false;update->quantized_sum=false;
  bad.update=update;
  auto rejected=invalid.append_stages({{declare_ffn(bad),norm,{}}});
  bool failed=false;try {invalid.close();}catch(const std::logic_error&){failed=true;}
  if(!failed || okay[0]->bound() || rejected[0]->bound())
    throw std::runtime_error("failed stack published a partial plan");
  LayerStack foreign(config,runtime);
  auto main=foreign.append_stages({{declare_attn(),norm,{}}});
  foreign.append_stages({{declare_ffn(),norm,{}}},stages[0]->declaration());
  failed=false;try {foreign.close();}catch(const std::invalid_argument&){failed=true;}
  if(!failed || main[0]->bound())throw std::runtime_error("foreign prepared source accepted");
  // A declared gather with no edge that gathers must fail after binding,
  // without publishing any of the otherwise valid stages.
  auto declared=attention_declaration();declared.attn_tp_gather=[](auto h){return h;};
  LayerStack missing(config,runtime);
  auto gathered=missing.append_stages({{declare_attn(declared),norm,{}}});
  failed=false;try {missing.close();}catch(const std::invalid_argument&){failed=true;}
  if(!failed || gathered[0]->bound())throw std::runtime_error("unfulfilled gather accepted");
}

int main(int argc,char**){
  at::set_num_threads(1);
  if(argc>1){ownership_test();stack_lifecycle_test();std::cout<<"PASS declaration ownership\n";return 0;}
  std::string line;while(std::getline(std::cin,line)){
    V result;
    try{result=run(json::parse(line));}
    catch(const std::invalid_argument&){result=V(V::Object{{"error",V(std::string("invalid"))}});}
    catch(const std::logic_error&){result=V(V::Object{{"error",V(std::string("unsupported"))}});}
    catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
    std::cout<<http_json::serialize_json(result)<<'\n';
  }
}
