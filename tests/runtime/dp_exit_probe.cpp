#include "qvac_grid/layers/layer_boundary/boundary.h"
#include "qvac_grid/model_executor/forward_batch.h"
#include "qvac_grid/model_executor/forward_context.h"
#include "qvac_grid/distributed/nccl_group.h"
#include "qvac_grid/entrypoints/http_json.h"
#include <ATen/Parallel.h>
#include <iostream>
using namespace qvac_grid;
using namespace qvac_grid::layer_boundary;
using V = json::Value;
V vals(const at::Tensor& t) {
  if (!t.defined()) return {};
  V::Array v; for (int64_t i=0;i<t.numel();++i) v.emplace_back(t.flatten()[i].item<double>());
  return V(std::move(v));
}
V run(const V& c) {
  auto f=[&](const char* k){return c.at(k).boolean();};
  auto n=[&](const char* k){return int(c.at(k).number());};
  V::Array events;
  auto event=[&](const char* k){events.emplace_back(std::string(k));};
  auto x=f("empty")?at::empty({0},at::kDouble):at::tensor({1.,2.,3.});
  ForwardBatch b; residual_batch::start(b); auto& stream=*b.residual_stream;
  if(f("residual")) stream.residual=x*10;
  AttentionBackend backend;
  ForwardContextScope outer({backend,f("outer")});
  b.dp_padding_mode=f("max")?DpPaddingMode::MAX_LEN:DpPaddingMode::SUM_LEN;
  auto group=NcclGroup::create_process_group(0,0,1,ncclUniqueId{});
  StagePlan plan; plan.terminal=f("terminal"); plan.finishes_directly=f("direct");
  auto& path=plan.paths[BatchVariant::ORDINARY];
  auto update=std::make_shared<ResidualUpdate>(*plain_add());
  update->applied_at_exit=f("write");
  update->update=[&](auto h,auto r){event("update"); return h+r;};
  // Avoid retaining the unbound update through its own callback.
  std::weak_ptr<ResidualUpdate> weak=update;
  update->bind=[&, weak](auto&,const auto& context) {
    event("bind"); if(std::any_cast<int>(context)!=17)throw std::runtime_error("context");
    auto bound=std::make_shared<ResidualUpdate>(*weak.lock()); bound->bind={}; return bound;
  };
  auto& out=path.output; out.update=update;
  if(f("group")) out.group=SumGroup::TP;
  out.always_partial=f("partial");out.may_defer_to_next=f("may_defer");
  out.may_reduce_scatter=f("may_rs");out.may_reduce_scatterv=f("may_rsv");
  if(f("transform"))out.transform=[&](auto h){event("transform");return h*7;};
  if(n("custom")>=0){
    out.sum_impl=SumImplementation{[&](auto h,auto&){event("custom");return h*5;},{}};
    if(n("custom")>0)out.sum_impl->can_defer=[&](auto&){event("custom_defer");return n("custom")==2;};
  }
  path.returns_over_dp=f("return_dp");path.writes_at_handoff=f("handoff");
  path.output_move_completes_sum=f("move_sum");
  path.output_move=[&](auto h,auto r,auto&){event("move");return std::pair{h*11,r};};
  plan.runtime.resolve=[&](auto){return group;};
  plan.runtime.sum_output=[&](auto h,auto,auto&,bool quant){event(quant?"sum_quant":"sum");return h*3;};
  plan.runtime.to_dp_local=[&](auto step,auto h,auto&){
    event(step==ExitDpStep::SCATTER?"scatter":step==ExitDpStep::REDUCE_SCATTER?"rs":"rsv");
    return h*(step==ExitDpStep::SCATTER?13:step==ExitDpStep::REDUCE_SCATTER?17:19);
  };
  plan.runtime.all_reduce_to_dp_local=[&](auto,auto h,auto&){event("reduce_local");return h*23;};
  plan.runtime.can_use_dp_reduce_scatter=[&](auto&){event("can_rs");return f("can_rs");};
  plan.runtime.ffn_has_tokens=[&](auto&){event("tokens");return !f("empty");};
  plan.runtime.flashinfer_ar_fusion_applies=[&](auto&){event("flash");return f("flash");};
  plan.runtime.aiter_ar_fusion_applies=[&](auto&){event("aiter");return f("aiter");};
  if(f("fusions"))plan.fusions=ExitFusions{
      [&](auto&){event("finalize_check");return f("finalize");},
      [&](auto&){event("fusion_check");return f("fusion");}};
  plan.runtime.can_use_dp_reduce_scatterv=[](auto&) { return true; };
  ExitConfig config;
  config.tp_size=f("tp")?2:1; config.moe_ep_size=f("hybrid")?2:1;config.moe_tp_size=f("hybrid")?2:1;
  config.dp_attention=f("dp");config.moe_cp_allgather=f("cp");config.merge_post_experts=f("merge");
  config.eagle=f("eagle");config.post_experts_single_sum=f("single");config.use_reduce_scatterv=f("rsv");
  config.enable_lora=f("lora");config.shared_expert_tp1=f("shared");config.moe_a2a_none=!f("a2a");
  config.quant_communications=f("quant");config.post_experts_group_is_tp=f("post_tp");
  auto kind=f("ffn")?StageKind::FFN:StageKind::ATTENTION;
  auto variant=static_cast<BatchVariant>(n("variant"));
  path.exit=exit_facts(kind,plan,variant,path,config);
  auto facts=path.exit;
  StageBoundary stage(plan,{kind,{}});
  bool error=false,owed=false,pending=false,selected=false;V value;
  try {
    LayerOutput output;
    if(n("mode")==0)output=stage.complete_now(x,b,f("reduced"),17);
    else if(n("mode")==1)output=stage.finish(x,b,17);
    else {
      auto invocation=stage.exit(b,17);
      if(auto* ffn=std::get_if<FfnExit>(&invocation)) {
        selected=ffn->defer_moe_finalize;
        ffn->run([&](auto& e){
          event(get_forward_context().defer_moe_finalize?"scope_true":"scope_false");
          if(f("throw"))throw std::runtime_error("body");
          // Change eligibility after selection: finish must not decide again.
          b.dp_padding_mode=DpPaddingMode::SUM_LEN;
          if(f("handoff_value")) {
            struct Final: DeferredFinalize {at::Tensor value;std::function<void()> log;
              at::Tensor complete()override{log();return value*29;}};
            auto final=std::make_shared<Final>();final->value=x;final->log=[&]{event("finalize");};
            output=e.finish(std::shared_ptr<DeferredFinalize>(final));
          } else output=e.finish(x);
        });
      } else output=std::get<MixerExit>(invocation).finish(x);
    }
    pending=bool(stream.pending);owed=pending&&stream.pending->has_owed();
    value=vals(stream.complete(output));
  }catch(const std::exception&){error=true;}
  return V(V::Object{{"facts",V(V::Array{V(facts.writes_residual),V(facts.may_defer_sum),V(facts.defers_mixer_sum),
    V(facts.sum_in_reduce_scatter),V(facts.sum_left_to_next_input.has_value()),V(facts.reduce_scatterv),
    V(facts.single_sum),V(facts.fused_consumer_sum)})},{"events",V(std::move(events))},
    {"error",V(error)},{"value",value},{"residual",vals(stream.residual)},
    {"pending",V(pending)},{"owed",V(owed)},{"selected",V(selected)},{"scope",V(get_forward_context().defer_moe_finalize)}});
}
void check_runtime() {
  auto tp=NcclGroup::create_process_group(0,0,1,ncclUniqueId{});
  auto attn=NcclGroup::create_process_group(0,0,1,ncclUniqueId{});
  auto moe=NcclGroup::create_process_group(0,0,1,ncclUniqueId{});
  auto resolve=make_sum_group_resolver(tp,attn,moe);
  TORCH_CHECK(resolve(SumGroup::TP)==tp);
  TORCH_CHECK(resolve(SumGroup::ATTN_TP)==attn);
  TORCH_CHECK(resolve(SumGroup::MOE_OUTPUT)==moe);
  bool missing=false;
  try { (void)resolve(SumGroup::ATTN_CP); } catch(const std::invalid_argument&) { missing=true; }
  TORCH_CHECK(missing);
  auto cp=NcclGroup::create_process_group(0,0,1,ncclUniqueId{});
  TORCH_CHECK(make_sum_group_resolver(tp,attn,moe,cp)(SumGroup::ATTN_CP)==cp);
  decltype(ExitRuntime::sum_output) sum=[resolve](auto h,auto name,auto&,bool) {
    std::vector<at::Tensor> values{h}; resolve(name)->all_reduce_sum(values); return values.front();
  };
  auto runtime=make_exit_runtime(DpAttentionConfig{},tp,attn,nullptr,resolve,sum);
  ForwardBatch batch;
  batch.dp_padding_mode=DpPaddingMode::MAX_LEN;
  TORCH_CHECK(!is_partitioned_prefill(batch));
  batch.is_extend_in_batch=true;
  TORCH_CHECK(is_partitioned_prefill(batch));
  batch.dp_padding_mode=DpPaddingMode::SUM_LEN;
  TORCH_CHECK(!is_partitioned_prefill(batch));
  batch.global_num_tokens_padded_cpu=std::vector<std::int64_t>{0,7,0};
  TORCH_CHECK(!is_partitioned_prefill(batch));
  batch.global_num_tokens_padded_cpu=std::vector<std::int64_t>{0,7,3};
  TORCH_CHECK(is_partitioned_prefill(batch));
  batch.is_extend_in_batch=false;
  TORCH_CHECK(!is_partitioned_prefill(batch));
  batch.global_num_tokens_padded_cpu.reset();
  TORCH_CHECK(!runtime.ffn_has_tokens(batch));
  batch.global_dp_buffer_len=17;
  TORCH_CHECK(!runtime.ffn_has_tokens(batch)); // TP-only ignores DP metadata.
  batch.input_ids=at::empty({0},at::kLong);
  TORCH_CHECK(!runtime.ffn_has_tokens(batch));
  batch.input_ids=at::empty({2},at::kLong);
  TORCH_CHECK(runtime.ffn_has_tokens(batch));
  TORCH_CHECK(runtime.can_use_dp_reduce_scatter(batch));
  batch.dp_padding_mode=DpPaddingMode::SUM_LEN;
  batch.global_num_tokens_cpu=std::vector<std::int64_t>{2};
  TORCH_CHECK(!runtime.can_use_dp_reduce_scatterv(batch)); // Capture-time counts only.
  batch.global_num_tokens_padded_cpu=batch.global_num_tokens_cpu;
  TORCH_CHECK(runtime.can_use_dp_reduce_scatterv(batch));
  batch.dp_padding_mode=DpPaddingMode::MAX_LEN;
  TORCH_CHECK(!runtime.can_use_dp_reduce_scatterv(batch));
  auto h=at::arange(6).view({2,3}).transpose(0,1);
  TORCH_CHECK(runtime.sum_output(h,SumGroup::ATTN_TP,batch,false).is_same(h));
  bool mismatch=false;
  try { (void)make_exit_runtime(DpAttentionConfig{ParallelTopology(2,2)},
      tp,attn,nullptr,resolve,sum); } catch(const std::invalid_argument&) { mismatch=true; }
  TORCH_CHECK(mismatch);
  // Retained callbacks, not references to temporary caller bindings.
  std::weak_ptr<NcclGroup> owner=attn;
  resolve={}; sum={}; attn.reset();
  TORCH_CHECK(!owner.expired());
  TORCH_CHECK(runtime.resolve(SumGroup::ATTN_TP)==owner.lock());
  runtime={};
  TORCH_CHECK(owner.expired());
}
int main(int argc,char** argv){try{at::set_num_threads(1);
  check_runtime();
  if(argc==2 && std::string(argv[1])=="--smoke") return 0;
  // A one-rank all-reduce is identity, even for noncontiguous host input.
  auto group=NcclGroup::create_process_group(0,0,1,ncclUniqueId{});
  auto input=at::arange(12,at::kLong).view({3,4}).transpose(0,1);
  std::vector<at::Tensor> values{input};
  group->all_reduce_sum(values);
  TORCH_CHECK(values.front().is_same(input));
  TORCH_CHECK(at::equal(values.front(), input));
  std::string line;while(std::getline(std::cin,line))
  std::cout<<http_json::serialize_json(run(json::parse(line)))<<'\n';}
  catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
