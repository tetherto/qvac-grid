#include "qvac_grid/layers/layer_boundary/prepare.h"
#include "qvac_grid/model_executor/forward_batch.h"
#include "qvac_grid/distributed/nccl_group.h"
#include "qvac_grid/entrypoints/http_json.h"
#include <ATen/Parallel.h>
#include <iostream>
using namespace qvac_grid;
using namespace qvac_grid::layer_boundary;
using V = json::Value;
V values(const at::Tensor& t) {
  if (!t.defined()) return {};
  V::Array a;
  for (std::int64_t i=0; i<t.numel(); ++i) a.emplace_back(t.flatten()[i].item<double>());
  return V(std::move(a));
}
struct Finalize : DeferredFinalize {
  at::Tensor value; std::function<void()> event;
  at::Tensor complete() override { event(); return value*3; }
};
V run(const V& c) {
  const auto mode=c.at("mode").string();
  V::Array events;
  auto event=[&](const char* s){events.emplace_back(std::string(s));};
  auto x=c.at("empty").boolean()?at::empty({0},at::kDouble):at::tensor({1.,2.,3.});
  at::Tensor r=c.at("residual").boolean() ? x*10 : at::Tensor{};
  auto update=std::make_shared<ResidualUpdate>(*plain_add());
  update->is_plain_add=c.at("plain").boolean();
  update->update=[&](auto h,auto residual){event("update");return residual.defined()?h+residual*2:h*2;};
  update->gather_residual_attn_tp=[&](auto residual){event("gather_residual");return residual*2;};
  PrepareCall call;call.update=update;
  if (c.at("post").boolean()) call.options.post_residual_addition=x*100;
  if (c.at("quant").boolean()) call.options.quant_format="fp8";
  ReadNorm norm=[&](auto h,auto residual,const ReadOptions& options)->ReadResult {
    event(residual.defined()?"norm_add":"norm");
    auto sum=residual.defined()?h+residual:h;
    if (residual.defined()&&options.post_residual_addition.defined()) sum=sum+options.post_residual_addition;
    if (!options.quant_format.empty()) return {std::vector<at::Tensor>{sum*2,sum*3},sum};
    return {sum*2,sum};
  };
  auto read=c.at("read").string()=="quant" ? norm_quant_readout() :
      c.at("read").string()=="unfused"?unfused_norm_readout():norm_readout();
  ForwardBatch batch;
  ReadResult result;bool error=false,gathered=false;
  try {
    if (mode=="read") result=c.at("unary").boolean()?read->read(x,norm,call.options):
          read->update_and_read(update,x,r,norm,call.options);
    else if (mode=="reduce") {
      ReduceUpdateRead path;path.gathers_residual=c.at("gather").boolean();
      auto fusion=std::make_shared<ReadoutFusion>();fusion->completes=SumGroup::ATTN_TP;
      fusion->reads=c.at("fused_read").boolean();
      if(c.at("accepts").boolean())fusion->accepts_update=[](Update){return true;};
      fusion->run=[&](const auto&,auto residual,auto&,const auto&,Update)->std::optional<ReadoutFusion::Result>{
        event("fusion");if(!c.at("fuse").boolean())return {};
        if(c.at("fused_read").boolean())return ReadResult{x*7,residual};
        return x*7;
      };
      auto mutable_read=std::make_shared<ResidualReadout>(*read);
      mutable_read->completing_fusions={fusion};path.read_fusion_indices={0};
      path.fusions.push_back([&](auto h,auto residual,auto&)->std::optional<ReadResult>{
        event("legacy");if(c.at("move").boolean())return ReadResult{h*11,residual};return {};});
      path.sum=[&](auto h,auto&,bool quantized){event(quantized?"sum_quantized":"sum");return h*3;};
      result=reduce_update_read(path,x,r,batch,norm,mutable_read,call);
    } else if (mode=="bind") {
      auto mutable_read=std::make_shared<ResidualReadout>(*read);
      auto fusion=std::make_shared<ReadoutFusion>();fusion->completes=SumGroup::ATTN_TP;
      mutable_read->completing_fusions={fusion};
      auto bound=std::make_shared<ResidualReadout>(*mutable_read);
      auto changed=std::make_shared<ReadoutFusion>(*fusion);bound->completing_fusions={changed};
      switch(c.at("mutation").integer()) {
        case 1:bound->is_plain_norm=!bound->is_plain_norm;break;
        case 2:bound->reads_before_dp_gather=true;break;
        case 3:bound->reads_after_attn_tp_gather=true;break;
        case 4:bound->completing_fusions.clear();break;
        case 5:bound->gathering_reads.push_back({});break;
        case 6:changed->completes=SumGroup::MOE_OUTPUT;break;
        case 7:changed->scatters=true;break;
        case 8:changed->reads=true;break;
        case 9:changed->carried=true;break;
        case 10:changed->accepts_update=[](Update){return true;};break;
      }
      mutable_read->bind=[&,bound](auto&,const auto&)->Read{event("bind");return bound;};
      bind_read(mutable_read,batch);result={x,r};
    } else if (mode=="update") {
      UpdateRead path;path.enters_stack=c.at("enters").boolean();
      if (c.at("move").boolean()) path.pre_move=[&](auto h,auto residual){event("move");return std::pair{h*3,residual.defined()?residual*3:x*7};};
      auto mutable_read=std::make_shared<ResidualReadout>(*read);
      mutable_read->init_residual=[&](auto h){event("init");return h*2;};
      if (c.at("gather").boolean()) {
        mutable_read->gathering_reads.push_back([&](auto h,auto residual,const auto&)->std::optional<ReadResult>{
          event("gather");return ReadResult{h*5,residual};});
        path.read_gather_indices={0};
      }
      result=update_read(path,x,r,norm,mutable_read,call);gathered=result.gathered;
    } else {
      auto group=NcclGroup::create_process_group(0,0,1,ncclUniqueId{});
      auto other=c.at("alias").boolean()?group:NcclGroup::create_process_group(0,0,1,ncclUniqueId{});
      EntryPreparation path;path.read=read;path.is_plain_add=c.at("expected_plain").boolean();
      path.resolve=[&](SumGroup g){return g==SumGroup::ATTN_TP?group:other;};
      auto step=[&](const char* name) -> ReadStep { return [&,name](auto h,auto residual,auto&,const auto& n,Read rd,const auto& cc){event(name);return rd->update_and_read(cc.update,h,residual,n,cc.options);};};
      path.step=step("step");path.completed_step=step("completed");path.written_step=step("written");
      call.written=c.at("written").boolean();
      const auto kind=c.at("kind").string();
      const auto expected=c.at("expected").integer();
      if(expected)path.expected_sum=expected==1?SumGroup::ATTN_TP:SumGroup::MOE_OUTPUT;
      ProducerOutput output=x;
      auto complete=[&](auto h){event("complete");return h*3;};
      if (kind=="partial"||kind=="local") output=UnreducedOutput(x,group,kind=="local"?TensorTransform(complete):TensorTransform{},kind=="partial"?TensorTransform(complete):TensorTransform{});
      else if (kind=="finalize") {auto f=std::make_shared<Finalize>();f->value=x;f->event=[&]{event("complete");};output=f;}
      if (kind=="declared"||kind=="custom"||kind=="completed") {
        call.pending=std::make_shared<Contribution>();call.pending->value=x;call.pending->update=update;
        if(kind!="completed")call.pending->owed=DeclaredSum{group,kind=="custom"?TensorTransform(complete):TensorTransform{},SumGroup::ATTN_TP};
      }
      auto fusion=std::make_shared<ReadoutFusion>();fusion->completes=SumGroup::ATTN_TP;
      fusion->reads=c.at("fused_read").boolean();fusion->carried=true;
      if(c.at("accepts").boolean())fusion->accepts_update=[](Update){return true;};
      fusion->run=[&](const auto&,auto residual,auto&,const auto&,Update)->std::optional<ReadoutFusion::Result>{
        event("fusion");if(!c.at("fuse").boolean())return {};
        if(c.at("fused_read").boolean())return ReadResult{x*7,residual};
        return x*7;
      };
      auto mutable_read=std::make_shared<ResidualReadout>(*read);
      mutable_read->completing_fusions={fusion};path.read=mutable_read;path.carried_read_fusions={fusion};
      if(c.at("bind").boolean())mutable_read->bind=[&,declaration=*mutable_read](auto&,const auto&)->Read{
        event("bind");auto bound=std::make_shared<ResidualReadout>(declaration);
        auto f=std::make_shared<ReadoutFusion>(*fusion);
        f->run=[&,fusion](const auto& h,auto residual,auto& b,const auto& n,Update u){event("bound");return fusion->run(h,residual,b,n,u);};
        bound->completing_fusions={f};return bound;};
      result=run_entry(path,output,r,batch,norm,call);
    }
  } catch (const std::exception&) {error=true;}
  V input;
  if(!error){
    if(auto* t=std::get_if<at::Tensor>(&result.input))input=values(*t);
    else {V::Array a;for(const auto& t:std::get<std::vector<at::Tensor>>(result.input))a.push_back(values(t));input=V(std::move(a));}
  }
  return V(V::Object{{"error",V(error)},{"events",V(std::move(events))},{"input",input},
      {"residual",error?V():values(result.residual)},{"gathered",V(gathered)}});
}
int main(){try{at::set_num_threads(1);std::string line;while(std::getline(std::cin,line))std::cout<<http_json::serialize_json(run(json::parse(line)))<<'\n';}
catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
