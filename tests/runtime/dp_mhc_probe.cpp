#include "qvac_grid/layers/layer_boundary/mhc.h"
#include "qvac_grid/layers/layer_boundary/factories.h"
#include "qvac_grid/model_executor/forward_batch.h"
#include "qvac_grid/distributed/nccl_group.h"
#include "qvac_grid/entrypoints/http_json.h"
#include <ATen/Parallel.h>
#include <iostream>
using namespace qvac_grid;
using namespace qvac_grid::layer_boundary;
using V=json::Value;
V values(at::Tensor t) {
  if (!t.defined()) return V();
  V::Array a;t=t.flatten().contiguous();for(int64_t i=0;i<t.numel();++i)a.emplace_back(t[i].item<double>());
  return V(std::move(a));
}
V run(const V& c) {
  auto n=[&](const char* k){return int(c.at(k).number());};
  auto f=[&](const char* k){return c.at(k).boolean();};
  const int rows=n("rows"),hc=n("hc");V::Array events;
  auto event=[&](const char* s){events.emplace_back(std::string(s));};
  const auto pre_math=[&](at::Tensor r,int offset) {
    auto h=r.unflatten(-1,{hc,2}).mean(1)+offset;
    auto comb=at::arange(r.size(0),r.options()).unsqueeze(1).repeat({1,hc})+1;
    return MHCState::PreOutput{h,comb,comb+1,f("norm_fused")};
  };
  const auto post_math=[&](at::Tensor h,at::Tensor r,at::Tensor comb,at::Tensor scale) {
    return (r.unflatten(-1,{hc,2})+h.unsqueeze(1)*scale.unsqueeze(-1)+comb.unsqueeze(-1)).flatten(1);
  };
  auto attn=[&](at::Tensor h,const ReadNorm&){event("attn");return pre_math(h,1);};
  auto ffn=[&](at::Tensor h,const ReadNorm&){event("ffn");return pre_math(h,2);};
  auto post=[&](at::Tensor h,at::Tensor r,at::Tensor comb,at::Tensor scale) {
    event("post");return post_math(h,r,comb,scale);
  };
  MHCState::PostPre fused;
  if(n("fusion"))fused=[&](at::Tensor h,at::Tensor r,at::Tensor comb,at::Tensor scale,const ReadNorm&)
      -> std::optional<MHCState::FusedOutput> {
    event("fused");if(n("fusion")==1)return {};
    auto next=post_math(h,r,comb,scale);return MHCState::FusedOutput{pre_math(next,2),next};
  };
  auto state=std::make_shared<MHCState>(hc,attn,ffn,post,fused,f("last"),n("rank"),n("size"));
  auto ops=state->residual_ops();
  ReadNorm norm;
  if(f("norm"))norm=[&](at::Tensor h,at::Tensor,const ReadOptions&)->ReadResult {
    event("norm");return {h*2,h};
  };
  at::Tensor h=at::arange(rows*2,at::kDouble).reshape({rows,2}), output;
  bool error=false,identity=false;
  ForwardBatch batch; batch.input_ids=at::zeros({rows},at::kLong);
  try {
    if(f("stack")) {
      FactoryConfig config;StageConstruction build;
      auto group=NcclGroup::create_process_group(0,0,1,ncclUniqueId{});
      build.runtime.resolve=build.boundary.resolve=[group](auto){return group;};
      build.runtime.sum_output=build.boundary.sum=[](auto h,auto,auto&,bool){return h;};
      LayerStack stack(config,build);
      auto a=attention_declaration();a.read=ops.attn_readout;a.update=ops.attn_update;
      auto b=ffn_declaration();b.read=ops.ffn_readout;b.update=ops.ffn_update;
      auto stages=stack.append_stages({{declare_attn(a),norm,{}},{declare_ffn(b),norm,{}}});stack.close();
      residual_batch::start(batch);
      auto x=std::get<at::Tensor>(stages[0]->prepare(h,batch));
      auto y=stages[0]->finish(x+3,batch);
      x=std::get<at::Tensor>(stages[1]->prepare(y,batch));
      output=std::get<at::Tensor>(stages[1]->finish(x*2,batch));
      identity=output.is_same(batch.residual_stream->residual);
      residual_batch::clear(batch);
    } else {
      auto expanded=ops.attn_readout->init_residual(h);
      ReadOptions options{n("invalid")==1?"fp8":"",n("invalid")==2?h:at::Tensor{}};
      auto a=ops.attn_readout->read(expanded,norm,options);
      identity=a.residual.is_same(expanded);
      h=std::get<at::Tensor>(a.input)+3;
      if(f("slice")) {
        a.residual=ops.attn_update->slice_residual_attn_tp(a.residual);
        const auto q=rows/n("size"),extra=rows%n("size"),rank=n("rank");
        h=h.narrow(0,rank*q+std::min(rank,extra),q+(rank<extra));
      }
      Update update=ops.attn_update;
      if(n("invalid")==3)update=plain_add();
      if(n("invalid")==4)update=state->residual_ops().attn_update;
      if(n("invalid")==5)update=std::make_shared<MHCState>(hc,attn,ffn,post)->residual_ops().attn_update;
      if(n("invalid")==6)ops.attn_update->gather_residual_attn_tp(a.residual);
      if(n("invalid")==7)ops.ffn_readout->read(a.residual,norm,{});
      if(n("invalid")==8)ops.attn_readout->update_and_read(update,h,a.residual,norm,{});
      auto b=ops.ffn_readout->update_and_read(update,h,a.residual,norm,options);
      output=ops.ffn_update->update(std::get<at::Tensor>(b.input)*2,b.residual);
    }
  } catch(const std::exception&) {error=true;}
  V::Array shape;if(output.defined())for(auto x:output.sizes())shape.emplace_back(double(x));
  auto facts=MHCState::facts();
  return V(V::Object{{"events",V(std::move(events))},{"output",values(output)},
    {"shape",V(std::move(shape))},{"error",V(error)},{"identity",V(identity)},
    {"clear",V(!state->h_res.defined() && !state->h_post.defined())},
    {"facts",V(V::Array{V(facts.attn_readout->is_plain_norm),V(facts.attn_update->applied_at_exit),
      V(facts.ffn_update->applied_at_exit),V(facts.ffn_update->outlives_layer)})}});
}
int main(){at::set_num_threads(1);std::string line;while(std::getline(std::cin,line)) {
  try{std::cout<<http_json::serialize_json(run(json::parse(line)))<<'\n';}
  catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}}
