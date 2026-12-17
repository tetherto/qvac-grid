#include "qvac_grid/layers/layer_boundary/boundary.h"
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
  V::Array a; for (int64_t i=0;i<t.numel();++i) a.emplace_back(t.flatten()[i].item<double>());
  return V(std::move(a));
}
V run(const V& c) {
  auto n=[&](const char* k){return int(c.at(k).number());};
  auto f=[&](const char* k){return c.at(k).boolean();};
  V::Array events;
  auto event=[&](const char* s){events.emplace_back(std::string(s));};
  const int width=n("width"), rank=n("rank"), dp=n("dp"), world=width*dp;
  auto slice=[](auto h,int size,int rank){return h.tensor_split(size,0).at(rank);};
  auto repeat=[](auto h,int size){return at::cat(std::vector<at::Tensor>(size,h));};
  auto x=at::arange(f("empty")?0:8/((n("p")&1?dp:1)*(n("p")&4?width:1)),at::kDouble)+1;
  auto r=at::full({f("empty")?0:8/((n("r")&1?dp:1)*(n("r")&4?width:1))},10.,at::kDouble);
  if(!f("residual"))r=at::Tensor{};
  BoundaryRuntime rt;rt.tp_size=world;rt.tp_rank=rank;rt.attn_tp_size=width;rt.attn_tp_rank=rank;
  auto group=NcclGroup::create_process_group(0,0,1,ncclUniqueId{});
  rt.resolve=[&](auto){return group;};
  rt.sum=[&](auto h,auto g,auto&,bool q){event(q?"sumq":"sum");return h*(g==SumGroup::TP?world:width);};
  rt.attn_gather=[&](auto h,auto&){event("ag");return repeat(h,width);};
  rt.attn_reduce_scatter=[&](auto h,auto&){event("ars");return slice(h,width,rank)*width;};
  rt.attn_gather_into=[&](auto out,auto h,auto&){event("ag");out.copy_(repeat(h,width));};
  rt.tp_gather=[&](auto h,auto&){event("tg");return repeat(h,world);};
  rt.tp_reduce_scatter=[&](auto h,auto residual,auto&){event("trs");return std::pair{slice(h,world,rank)*world,residual.defined()?slice(residual,world,rank):residual};};
  rt.tp_slice=[&](auto h,auto residual,auto&){event("ts");return std::pair{slice(h,world,rank).clone(),residual.defined()?slice(residual,world,rank):residual};};
  rt.dp_gather=[&](auto h,auto&){event("dg");return repeat(h,dp);};
  rt.dp_gather_sum=[&](auto h,auto&){event("dgs");return repeat(h*width,dp);};
  rt.dp_scatter=[&](auto dest,auto h,auto&){event("ds");dest.copy_(slice(h,dp,0));};
  rt.move_rows=[&](auto h,auto,auto,auto&){event("move");return h*7;};
  auto update=std::make_shared<ResidualUpdate>(*plain_add());update->is_plain_add=f("plain");
  update->outlives_layer=f("outlives");update->applied_at_exit=f("write");
  update->update=[&](auto h,auto residual){event("update");return residual.defined()?h+residual*(f("plain")?1:2):h;};
  update->gather_residual_attn_tp=[&](auto h){event("rg");return repeat(h,width);};
  update->slice_residual_attn_tp=[&](auto h){event("rs");return slice(h,width,rank);};
  auto read=std::make_shared<ResidualReadout>();read->is_plain_norm=f("norm");read->reads_before_dp_gather=f("before");
  read->init_residual=[&](auto h){event("init");return h*3;};
  read->read=[&](auto h,const auto&,const auto&)->ReadResult{event("read");return {h*2,h};};
  read->update_and_read=[&](auto u,auto h,auto residual,const auto&,const auto&)->ReadResult{
    event("read_update");auto v=u->update(h,residual);return {v*2,v};};
  if(n("read_fusion")) {
    auto fusion=std::make_shared<ReadoutFusion>();fusion->completes=SumGroup::ATTN_TP;
    fusion->reads=true;fusion->scatters=f("scatters");
    if(f("accepts_update"))fusion->accepts_update=[](auto){return true;};
    fusion->run=[&](const auto& h,auto residual,auto&,const auto&,auto)->std::optional<ReadoutFusion::Result>{
      event("rf");if(n("read_fusion")==1)return {};
      return ReadResult{std::get<at::Tensor>(h)*13,residual};};
    read->completing_fusions.push_back(fusion);
    if(f("bound")) {
      auto actual=std::make_shared<ResidualReadout>(*read);
      read->bind=[&,actual](auto&,const auto&){event("bind");return actual;};
    }
  }
  EdgeContract edge;
  edge.produced.layout={std::uint8_t(n("p"))};edge.need.layout={std::uint8_t(n("need"))};
  edge.residual={std::uint8_t(n("r"))};edge.residual_to={std::uint8_t(n("to"))};
  edge.need.gathered_by_compute=n("compute");edge.need.read=read;
  edge.produced.update=update;edge.produced.always_partial=f("partial");
  if(n("group")>=0)edge.produced.group=static_cast<SumGroup>(n("group"));
  edge.produced.may_reduce_scatter=f("reduce_scatter");edge.residual_joins_sum=f("join");
  if(f("transform"))edge.produced.transform=[&](auto h){event("transform");return h*5;};
  EntryBinding options;options.enters_stack=f("enter");
  if(n("fusion"))options.fusions.push_back({SumGroup::ATTN_TP,[&](auto h,auto residual,auto&)->std::optional<ReadResult>{
    event("ff");if(n("fusion")==1)return {};return ReadResult{h*11,residual};},[](const auto&,auto&){return true;}});
  if(f("gather"))options.attn_tp_gather=[&](auto h){event("custom_gather");return f("accept")?repeat(h,width):at::Tensor{};};
  bool error=false;V value,res,metadata;
  try {
    ForwardBatch batch;
    if(f("exit")) {
      auto path=bind_exit(edge,rt,options.attn_tp_gather);
      metadata=V(V::Array{V(path.output_move_completes_sum),V(path.returns_over_dp),V(path.gathers_attn_tp)});
      if(path.output_move)std::tie(x,r)=path.output_move(x,r,batch);
      value=values(x);res=values(r);
    } else {
      auto path=bind_entry(edge,rt,options);
      metadata=V(V::Array{V(double(path.input_rows.sharded)),V(bool(path.input_move)),V(path.input_gather_declared),V(path.input_retainable),V(bool(path.capture_move)),V(path.capture_move_allocates),V(bool(path.declared_sum))});
      PrepareCall call;call.update=update;if(f("quant"))call.options.quant_format="fixture";
      if(f("completed")) {call.pending=std::make_shared<Contribution>();call.pending->value=x;call.pending->update=update;}
      call.written=f("written");
      auto result=run_entry(path.prepare,x,r,batch,{},call);
      auto input=path.input_move?path.input_move(result,batch):result.input;
      value=values(std::get<at::Tensor>(input));res=values(result.residual);
    }
  } catch(const std::exception&) {error=true;}
  return V(V::Object{{"error",V(error)},{"events",V(std::move(events))},{"value",value},{"residual",res},{"metadata",metadata}});
}
int main(){at::set_num_threads(1);std::string line;while(std::getline(std::cin,line)){
  try{std::cout<<http_json::serialize_json(run(json::parse(line)))<<'\n';}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}}
