#include "qvac_grid/layers/layer_boundary/stage.h"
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
  V::Array result;
  for (std::int64_t i=0;i<t.numel();++i) result.emplace_back(t.flatten()[i].item<double>());
  return V(std::move(result));
}
V values(const ComputeInput& input) {
  if (const auto* t=std::get_if<at::Tensor>(&input)) return values(*t);
  V::Array result;
  for (const auto& t:std::get<std::vector<at::Tensor>>(input)) result.push_back(values(t));
  return V(std::move(result));
}
V run(const V& c) {
  auto flag=[&](const char* key){return c.at(key).boolean();};
  auto mode=c.at("mode").string(), state=c.at("state").string();
  V::Array events, captures;
  auto event=[&](const char* name){events.emplace_back(std::string(name));};
  auto x=flag("empty")?at::empty({0},at::kDouble):at::tensor({1.,2.,3.});
  auto group=NcclGroup::create_process_group(0,0,1,ncclUniqueId{});
  auto complete=[&](auto value){event("complete");return value*3;};
  DeclaredSum sum{group,complete,SumGroup::ATTN_TP};
  ForwardBatch batch;
  residual_batch::start(batch);
  auto& stream=*batch.residual_stream;
  LayerOutput hidden=x;
  if (state!="raw" && state!="entry") stream.residual=x*10;
  if (state=="written") hidden=stream.residual;
  if (state=="pending") hidden=stream.record(x,plain_add());
  if (state=="declared") hidden=stream.record(x,plain_add(),sum);
  if (state=="dynamic") hidden=stream.record(UnreducedOutput(x,group,{},complete),plain_add());
  auto stale=stream.pending;
  EntryPath path;
  path.prepare.read=norm_quant_readout();
  path.prepare.resolve=[&](SumGroup){return group;};
  if (state=="entry" || state=="declared") path.prepare.expected_sum=SumGroup::ATTN_TP;
  if (state=="entry") path.declared_sum=sum;
  path.prepare.step=path.prepare.completed_step=path.prepare.written_step=
      [&](auto h,auto r,auto&,const auto& norm,Read read,const auto& call){
        event(call.written?"written":"read");
        return read->update_and_read(call.update,h,r,norm,call.options);
      };
  if(flag("move")) path.input_move=[&](const ReadResult& value,auto&)->ComputeInput {
    event("move");
    if(value.gathered)return value.input;
    if(auto* t=std::get_if<at::Tensor>(&value.input))return *t*5;
    auto tuple=std::get<std::vector<at::Tensor>>(value.input);
    for(auto& t:tuple)t=t*5;
    return tuple;
  };
  if(flag("adapter"))path.attn_input_adapter=[&](ComputeInput input,auto&,const auto&){event("adapter");return input;};
  if(flag("capture_move"))path.capture_move=[&](auto value,auto&){event("capture_move");return value*7;};
  path.capture_move_allocates=flag("capture_move");
  path.input_retainable=flag("move");
  path.capture_preserves_residual=[&](const auto&,auto&){event("preserves");return flag("preserves");};
  StagePlan plan;
  plan.paths[BatchVariant::ORDINARY].entry=path;
  plan.variant_for=[&](const auto&){return flag("missing")?BatchVariant::UNPADDED:BatchVariant::ORDINARY;};
  plan.norm=[&](auto h,auto r,const ReadOptions& opts)->ReadResult {
    event(r.defined()?"norm_add":"norm");
    auto result=r.defined()?h+r:h;
    if(r.defined()&&opts.post_residual_addition.defined())result=result+opts.post_residual_addition;
    if(!opts.quant_format.empty())return {std::vector<at::Tensor>{result*2,result*3},result};
    return {result*2,result};
  };
  StageDeclaration declaration;
  declaration.kind=flag("ffn")?StageKind::FFN:StageKind::ATTENTION;
  if(flag("transport")) {
    RowTransport transport;
    transport.rows[BatchVariant::ORDINARY]={};
    transport.bind=[&](auto input,auto&,const auto&,const auto& rows,const auto&){
      event("transport");
      if(stream.pending)throw std::runtime_error("transport bound before residual write");
      auto invocation=std::make_shared<ComputeTransport>();
      invocation->input=input*11;invocation->rows=rows;return invocation;
    };
    declaration.row_transport=transport;
  }
  StageBoundary stage(plan,declaration);
  StageCall call;
  if(flag("post"))call.read.options.post_residual_addition=x*100;
  if(flag("quant"))call.read.options.quant_format="tuple";
  auto capture=[&](const char* name){return [&,name](const auto& value,bool owned){
    event(name);captures.emplace_back(V::Object{{"value",values(value)},{"owned",V(owned)}});
  };};
  if(flag("capture"))call.capture=capture("capture");
  if(flag("gathered"))call.capture_gathered=capture("gathered");
  bool error=false;
  V input;
  try {
    if(mode=="snapshot") {
      auto [next,snapshot]=stage.capture_output(hidden,batch,flag("skip"));
      input=values(snapshot);
      hidden=next;
    } else input=values(stage.prepare(hidden,batch,call));
    if(flag("transport")&&mode!="snapshot"&&stage.transport_context(batch)->input.defined())event("context");
  }catch(const std::exception&){error=true;}
  return V(V::Object{{"error",V(error)},{"events",V(std::move(events))},
      {"input",error?V():input},{"residual",values(stream.residual)},
      {"captures",V(std::move(captures))},{"owed",V(stream.pending&&stream.pending->has_owed())},
      {"pending",V(bool(stream.pending))},{"released",V(stale&&!stale->update)},
      {"transport",V(bool(stream.transport))}});
}
int main(){try{at::set_num_threads(1);std::string line;while(std::getline(std::cin,line))
  std::cout<<http_json::serialize_json(run(json::parse(line)))<<'\n';}
  catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
