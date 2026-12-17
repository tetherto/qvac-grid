#include "qvac_grid/layers/layer_boundary/factories.h"
#include "qvac_grid/entrypoints/http_json.h"
#include <ATen/Parallel.h>
#include <iostream>
#include <thread>
using namespace qvac_grid;
using namespace qvac_grid::layer_boundary;
using V = json::Value;
V values(const at::Tensor& tensor) {
  if (!tensor.defined()) return {};
  V::Array a; auto flat=tensor.flatten();
  for(int64_t i=0;i<flat.numel();++i)a.emplace_back(flat[i].item<double>());
  return V(std::move(a));
}
V run(const V& c) {
  auto n=[&](const char* k){return int(c.at(k).number());};
  auto f=[&](const char* k){return c.at(k).boolean();};
  FactoryConfig config;
  config.tp_size=config.attn_tp_size=n("tp");
  config.moe_dense_tp_size=n("dense"); config.attn_cp_size=n("cp");
  config.enable_attn_tp_input_scattered=f("enabled");config.attn_dp_enabled=f("dp");
  config.enable_prefill_cp=f("cp_on");config.moe_a2a_none=f("a2a_none");
  AttentionContextConfig facts;
  if(n("q")>=0)facts.q_lora_rank=n("q");
  facts.is_dsa=f("dsa");facts.is_mhc=f("mhc");facts.accelerator=f("accelerator");
  facts.piecewise_prefill=f("piecewise");facts.eagle3=f("eagle3");
  AttnTpContext context(config,facts);
  ForwardBatch batch;batch.forward_mode=static_cast<ForwardMode>(n("mode"));
  if(f("ids"))batch.input_ids=at::zeros({4},at::kLong);
  if(f("tbo"))batch.tbo_split_seq_index=0;
  if(c.at("kind").string()=="config")
    return V(V::Array{V(context.allow_input_scattered()),V(context.use_input_scattered(batch)),V(context.is_dsa())});
  AttentionBackend backend;ForwardContextScope forward({backend});
  get_forward_context().attn_input_scattered=f("outer");
  auto h=at::arange(f("empty")?0:6,at::kDouble).reshape({f("empty")?0:2,3});
  V::Array events;int projections=0,gathers=0;
  auto event=[&](const char* e){events.emplace_back(std::string(e));};
  QkvLatent hook;
  if(f("hook"))hook=[&](ComputeInput x,auto&) {
    event("project");++projections;
    if(n("fail")==1)throw std::runtime_error("projection");
    auto t=std::holds_alternative<at::Tensor>(x)?std::get<at::Tensor>(x):std::get<std::vector<at::Tensor>>(x).front();
    return t*3;
  };
  TpGather gather=[&](auto x,auto&) {
    event("gather");++gathers;
    if(n("fail")==2)throw std::runtime_error("gather");
    return at::cat({x,x+10},0);
  };
  ComputeInput input=f("tuple")?ComputeInput(std::vector<at::Tensor>{h,h+1}):ComputeInput(h);
  at::Tensor latent;bool error=false,cached=false,inside=false;
  std::weak_ptr<AttentionInputs> weak;
  try {
    AttentionInputScope scope(context,batch);inside=AttnTpContext::input_scattered();
    input=f("scattered")?attn_input_scattered(input,batch,hook,gather,context)
                         :attn_input_default(input,batch,hook,gather);
    weak=get_forward_context().attn_inputs;
    if(f("hook")){
      latent=AttnTpContext::fetch_qkv_latent();
      cached=latent.is_same(AttnTpContext::fetch_qkv_latent());
    }
    if(n("fail")==3)throw std::runtime_error("body");
  }catch(const std::exception&){error=true;}
  auto tensor=std::holds_alternative<at::Tensor>(input)?std::get<at::Tensor>(input):std::get<std::vector<at::Tensor>>(input).front();
  return V(V::Object{{"events",V(std::move(events))},{"input",values(tensor)},
    {"latent",values(latent)},{"error",V(error)},{"cached",V(cached)},
    {"inside",V(inside)},{"restored",V(AttnTpContext::input_scattered())},
    {"released",V(weak.expired()&&!get_forward_context().attn_inputs)}});
}
void lifecycle() {
  AttentionBackend backend;
  if(has_forward_context())throw std::runtime_error("leaked forward context");
  {
    ForwardContextScope forward({backend});
    FactoryConfig c;c.tp_size=c.attn_tp_size=c.moe_dense_tp_size=2;c.enable_attn_tp_input_scattered=true;
    auto ctx=std::make_shared<AttnTpContext>(c,AttentionContextConfig{0,false,false,true});
    ForwardBatch batch;batch.forward_mode=ForwardMode::EXTEND;batch.input_ids=at::zeros({2},at::kLong);
    auto h=at::ones({2,3});
    auto hook=[](ComputeInput x,auto&){return std::get<at::Tensor>(x)*7;};
    std::weak_ptr<AttentionInputs> weak;
    {
      AttentionInputScope outer(*ctx,batch);
      attn_input_default(h,batch,hook,{});weak=get_forward_context().attn_inputs;
      try {
        ForwardFlagScope finalize(&ForwardContext::defer_moe_finalize,true);
        if(!AttnTpContext::input_scattered())throw std::runtime_error("scattered flag lost");
        ForwardBatch decode;decode.forward_mode=ForwardMode::DECODE;
        AttentionInputScope inner(*ctx,decode);
        if(AttnTpContext::input_scattered())throw std::runtime_error("nested flag wrong");
        throw 7;
      }catch(int){}
      if(get_forward_context().attn_inputs || !weak.expired() ||
          get_forward_context().defer_moe_finalize || !AttnTpContext::input_scattered())
        throw std::runtime_error("nested scope restored stale inputs or leaked flags");
    }
    if(AttnTpContext::input_scattered())throw std::runtime_error("outer flag not restored");
    bool missing=false;try{AttnTpContext::fetch_qkv_latent();}catch(const std::logic_error&){missing=true;}
    if(!missing)throw std::runtime_error("missing inputs accepted");
    bool thread_ok=false;
    std::thread t([&]{thread_ok=!has_forward_context();ForwardContextScope f({backend});
      thread_ok=thread_ok&&!get_forward_context().attn_inputs&&!AttnTpContext::input_scattered();});t.join();
    if(!thread_ok)throw std::runtime_error("forward state leaked across threads");
    // Executable stack publication: the norm result, including a quantized
    // tuple, reaches the hook; fetch caches it without retaining on the stage.
    for(bool tuple:{false,true}){
      StageConstruction construction;StageOptions options;options.qkv_latent_func=[&](ComputeInput x,auto&){
        return (tuple?std::get<std::vector<at::Tensor>>(x).front():std::get<at::Tensor>(x))*7;
      };
      LayerStack stack(FactoryConfig{},construction);
      auto norm=[&](auto x,auto,const auto&) -> ReadResult {
        return {tuple?ComputeInput(std::vector<at::Tensor>{x*2,x*3}):ComputeInput(x*2),x};
      };
      auto d=attention_declaration();d.read=tuple?norm_quant_readout():norm_readout();
      auto stages=stack.append_stages({{declare_attn(d),norm,options}});stack.close();
      residual_batch::start(batch);
      stages[0]->prepare(h,batch);
      if(!at::equal(AttnTpContext::fetch_qkv_latent(),h*14))throw std::runtime_error("stack lost projection hook");
      weak=get_forward_context().attn_inputs;AttnTpContext::clear_attn_inputs();
      if(!weak.expired())throw std::runtime_error("stage retained attention invocation");
    }
  }
  if(has_forward_context())throw std::runtime_error("forward scope not released");
}
int main(int argc,char** argv){
  at::set_num_threads(1);
  try{
    if(argc>1&&std::string(argv[1])=="--lifecycle"){lifecycle();std::cout<<"attention lifecycle pass\n";return 0;}
    std::string line;while(std::getline(std::cin,line))std::cout<<http_json::serialize_json(run(json::parse(line)))<<'\n';
  }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
