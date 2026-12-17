#include "qvac_grid/models/glm5_next/glm5_next_linear_attention.h"
#include "qvac_grid/kernels/autotune_table.h"
#include "qvac_grid/layers/attention/kda_prefill_graph.h"
#include "qvac_grid/model_executor/runtime_options.h"
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAStream.h>
#include "qvac_grid/layers/attention/attention_registry.h"
#include "qvac_grid/model_executor/forward_context.h"
#include "qvac_grid/models/qwen4_exp/qwen_package_kernels.h"
#include "qvac_grid/model_loader/safetensors.h"
#include <c10/cuda/CUDAGuard.h>
#include <cstring>
#include <fstream>
#include <iostream>
using namespace qvac_grid;
namespace {
json::Value read(const std::string& path) {
  std::ifstream f(path);return json::parse(std::string(std::istreambuf_iterator<char>(f),{}));
}
at::Tensor load(const SafetensorsFile& f,const std::string& name,const at::Device& device) {
  const auto& t=f.tensor(name);
  auto type=t.dtype=="BF16"?at::kBFloat16:t.dtype=="F32"?at::kFloat:t.dtype=="I32"?at::kInt:at::kLong;
  auto h=at::empty(t.shape,at::TensorOptions().dtype(type));auto bytes=f.data(name);
  if(bytes.size()!=static_cast<std::size_t>(h.nbytes()))throw std::runtime_error("fixture byte mismatch");
  std::memcpy(h.data_ptr(),bytes.data(),bytes.size());return h.to(device);
}
void exact(const at::Tensor& a,const at::Tensor& b,const std::string& what) {
  if(!at::equal(a,b))throw std::runtime_error(what+" mismatch; max="+
      std::to_string((a.to(at::kFloat)-b.to(at::kFloat)).abs().max().item<double>()));
}
class Unquantized final : public QuantizationConfig {
 public:
  std::string get_name() const override{return "fixture_unquantized";}
  std::unique_ptr<LinearMethodBase> get_quant_method(const LinearBase&,std::string_view) const override {
    return std::make_unique<UnquantizedLinearMethod>();
  }
};
}
int main(int argc,char** argv) {
  try {
    const bool cpu=argc==3 && std::string(argv[1])=="--cpu";
    const bool package_tuning=argc==5 && std::string(argv[4])=="--package-tuning";
    if(!cpu && argc!=4 && !package_tuning)throw std::invalid_argument("usage: kda_layer_replay MANIFEST DEVICE FIXTURE_DIRECTORY [--package-tuning] | --cpu FIXTURE_DIRECTORY");
    const at::Device device=cpu?at::Device(at::kCPU):at::Device(at::kCUDA,std::stoi(argv[2]));
    // This isolated collector never initializes the server BF16 selector;
    // its unquantized projections use torch. Default CuTe dispatch is
    // independently checked by bf16_gemm_replay and the serving gate.
    set_bf16_gemm_backend("torch");
    std::optional<c10::cuda::CUDAGuard> guard;
    const PackageKernels* kernels=nullptr;
    if(!cpu){guard.emplace(device);kernels=&qwen_package_kernels(device.index(),argv[1]);}
    std::string root=cpu?argv[2]:argv[3];
    auto config=Glm5NextConfig::from_model_directory(root);
    SafetensorsFile f(root+"/fixture.safetensors");
    Unquantized unquant;
    std::int64_t index=0;
    auto cases=read(root+"/cases.json");
    for(const auto& row:cases.array()) {
      const auto& r=row.object();auto prefix="case"+std::to_string(index++)+".";
      const bool fused=r.at("fused").boolean();
      const auto rank=r.at("rank").integer(),T=r.at("length").integer();
      auto get=[&](const char* n){return load(f,prefix+n,device);};
      AutotuneTable tuning(package_tuning?kernels->data("tuning"):
          json::Value(json::Value::Object{{"triton",cpu?json::Value(json::Value::Array{}):r.at("tuning")}}));
      const auto id=r.contains("layer_id")?r.at("layer_id").integer():0;
      const auto module="model.layers."+std::to_string(id)+".self_attn";
      const auto backend=r.contains("prefill_backend")?r.at("prefill_backend").string():"triton";
      const LinearAttnBackends backends{"triton",backend,"triton"};
      std::optional<double> lower;
      const auto& linear=config.text_config().object().at("linear_attn_config").object();
      if(auto i=linear.find("gate_lower_bound");i!=linear.end() && !i->second.is_null()) lower=i->second.number();
      ModelWeights weights;
      Glm5NextLinearAttention layer(weights,config,fused?nullptr:&unquant,module,id,0,
          kernels,&tuning,device,{rank,r.contains("tp_size")?r.at("tp_size").integer():4},cpu?at::kFloat:at::kBFloat16,backends);
      for(auto& [name,p]:weights.parameters) {
        auto relative=name.substr(module.size()+1);
        auto value=load(f,prefix+"param."+relative,device);
        if(p->data.sizes()!=value.sizes())throw std::runtime_error("layer parameter shape mismatch: "+relative);
        p->data.copy_(value);
      }
      auto hidden=get("hidden");auto p=layer.input_projections(hidden);
      exact(p.qkv,get("qkv"),prefix+"projection qkv");
      exact(p.beta,get("beta"),prefix+"projection beta");
      exact(p.forget_gate,get("forget_gate"),prefix+"projection forget gate");
      exact(p.output_gate,get("output_gate"),prefix+"projection output gate");
      if(!cpu) {
        auto d=layer.state_descriptor();MambaStatePool pool(5,device);
        pool.reserve_kda_layers(1,d);pool.register_kda_layer(d);
        pool.kda_convolution_state(0).copy_(get("conv"));
        auto indices=at::ones({1},at::TensorOptions().device(device).dtype(at::kInt));
        auto batch=GatedDeltaBatch::extend({T},{0},indices);
        ForwardBatch forward;forward.forward_mode=ForwardMode::EXTEND;
        HybridLinearAttnBackend hybrid(std::make_unique<AttentionBackend>(),
            std::make_unique<KDAAttnBackend>(*kernels,tuning,backends,lower),{id+1});
        ForwardContextScope context({hybrid});
        auto output=layer.forward(hidden,forward,batch,pool);
        exact(output,get("output"),prefix+"full layer output");
        exact(pool.kda_temporal_state(0),get("state"),prefix+"full layer state");
        exact(pool.kda_convolution_state(0),get("conv_after"),prefix+"full layer conv");
        if(backend=="flashinfer") {
          KDAPrefillGraphMetadata graph_meta(T,false,device,128,true);
          graph_meta.fill({T},{0},indices);
          const auto reset=[&] { pool.kda_temporal_state(0).zero_(); pool.kda_convolution_state(0).copy_(get("conv")); };
          const auto run=[&] { return layer.forward(hidden,forward,batch,pool,nullptr,&graph_meta); };
          const auto verify=[&](const at::Tensor& value) {
            exact(value,get("graph_output"),prefix+"full layer static output");
            exact(pool.kda_temporal_state(0),get("graph_state"),prefix+"full layer static state");
            exact(pool.kda_convolution_state(0),get("graph_conv"),prefix+"full layer static conv");
          };
          reset(); verify(run());
          const c10::cuda::CUDAStreamGuard stream(c10::cuda::getStreamFromPool(false,device.index()));
          reset(); C10_CUDA_CHECK(cudaDeviceSynchronize());
          at::cuda::CUDAGraph graph;
          graph.capture_begin(at::cuda::graph_pool_handle(),cudaStreamCaptureModeThreadLocal);
          auto captured=run(); graph.capture_end();
          hidden.zero_(); reset(); graph.replay();
          if(at::count_nonzero(captured).item<int64_t>()) throw std::runtime_error("KDA layer graph ignored changed hidden states");
          hidden.copy_(get("hidden")); reset(); graph.replay(); verify(captured);
        }
      }
      std::cout<<prefix<<(cpu?"CPU projections":"GPU full layer/hybrid backend/state")<<" exact\n";
    }
    if(index==0)throw std::runtime_error("expected nonempty KDA layer fixture");
  }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
