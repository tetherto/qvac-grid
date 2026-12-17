#include "qvac_grid/models/deepseek_v4/deepseek_v4_moe.h"
#include "qvac_grid/layers/moe/marlin_runner.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/model_loader/torch_checkpoint.h"
#include "qvac_grid/models/deepseek_v41/deepseek_v41_weight_loader.h"
#include <iostream>
#include <fstream>
using namespace qvac_grid;
int main(int argc,char** argv) {
  if(argc!=4 && argc!=5) return 77;
  try {
    auto package=std::make_shared<AotKernelPackage>(KernelManifest::from_file(argv[2]),argv[3]);
    PackageKernels kernels(package,0); DeepseekAotOps ops(*package,0);
    TorchCheckpoint input(argv[1]);
    auto get=[&](const std::string& key){return input.view(key).cuda();};
    if(argc==5 && std::string(argv[4])=="--dspark-router") {
      int checked=0;
      for(int stage=0;stage<3;++stage)for(auto rows:{1,5,6,16}) {
        const auto prefix="stage."+std::to_string(stage)+".";
        const auto key=prefix+std::to_string(rows)+".";
        auto actual=ops.tiny_router_gemm(get(key+"x"),get(prefix+"gate"));
        if(!at::equal(actual.cpu().view(at::kByte),input.view(key+"output").view(at::kByte)))
          throw std::runtime_error("DSpark router mismatch: "+key);
        ++checked;
      }
      std::cout<<checked<<" exact original-checkpoint DSpark router outputs\n";return 0;
    }
    if(argc==5) {
      std::ifstream metadata(std::filesystem::path(argv[1])/"shape.txt");
      DeepseekV4ModelConfig c; std::int64_t tp;
      metadata>>c.hidden_size>>c.moe_intermediate_size>>c.n_routed_experts
              >>c.num_experts_per_tok>>c.n_shared_experts>>c.swiglu_limit>>tp
              >>c.routed_scaling_factor;
      if(!metadata) throw std::runtime_error("invalid real MoE fixture metadata");
      c.n_group=1; c.topk_group=1; c.scoring_func="sqrtsoftplus"; c.norm_topk_prob=true; c.moe_runner_backend="marlin";
      const auto local=c.moe_intermediate_size/tp*c.n_shared_experts;
      LinearOptions options{.bias=false};
      MergedColumnParallelLinear up(c.hidden_size,{local,local},options);
      RowParallelLinear down(local,c.hidden_size,options,true,false);
      auto gate=at::zeros({c.n_routed_experts,c.hidden_size},at::TensorOptions().dtype(at::kBFloat16).device(at::kCUDA));
      auto bias=at::zeros({c.n_routed_experts},gate.options().dtype(at::kFloat));
      DeepseekV4RoutingOutput routing; routing.weights=get("weights");
      MarlinMoeTrace alignment;
      alignment.sorted_token_ids=get("sorted"); alignment.expert_ids=get("experts");
      alignment.num_tokens_post_padded=get("count");
      MarlinMoeTrace result;
      if(std::string(argv[4])=="native-weights") {
        // Native loading, Mxfp4MarlinMoEMethod padding and repacking against
        // the recorded processed parameters, then the shared runner.
        std::ifstream layer_file(std::filesystem::path(argv[1])/"layer.txt");
        std::int64_t layer;layer_file>>layer;
        if(!layer_file)throw std::runtime_error("missing native weight layer");
        DeepseekV41ExpertWeights native(c.n_routed_experts,c.hidden_size,c.moe_intermediate_size,0,tp,at::Device(at::kCUDA,0));
        ModelWeights parameters;std::map<std::string,DeepseekV41ExpertLoader> loaders;
        native.bind(parameters,"model.layers."+std::to_string(layer)+".mlp.experts",loaders);
        TorchCheckpoint checkpoint(std::filesystem::path(argv[1])/"checkpoint");
        deepseek_v41_load_weights(checkpoint,parameters,layer+1,c.n_routed_experts,false,loaders);
        DeepseekV2MoE moe(c,ops,kernels.deep_gemm().num_sms(),up,down,gate,bias,
            native.w13,native.w2,native.s13,native.s2,tp,true);
        for(const auto& [name,actual]:std::vector<std::pair<std::string,at::Tensor>>{
            {"w13",moe.routed_w13()},{"w2",moe.routed_w2()},{"s13",moe.routed_w13_scale()},{"s2",moe.routed_w2_scale()}}) {
          if(!at::equal(actual.cpu().view(at::kByte),input.view(name).view(at::kByte)))
            throw std::runtime_error("native checkpoint packing differs: "+name);
          std::cout<<"native "<<name<<" exact=1\n";
        }
        result=moe.routed_experts_trace(get("x"),routing,&alignment);
      } else {
        // The recorded processed parameters through the shared Marlin runner.
        MoeRunnerConfig runner;
        runner.num_experts=runner.num_local_experts=c.n_routed_experts;
        runner.hidden_size=c.hidden_size;
        runner.intermediate_size_per_partition=c.moe_intermediate_size/tp;
        runner.top_k=c.num_experts_per_tok;
        runner.swiglu_limit=c.swiglu_limit;
        runner.inplace=false;
        MarlinMoeQuantInfo quant;
        quant.w13_qweight=get("w13"); quant.w2_qweight=get("w2");
        quant.w13_scales=get("s13"); quant.w2_scales=get("s2");
        result=fused_marlin_moe(get("x"),{routing.weights,routing.ids,routing.logits},quant,runner,
            make_marlin_moe_kernels(kernels),kernels.deep_gemm().num_sms(),&alignment);
      }
      int failed=0;
      for(const auto& [name,actual]:std::vector<std::pair<std::string,at::Tensor>>{
          {"activated",result.activated},{"down",result.down.flatten(0,1)},{"output",result.output}}) {
        auto expected=input.view(name),host=actual.cpu();
        bool exact=at::equal(host.contiguous().view(at::kByte),expected.contiguous().view(at::kByte));
        std::cout<<name<<" exact="<<exact<<" max_abs="
                 <<(host.to(at::kFloat)-expected.to(at::kFloat)).abs().max().item<float>()<<'\n';
        failed+=!exact;
      }
      return failed ? 1 : 0;
    }
    int checks=0;
    for(auto intermediate:{256,288,384}) {
      const auto prefix=std::to_string(intermediate)+".";
      DeepseekV4ModelConfig c;
      // The V4.1 DSpark draft router shape: 128 experts, top-3, hidden 5120.
      c.hidden_size=5120; c.moe_intermediate_size=intermediate;
      c.n_routed_experts=128; c.num_experts_per_tok=3; c.n_shared_experts=1;
      c.n_group=1; c.topk_group=1; c.scoring_func="sqrtsoftplus";
      c.norm_topk_prob=true; c.routed_scaling_factor=1.5; c.swiglu_limit=10; c.moe_runner_backend="marlin";
      LinearOptions options{.bias=false,.device=at::Device(at::kCUDA,0)};
      MergedColumnParallelLinear up(c.hidden_size,{intermediate,intermediate},options);
      RowParallelLinear down(intermediate,c.hidden_size,options,true,false);
      up.param("weight").data.copy_(get(prefix+"up"));
      down.param("weight").data.copy_(get(prefix+"down"));
      auto gate=get(prefix+"gate"),bias=get(prefix+"bias");
      DeepseekV2MoE moe(c,ops,kernels.deep_gemm().num_sms(),up,down,gate,bias,
          get(prefix+"w13"),get(prefix+"w2"),get(prefix+"s13"),get(prefix+"s2"),1,true);
      // prepare_moe_mxfp4_layer_for_marlin, including padded intermediates.
      for(const auto& [name,actual]:std::vector<std::pair<std::string,at::Tensor>>{
          {"pw13",moe.routed_w13()},{"pw2",moe.routed_w2()},{"ps13",moe.routed_w13_scale()},{"ps2",moe.routed_w2_scale()}}) {
        if(!at::equal(actual.cpu().contiguous().view(at::kByte),input.view(prefix+name).contiguous().view(at::kByte)))
          throw std::runtime_error("MXFP4 Marlin processing mismatch: "+prefix+name);
        ++checks;
      }
      for(auto rows:{1,7,33,129}) {
        const auto key=prefix+std::to_string(rows)+".";
        auto x=get(key+"x");
        const auto compare=[&](const std::string& name,const at::Tensor& actual) {
          auto expected=input.view(key+name);
          if(!at::equal(actual.cpu().contiguous().view(at::kByte),expected.contiguous().view(at::kByte)))
            throw std::runtime_error("MoE mismatch: "+key+name+" max_abs="+
              std::to_string((actual.cpu().to(at::kFloat)-expected.to(at::kFloat)).abs().max().item<float>()));
          ++checks;
        };
        auto routing=moe.route(x,{});
        compare("logits",routing.logits); compare("ids",routing.ids); compare("weights",routing.weights);
        MarlinMoeTrace alignment;
        alignment.sorted_token_ids=get(key+"sorted");
        alignment.expert_ids=get(key+"experts");
        alignment.num_tokens_post_padded=get(key+"count");
        compare("routed",moe.routed_experts_trace(x,routing,&alignment).output);
        compare("shared",moe.shared_expert(x));
      }
    }
    for(const std::string label:{"model_router","v4_router"}) for(auto rows:{1,7,16}) {
      const auto key=label+"."+std::to_string(rows)+".";
      auto out=ops.tiny_router_gemm(get(key+"x"),get(label+".gate"));
      if(!at::equal(out.cpu().view(at::kByte),input.view(key+"output").view(at::kByte)))
        throw std::runtime_error("V4.1 model router GEMM mismatch");
      ++checks;
    }
    std::cout<<checks<<" byte-identical MXFP4 Marlin MoE parameters and outputs\n";
  } catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
}
