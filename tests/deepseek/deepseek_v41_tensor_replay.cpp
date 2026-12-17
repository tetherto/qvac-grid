#include "qvac_grid/models/deepseek_v41/deepseek_v41_weight_loader.h"
#include "qvac_grid/layers/quantization/fp8.h"
#include "qvac_grid/models/deepseek_v4/deepseek_aot_ops.h"
#include "qvac_grid/layers/moe/mxfp4_marlin.h"
#include <cuda_runtime_api.h>
#include <iostream>

using namespace qvac_grid;
int main(int argc, char** argv) {
  try {
    if (argc != 2 && argc != 4) return 2;
    std::unique_ptr<AotKernelPackage> package;
    std::unique_ptr<DeepseekAotOps> ops;
    if (argc == 4) {
      package = std::make_unique<AotKernelPackage>(KernelManifest::from_file(argv[2]),argv[3]);
      ops = std::make_unique<DeepseekAotOps>(*package,0);
    }
    TorchCheckpoint input(std::filesystem::path(argv[1]) / "input");
    TorchCheckpoint reference(std::filesystem::path(argv[1]) / "reference");
    int checked = 0;
    for (const auto tp : {1, 2, 4, 8}) for (int rank = 0; rank < tp; ++rank) {
      Fp8Config quant(true, "dynamic", {}, std::array<std::int64_t, 2>{32,32}, {}, "ue8m0");
      LinearOptions options{.bias=false, .params_dtype=at::kBFloat16, .quant_config=&quant,
                            .tp_group={rank,tp}};
      ReplicatedLinear qkv(256, 512, options);
      MergedColumnParallelLinear gate(256, {256,256}, options);
      RowParallelLinear down(256, 256, options, true, false);
      ModelWeights parameters;
      // CPU storage differential: register the real shared parameters, without
      // the GPU-only post-load callback. Production uses ModelWeights::add(layer).
      for (auto [prefix, layer] : std::initializer_list<std::pair<const char*, LinearBase*>>{
          {"model.layers.0.self_attn.wqkv_a", &qkv},
          {"model.layers.0.mlp.shared_experts.gate_up_proj", &gate},
          {"model.layers.0.mlp.shared_experts.down_proj", &down}})
        for (const auto& name : layer->parameter_names()) parameters.add(std::string(prefix)+"."+name,layer->param(name));
      DeepseekV41ExpertWeights experts(2,256,2304,rank,tp,at::Device(at::kCPU));
      std::map<std::string,DeepseekV41ExpertLoader> loaders;
      experts.bind(parameters,"model.layers.0.mlp.experts",loaders);
      auto wo = at::empty({256,256},at::kBFloat16);
      parameters.add("model.layers.0.self_attn.wo_a.weight",wo);
      const auto layout = DeepseekV41EngramLayout::build(1,3,4,11);
      const auto total = layout.column_bounds[0].back();
      const auto [start,end] = layout.shard_range(0,total,rank,tp);
      auto table = at::empty({end-start,32},at::kFloat8_e4m3fn);
      auto scale = at::empty({end-start,1},at::kFloat8_e8m0fnu);
      parameters.add("model.layers.0.engram.embed.weight",table,deepseek_v41_engram_row_loader(total,start,end-start));
      parameters.add("model.layers.0.engram.embed.scale",scale,deepseek_v41_engram_row_loader(total,start,end-start));
      deepseek_v41_load_weights(input,parameters,1,2,true,loaders);
      for (const auto& [name,param] : parameters.parameters) {
        const auto expected = reference.view(std::to_string(tp)+"."+std::to_string(rank)+"."+name);
        if (param->data.sizes() != expected.sizes() || param->data.scalar_type() != expected.scalar_type() ||
            !at::equal(param->data.contiguous().view(at::kByte),expected.contiguous().view(at::kByte)))
          throw std::runtime_error("tensor mismatch: "+name+" TP"+std::to_string(tp)+" rank "+std::to_string(rank));
        ++checked;
      }
      if (ops) {
        // Mxfp4MarlinMoEMethod (prepare_moe_mxfp4_layer_for_marlin) pads and
        // repacks the loaded logical tensors.
        const auto cuda = [](const at::Tensor& t) { return t.to(at::Device(at::kCUDA,0)); };
        MoeRunnerConfig runner;
        runner.num_experts = runner.num_local_experts = 2;
        runner.hidden_size = 256;
        runner.intermediate_size_per_partition = 2304 / tp;
        runner.top_k = 1;
        runner.swiglu_limit = 10.0;
        int sms = 0;
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0);
        FusedMoE layer(runner, std::make_unique<Mxfp4MarlinMoEMethod>(
            Mxfp4MoeWeights{cuda(experts.w13),cuda(experts.w2),cuda(experts.s13),cuda(experts.s2)},
            make_marlin_moe_kernels(ops->kernels()), sms));
        layer.process_weights_after_loading();
        for (auto [name,tensor] : std::initializer_list<std::pair<const char*,at::Tensor*>>{
            {"w13",&layer.w13_weight},{"w2",&layer.w2_weight},
            {"s13",&layer.w13_weight_scale},{"s2",&layer.w2_weight_scale}}) {
          auto expected = reference.view(std::to_string(tp)+"."+std::to_string(rank)+".packed."+name);
          if (tensor->sizes() != expected.sizes() || !at::equal(tensor->cpu().view(at::kByte),expected.view(at::kByte)))
            throw std::runtime_error(std::string("Marlin repack mismatch: ")+name);
          ++checked;
        }
        DeepseekV41EngramTable pinned(layout,0,total,32,rank,tp,at::Device(at::kCUDA,0),EngramConfig{"cpu","none","all_reduce"},nullptr);
        ModelWeights host;
        pinned.bind(host,"table");
        for (const auto* name : {"weight","scale"}) {
          auto& param = *host.parameters.at(std::string("table.")+name);
          param.weight_loader(param,input.view(std::string("layers.0.engram.embed.")+name),{});
          auto expected = name == std::string("weight") ? table : scale;
          auto roundtrip = param.data.to(at::Device(at::kCUDA,0)).cpu();
          if (!at::equal(roundtrip.view(at::kByte),expected.view(at::kByte)))
            throw std::runtime_error("Engram pinned host copy mismatch");
          ++checked;
        }
      }
    }
    // --ep-size: each MoE EP group of TP / EP ranks stores its contiguous block
    // of experts, byte-identical to the TP1 storage of those experts narrowed
    // to the rank's moe_tp shard of the intermediate dimension, and skips the
    // other groups' experts.
    const auto load_experts = [&](std::int64_t rank, std::int64_t tp, std::int64_t ep) {
      auto experts = std::make_unique<DeepseekV41ExpertWeights>(2,256,2304,rank,tp,at::Device(at::kCPU),ep);
      ModelWeights parameters;
      std::map<std::string,DeepseekV41ExpertLoader> loaders;
      experts->bind(parameters,"model.layers.0.mlp.experts",loaders);
      for (const auto& name : input.tensor_names()) {
        if (name.find("experts.") == std::string::npos || name.find("shared_experts") != std::string::npos)
          continue;
        const auto route = deepseek_v41_weight_route(name,1,2,true,
            {"model.layers.0.mlp.experts.w13_weight","model.layers.0.mlp.experts.w2_weight",
             "model.layers.0.mlp.experts.w13_weight_scale_inv","model.layers.0.mlp.experts.w2_weight_scale_inv"});
        if (route.skip || route.expert < 0) continue;
        loaders.at(route.parameter)(*parameters.parameters.at(route.parameter),input.view(name),
                                    route.shard,route.expert);
      }
      return experts;
    };
    const auto full = load_experts(0,1,1);
    for (std::int64_t rank = 0; rank < 2; ++rank) {
      const auto ep = load_experts(rank,2,2);
      for (auto [local, whole] : std::initializer_list<std::pair<at::Tensor,at::Tensor>>{
          {ep->w13,full->w13},{ep->w2,full->w2},{ep->s13,full->s13},{ep->s2,full->s2}}) {
        if (local.size(0) != 1 ||
            !at::equal(local.contiguous().view(at::kByte),whole.narrow(0,rank,1).contiguous().view(at::kByte)))
          throw std::runtime_error("EP expert storage differs from the TP1 expert, rank "+std::to_string(rank));
        ++checked;
      }
    }
    // Hybrid EP 2 inside TP 4 (moe_tp_size 2): ranks 0-1 hold expert 0,
    // ranks 2-3 expert 1, each the moe_tp half of the TP1 intermediate. w13
    // rows are [gate; up], so a shard is the matching half of each.
    for (std::int64_t rank = 0; rank < 4; ++rank) {
      const auto hybrid = load_experts(rank,4,2);
      const auto expert = rank / 2, shard = rank % 2;
      const auto half = [&](const at::Tensor& whole, std::int64_t dim, bool gated) {
        const auto e = whole.narrow(0,expert,1);
        if (!gated) return e.narrow(dim,shard*e.size(dim)/2,e.size(dim)/2);
        const auto width = e.size(1)/2;
        return at::cat({e.narrow(1,shard*width/2,width/2),e.narrow(1,width+shard*width/2,width/2)},1);
      };
      for (auto [local, whole] : std::initializer_list<std::pair<at::Tensor,at::Tensor>>{
          {hybrid->w13,half(full->w13,1,true)},{hybrid->w2,half(full->w2,2,false)},
          {hybrid->s13,half(full->s13,1,true)},{hybrid->s2,half(full->s2,2,false)}}) {
        if (local.size(0) != 1 ||
            !at::equal(local.contiguous().view(at::kByte),whole.contiguous().view(at::kByte)))
          throw std::runtime_error("hybrid EP expert storage differs from the TP1 shard, rank "+std::to_string(rank));
        ++checked;
      }
    }
    bool rejected = false;
    try { DeepseekV41ExpertWeights bad(2,256,2304,0,4,at::Device(at::kCPU),3); }
    catch (const std::invalid_argument&) { rejected = true; }
    if (!rejected) throw std::runtime_error("EP not dividing TP must be rejected");
    std::cout << checked << " byte-identical parameter tensors\n";
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
