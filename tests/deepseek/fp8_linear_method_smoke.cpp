// DeepSeek V4's dense projections on the shared parallel linears, at TP4
// ranks 0 and 3, three ways:
// - checkpoint: the layer loaded from the full checkpoint tensors through
//   the linears' weight loaders (DeepSeek V4's checkpoint names mapped as its
//   load_weights maps them, the fused wqkv_a concatenated), with Fp8Config
//   from the checkpoint (scale_fmt ue8m0);
// - model: the layer the model builds (deepseek_v4_linear_options and
//   deepseek_v4_load_linear over DeepseekV4Weights' presharded tensors);
// - reference: the native block-FP8 linear the model ran before the shared
//   layers (deepgemm_w8a8_block_fp8_linear with UE8M0 activation scales on
//   DeepseekV4Weights' tensors; F.linear for the unquantized weights_proj).
// Parameters and outputs must be byte-identical across all three.
//
//   fp8_linear_method_smoke MODEL MANIFEST ARTIFACT_DIR DEVICE

#include "qvac_grid/kernels/aot_kernel_package.h"
#include "qvac_grid/kernels/deep_gemm_aot.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_linear.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_model_config.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_weights.h"
#include "qvac_grid/layers/quantization/fp8.h"
#include "qvac_grid/model_loader/kernel_manifest.h"
#include "qvac_grid/layers/linear/linear.h"
#include "qvac_grid/kernels/package_kernels.h"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>

#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace qvac_grid;

enum class Kind { Replicated, Column, Merged, Row };

struct Projection {
  std::string name;
  Kind kind;
  std::string prefix;                    // the layer's module name
  std::vector<std::string> native;       // DeepseekV4Weights modules
  std::vector<std::string> checkpoint;   // checkpoint modules, in order
  bool quantized = true;
};

bool same_bytes(const at::Tensor& a, const at::Tensor& b) {
  return a.sizes() == b.sizes() && a.scalar_type() == b.scalar_type() &&
         at::equal(a.contiguous().view(at::kByte), b.contiguous().view(at::kByte));
}

std::unique_ptr<LinearBase> make_layer(Kind kind, std::int64_t columns,
                                       const std::vector<std::int64_t>& rows,
                                       const LinearOptions& options) {
  std::int64_t total = 0;
  for (const auto r : rows) total += r;
  switch (kind) {
    case Kind::Replicated:
      return std::make_unique<ReplicatedLinear>(columns, total, options);
    case Kind::Column:
      return std::make_unique<ColumnParallelLinear>(columns, total, options);
    case Kind::Merged:
      return std::make_unique<MergedColumnParallelLinear>(columns, rows, options);
    case Kind::Row:
      return std::make_unique<RowParallelLinear>(columns, total, options, true, false);
  }
  throw std::logic_error("unknown kind");
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc != 5)
      throw std::runtime_error("usage: fp8_linear_method_smoke MODEL MANIFEST ARTIFACT_DIR DEVICE");
    const char* ptx_jit = std::getenv("CUDA_DISABLE_PTX_JIT");
    if (!ptx_jit || std::string(ptx_jit) != "1")
      throw std::runtime_error("CUDA_DISABLE_PTX_JIT=1 is required");
    const std::string model = argv[1];
    const int device_index = std::stoi(argv[4]);
    c10::cuda::CUDAGuard guard(device_index);
    const at::Device device(at::kCUDA, device_index);
    const auto config = DeepseekV4ModelConfig::from_model_directory(model);
    auto package = std::make_shared<AotKernelPackage>(KernelManifest::from_file(argv[2]), argv[3]);
    package->preflight("DeepseekV4ForCausalLM", "sm90", 4);
    PackageKernels kernels(package, device_index);
    TorchCheckpoint checkpoint(model);
    const auto resolved = get_quant_config(model, {});
    const auto* checkpoint_config = dynamic_cast<const Fp8Config*>(resolved.get());
    if (!checkpoint_config)
      throw std::runtime_error("the checkpoint does not resolve to Fp8Config");
    // The checkpoint's Fp8Config, scale_fmt "ue8m0" included: every path
    // quantizes activations with power-of-two scales (act_scale_ue8m0).
    if (checkpoint_config->scale_fmt() != "ue8m0")
      throw std::runtime_error("the DeepSeek V4 checkpoint's scale_fmt is not ue8m0");

    // The first C4 layer has the Indexer.
    const auto c4 = std::find(config.compress_ratios.begin(), config.compress_ratios.end(), 4);
    if (c4 == config.compress_ratios.end()) throw std::runtime_error("no C4 layer");
    const auto indexer_layer = std::to_string(c4 - config.compress_ratios.begin());
    const std::string attn = "model.layers.0.self_attn";
    const std::string mlp = "model.layers.0.mlp.shared_experts";
    const std::string index = "model.layers." + indexer_layer + ".self_attn.indexer";
    const std::string index_ckpt = "layers." + indexer_layer + ".attn.indexer";
    const std::vector<Projection> projections{
        {"wqkv_a", Kind::Replicated, attn + ".wqkv_a", {attn + ".wq_a", attn + ".wkv"},
         {"layers.0.attn.wq_a", "layers.0.attn.wkv"}},
        {"wkv", Kind::Replicated, attn + ".wkv", {attn + ".wkv"}, {"layers.0.attn.wkv"}},
        {"wq_b", Kind::Column, attn + ".wq_b", {attn + ".wq_b"}, {"layers.0.attn.wq_b"}},
        {"wo_b", Kind::Row, attn + ".wo_b", {attn + ".wo_b"}, {"layers.0.attn.wo_b"}},
        {"shared gate_up", Kind::Merged, mlp + ".gate_up_proj", {mlp + ".gate_up_proj"},
         {"layers.0.ffn.shared_experts.w1", "layers.0.ffn.shared_experts.w3"}},
        {"shared down", Kind::Row, mlp + ".down_proj", {mlp + ".down_proj"},
         {"layers.0.ffn.shared_experts.w2"}},
        {"indexer wq_b", Kind::Replicated, index + ".wq_b", {index + ".wq_b"},
         {index_ckpt + ".wq_b"}},
        {"indexer weights_proj", Kind::Replicated, index + ".weights_proj",
         {index + ".weights_proj"}, {index_ckpt + ".weights_proj"}, false},
    };
    std::size_t compared = 0;
    for (const std::int64_t rank : {0, 3}) {
      DeepseekV4Weights weights(model, config, rank, 4, device);
      weights.load_target(std::stoll(indexer_layer) + 1);
      for (const auto& p : projections) {
        const QuantizationConfig* quant_config = p.quantized ? checkpoint_config : nullptr;
        std::vector<std::int64_t> rows;
        for (const auto& module : p.checkpoint)
          rows.push_back(checkpoint.tensor_info(module + ".weight").shape.at(0));
        const auto columns = checkpoint.tensor_info(p.checkpoint.front() + ".weight").shape.at(1);
        // Fused wqkv_a is one output; merged gate_up keeps its two.
        if (p.kind != Kind::Merged && rows.size() > 1) {
          std::int64_t total = 0;
          for (const auto r : rows) total += r;
          rows = {total};
        }

        // The checkpoint path: full tensors through the weight loaders.
        LinearOptions options{.bias = false,
                              .params_dtype = at::kBFloat16,
                              .quant_config = quant_config,
                              .prefix = p.prefix,
                              .device = device,
                              .tp_group = {rank, 4},
                              .kernels = &kernels};
        auto layer = make_layer(p.kind, columns, rows, options);
        for (const auto& [param, suffix] :
             {std::pair{"weight", ".weight"}, std::pair{"weight_scale_inv", ".scale"}}) {
          auto* target = layer->parameter(param);
          if (!target) continue;
          if (p.kind == Kind::Merged) {
            // Checkpoint w1 / w3 load into gate_up_proj shards 0 / 1.
            for (std::size_t shard = 0; shard < p.checkpoint.size(); ++shard)
              target->weight_loader(*target, checkpoint.view(p.checkpoint[shard] + suffix),
                                    LoadedShardId(static_cast<std::int64_t>(shard)));
            continue;
          }
          // <module>.scale -> weight_scale_inv; wq_a / wkv rows concatenated
          // into wqkv_a.
          std::vector<at::Tensor> parts;
          for (const auto& module : p.checkpoint) parts.push_back(checkpoint.view(module + suffix));
          target->weight_loader(*target, parts.size() == 1 ? parts.front() : at::cat(parts, 0),
                                LoadedShardId());
        }
        layer->process_weights_after_loading();

        // The model path: DeepseekV4Weights' presharded tensors.
        auto model_layer = make_layer(
            p.kind, columns, rows,
            deepseek_v4_linear_options(weights, kernels, p.prefix, p.quantized));
        deepseek_v4_load_linear(*model_layer, weights, p.native, /*keep_sources=*/true);

        const std::string method(layer->quant_method().name());
        if (std::string(model_layer->quant_method().name()) != method)
          throw std::runtime_error(p.name + ": the model layer has another quant method");
        for (const char* param : {"weight", "weight_scale_inv"}) {
          if (!layer->parameter(param)) continue;
          std::vector<at::Tensor> parts;
          for (const auto& module : p.native)
            parts.push_back(weights.tensor(module + "." + param));
          const at::Tensor native = parts.size() == 1 ? parts.front() : at::cat(parts, 0);
          if (!same_bytes(layer->param(param).data, native) ||
              !same_bytes(model_layer->param(param).data, native))
            throw std::runtime_error(p.name + " rank " + std::to_string(rank) + ": loaded " +
                                     param + " differs from DeepseekV4Weights");
        }
        const at::Tensor& weight = layer->param("weight").data;
        const auto input_size = weight.size(1);
        for (const std::int64_t m : {1, 5, 64, 257}) {
          const auto input =
              at::sin(at::arange(m * input_size,
                                 at::TensorOptions().device(device).dtype(at::kFloat)) *
                      0.001)
                  .to(at::kBFloat16)
                  .reshape({m, input_size});
          const at::Tensor reference =
              method == "Fp8LinearMethod"
                  ? deepgemm_w8a8_block_fp8_linear(kernels, input, weight,
                                                   layer->param("weight_scale_inv").data,
                                                   /*act_scale_ue8m0=*/true)
                  : at::matmul(input, weight.t());
          if (!same_bytes(layer->forward(input), reference) ||
              !same_bytes(model_layer->forward(input), reference))
            throw std::runtime_error(p.name + " rank " + std::to_string(rank) + " M=" +
                                     std::to_string(m) + ": output differs from the reference");
          ++compared;
        }
        std::cout << "rank " << rank << ' ' << p.name << ": " << method << " identical\n";
      }
    }
    std::cout << "fp8_linear_method_smoke: " << compared << " outputs identical\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "fp8_linear_method_smoke: FAIL: " << error.what() << '\n';
    return 1;
  }
}
