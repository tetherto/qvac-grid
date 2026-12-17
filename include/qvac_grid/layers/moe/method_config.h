#pragma once
#include "qvac_grid/layers/moe/marlin_runner.h"
#include "qvac_grid/model_loader/torch_checkpoint.h"

namespace qvac_grid {
class PackageKernels;
class ModelWeights;
struct MoeWeightSource {
  TorchCheckpoint& checkpoint;
  std::string prefix, module_path;
  at::Device device;
  int64_t first_expert;
  PackageKernels* kernels = nullptr;
  int64_t verify_width = 1;
  ModelWeights* weights = nullptr;
};
struct Nvfp4MoeWeights {
  at::Tensor w13, w2, s13, s2, g13, g2, input13, input2;
};
struct Mxfp4MoeWeights {
  at::Tensor w13, w2, s13, s2;
};
// Native bindings for the MoE quant methods. Consumed during construction;
// raw checkpoint tensors are never retained after post-load repacking.
struct MoeMethodConfig {
  std::string runner_backend;
  int capability = 0;
  const PackageKernels* kernels = nullptr;
  at::Device device = at::Device(at::kCPU);
  std::optional<MoeWeightSource> source;
  Mxfp4MoeWeights mxfp4;
  Nvfp4MoeWeights nvfp4;
  MarlinMoeKernels marlin;
  int64_t num_sms = 0, tp_size = 1, tp_rank = 0;
  bool supports_bf16_atomic_add = false;
  at::ScalarType activation_dtype = at::kBFloat16;
  // TRT-LLM NVFP4: the model routes itself and passes top-k ids and weights.
  bool precomputed_routing = false;
};
// CUDA runner selection, expressed in capability/configuration data. A
// resolved but unimplemented backend is rejected by the method/package binding.
std::string resolve_moe_runner_backend(std::string_view quantization,
    bool fp4_experts, std::string_view requested, int capability);
void initialize_quantization_backends(std::string moe, std::string fp4,
                                      std::string speculative_moe = {});
const std::string& moe_runner_backend();
// The draft model's MoE runner: --speculative-moe-runner-backend, else the
// target's (resolve_speculative_moe_runner_backend).
const std::string& speculative_moe_runner_backend();
const std::string& fp4_gemm_backend();
int device_capability(const at::Device& device);
std::string resolve_fp4_gemm_backend(std::string_view requested, int capability);
// The MoE runner default for the DeepSeek-family architectures; the model
// adapter states membership, this shared policy owns the rule.
std::string resolve_sm100_family_moe_runner_backend(std::string_view quantization,
    std::string_view a2a_backend, std::string_view requested, int capability);
// An explicit --speculative-moe-runner-backend wins; otherwise the draft
// inherits the resolved target runner, except flashinfer_megamoe ->
// flashinfer_trtllm and a target-only lora_* runner -> auto.
std::string resolve_speculative_moe_runner_backend(std::string_view requested,
    std::string_view target_runner_backend);
}  // namespace qvac_grid
