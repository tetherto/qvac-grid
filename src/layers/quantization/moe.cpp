#include "qvac_grid/layers/quantization/fp8.h"
#include "qvac_grid/layers/quantization/modelopt_quant.h"
#include "qvac_grid/layers/moe/quant_methods.h"
#include "qvac_grid/layers/moe/mxfp4_flashinfer.h"
#include "qvac_grid/layers/moe/mxfp4_flashinfer_trtllm.h"
#include "qvac_grid/layers/moe/mxfp4_humming.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/layers/moe/fp8_flashinfer_trtllm.h"
#include <stdexcept>
#include <cuda_runtime_api.h>
#include <c10/cuda/CUDAException.h>

namespace qvac_grid {
namespace {
std::string moe_backend = "auto", fp4_backend = "auto", speculative_moe_backend = "auto";
}
void initialize_quantization_backends(std::string moe, std::string fp4, std::string speculative_moe) {
  if (moe == "triton_kernel" || moe == "triton_kernels")
    throw std::invalid_argument("the triton_kernels MoE runner is not supported");
  speculative_moe_backend = resolve_speculative_moe_runner_backend(speculative_moe, moe);
  moe_backend = moe.empty() ? "auto" : std::move(moe);
  fp4_backend = fp4.empty() ? "auto" : std::move(fp4);
}
const std::string& moe_runner_backend() { return moe_backend; }
const std::string& speculative_moe_runner_backend() { return speculative_moe_backend; }
const std::string& fp4_gemm_backend() { return fp4_backend; }
int device_capability(const at::Device& device) {
  if (!device.is_cuda()) return 0;
  int major = 0, minor = 0;
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device.index()));
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device.index()));
  return major * 10 + minor;
}
std::string resolve_fp4_gemm_backend(std::string_view requested, int capability) {
  if (!requested.empty() && requested != "auto") {
    for (const auto name : {"marlin", "flashinfer_cutlass", "flashinfer_cutedsl",
                            "flashinfer_cudnn", "flashinfer_trtllm"})
      if (requested == name) return std::string(requested);
    throw std::invalid_argument("unknown --fp4-gemm-backend " + std::string(requested));
  }
  // Every SM10x device counts as SM100 (the build's CUDA toolkit is newer
  // than 12.8).
  if (capability / 10 == 10) return "flashinfer_cutedsl";
  if (capability >= 80 && capability < 100) return "marlin";
  return "flashinfer_cutlass";
}
std::string resolve_sm100_family_moe_runner_backend(std::string_view quantization,
    std::string_view a2a, std::string_view requested, int capability) {
  if (capability / 10 == 10 && (a2a.empty() || a2a == "none") &&
      (requested.empty() || requested == "auto") &&
      (quantization.empty() || quantization == "fp8" || quantization == "modelopt_fp8" ||
       quantization == "modelopt_fp4" || quantization == "modelopt_mixed"))
    return "flashinfer_trtllm";
  return requested.empty() ? "auto" : std::string(requested);
}
std::string resolve_speculative_moe_runner_backend(std::string_view requested,
    std::string_view target) {
  if (requested == "triton_kernel" || requested == "triton_kernels")
    throw std::invalid_argument("the triton_kernels speculative MoE runner is not supported");
  if (!requested.empty()) return std::string(requested);
  if (target == "flashinfer_megamoe") return "flashinfer_trtllm";
  if (target.starts_with("lora_")) return "auto";
  return target.empty() ? "auto" : std::string(target);
}
std::string resolve_moe_runner_backend(std::string_view quantization,
    bool fp4_experts, std::string_view requested, int capability) {
  if (requested == "triton_kernel" || requested == "triton_kernels")
    throw std::invalid_argument("the triton_kernels MoE runner is not supported");
  if (!requested.empty() && requested != "auto") return std::string(requested);
  if (fp4_experts && (capability == 90 || capability == 100 || capability == 103 ||
                      capability == 120 || capability == 121))
    return "flashinfer_mxfp4";
  if (quantization == "modelopt_fp4") {
    if (capability >= 80 && capability < 100) return "marlin";
    if (capability == 110 || capability == 120 || capability == 121)
      return "flashinfer_cutlass";
    return "auto";
  }
  return "triton";
}
std::unique_ptr<FusedMoEMethodBase> QuantizationConfig::get_quant_method(
    const FusedMoE&, std::string_view prefix) const {
  throw std::invalid_argument(get_name() + " FusedMoE method is not ported: " + std::string(prefix));
}
std::unique_ptr<FusedMoEMethodBase> Fp8Config::get_quant_method(
    const FusedMoE& layer, std::string_view prefix) const {
  if (is_layer_skipped(prefix, ignored_layers_, packed_modules_mapping_)) return nullptr;
  const auto& b = layer.method_config();
  const auto runner = resolve_moe_runner_backend(get_name(), is_fp4_experts,
                                                b.runner_backend, b.capability);
  if (is_fp4_experts) {
    if (runner == "marlin")
      return std::make_unique<Mxfp4MarlinMoEMethod>();
    if (runner == "flashinfer_mxfp4" &&
        (b.capability == 90 || b.capability == 120 || b.capability == 121))
      return std::make_unique<Mxfp4FlashinferCutlassMoEMethod>();
    if (runner == "humming")
      return std::make_unique<Mxfp4HummingMoEMethod>();
    // TRT-LLM experts on SM100/SM103; W4A16 on SM90 and MXFP8xMXFP4 on SM12x above.
    if (runner == "flashinfer_mxfp4" && (b.capability == 100 || b.capability == 103))
      return std::make_unique<Mxfp4FlashinferTrtllmMoEMethod>();
    if (runner == "flashinfer_mxfp4")
      throw std::invalid_argument("Mxfp4FlashinferTrtllmMoEMethod is not ported on SM" +
                                  std::to_string(b.capability) + " at " + std::string(prefix));
  }
  // Fp8MoEMethod.create_moe_runner on flashinfer_trtllm: the block-quant
  // branch of fused_experts_none_to_flashinfer_trtllm_fp8 (DeepSeekFp8).
  if (runner == "flashinfer_trtllm") {
    if (!weight_block_size_)
      throw std::invalid_argument("flashinfer_trtllm per-tensor FP8 MoE "
          "(trtllm_fp8_per_tensor_scale_moe) is not ported: " + std::string(prefix));
    return std::make_unique<Fp8BlockFlashinferTrtllmMoEMethod>(*weight_block_size_);
  }
  return std::make_unique<Fp8MoEMethod>();
}
std::unique_ptr<FusedMoEMethodBase> ModelOptFp4Config::get_quant_method(
    const FusedMoE& layer, std::string_view prefix) const {
  if (is_layer_excluded(prefix)) return nullptr;
  const auto& b = layer.method_config();
  const auto runner = resolve_moe_runner_backend(get_name(), false,
                                                b.runner_backend, b.capability);
  if (runner == "humming")
    return std::make_unique<Mxfp4HummingMoEMethod>(Mxfp4HummingMoEMethod::Format::nvfp4);
  if (b.capability < 100 && runner != "marlin")
    throw std::invalid_argument("Current platform does not support NVFP4 with --moe-runner-backend " + runner);
  // The TRT-LLM branch (use_flashinfer_trtllm).
  if (runner == "flashinfer_trtllm") return std::make_unique<ModelOptNvFp4TrtllmMoEMethod>();
  return std::make_unique<ModelOptNvFp4FusedMoEMethod>();
}
std::unique_ptr<FusedMoEMethodBase> ModelOptMixedPrecisionConfig::get_quant_method(
    const FusedMoE& layer, std::string_view prefix) const {
  if (is_layer_excluded(prefix)) return nullptr;
  const auto algo = resolve_quant_algo(prefix);
  if (!algo) return nullptr;
  if (*algo == "NVFP4") return nvfp4_config_->get_quant_method(layer, prefix);
  // Fp8MoEMethod(fp8_block_config): block-FP8 experts, for example the MTP
  // draft experts of NVFP4 exports. The Triton runner covers [128, 128].
  if (*algo == "FP8_PB_WO" || *algo == "FP8_BLOCK_SCALES") {
    if (fp8_block_size_ != 128)
      throw std::invalid_argument("modelopt_mixed FusedMoE: block-FP8 experts with group_size " +
                                  std::to_string(fp8_block_size_) + " are not ported at " +
                                  std::string(prefix) + "; the Triton runner covers [128, 128]");
    return std::make_unique<Fp8MoEMethod>();
  }
  throw std::invalid_argument("modelopt_mixed FusedMoE: unsupported algorithm " + *algo);
}
}  // namespace qvac_grid
