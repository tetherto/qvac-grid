#pragma once

#include <stdexcept>
#include <string>
#include <string_view>

namespace qvac_grid {

// GPU capability and CUDA version that backend defaults depend on. The CUDA
// version is the build toolchain's, not the driver's.
struct CudaBackendDomain {
  int major = 0, minor = 0, cuda_version = 0;
  bool is_sm100() const { return major == 10 && cuda_version >= 12080; }
  // FlashInfer's is_sm90a_supported: SM90 with a CUDA 12.3 or newer build.
  bool is_sm90a() const { return major == 9 && cuda_version >= 12030; }
};

inline bool backend_is_auto(std::string_view value) {
  return value.empty() || value == "auto";
}

// Explicit CuTe still selects kernels by a shape-dependent heuristic; "torch"
// disables that dispatcher entirely.
inline std::string resolve_bf16_gemm_backend(std::string_view requested,
    const CudaBackendDomain& device, bool deterministic) {
  const auto value = backend_is_auto(requested)
      ? (device.is_sm100() ? (deterministic ? "torch" : "cutedsl") : "auto")
      : std::string(requested);
  if (value == "cutedsl") {
    if (deterministic)
      throw std::invalid_argument("--bf16-gemm-backend cutedsl cannot be combined with --enable-deterministic-inference");
    if (!device.is_sm100())
      throw std::invalid_argument("--bf16-gemm-backend cutedsl requires SM100/SM103 (Blackwell)");
  } else if (value != "auto" && value != "torch") {
    throw std::invalid_argument("--bf16-gemm-backend " + value + " has no native implementation");
  }
  return value;
}

// FP4 GEMM and ModelOpt NVFP4 MoE runner defaults are the shared quantization
// resolvers in layers/moe/method_config.h.

// This policy is independent of model and device; model wiring supplies a
// separate shared-expert MLP.
inline bool moe_runner_disables_shared_expert_fusion(std::string_view backend) {
  return backend == "humming" || backend == "flashinfer_cutedsl" || backend == "flashinfer_trtllm" ||
         backend == "experimental_sgl_trtllm" || backend == "flashinfer_trtllm_routed";
}

inline bool modelopt_nvfp4_router_scales_output(std::string_view backend) {
  if (backend == "marlin" || backend == "humming") return false;  // The expert sum applies the scale.
  if (backend == "flashinfer_trtllm") return true;
  throw std::invalid_argument("ModelOpt NVFP4 routing backend is not implemented: " +
                              std::string(backend));
}

// Reject backend/device pairs lacking the current serialized-NVFP4 methods.
// This is an implementation boundary, separate from the default resolution.
inline void validate_modelopt_nvfp4_backends(std::string_view linear,
    std::string_view moe, const CudaBackendDomain& device) {
  if (!((linear == "marlin" && device.major >= 8 && device.major < 10) ||
        (linear == "flashinfer_cutedsl" && device.is_sm100())))
    throw std::invalid_argument("--fp4-gemm-backend " + std::string(linear) +
                                " has no serialized NVFP4 implementation in this device package");
  if (!((moe == "marlin" && device.major >= 8 && device.major < 10) ||
        (moe == "humming" && device.major == 9) ||
        (moe == "flashinfer_trtllm" && device.is_sm100())))
    throw std::invalid_argument("--moe-runner-backend " + std::string(moe) +
                                " has no serialized NVFP4 implementation in this device package");
}

struct DsaBackendDefaults {
  std::string kv_dtype, prefill, decode;
};

// DSA KV dtype and backend defaults for ordinary CUDA DSA. Learned sinks,
// HiSparse and distributed context parallelism need other contracts.
inline DsaBackendDefaults resolve_dsa_backend_defaults(std::string_view kv_dtype,
    const CudaBackendDomain& device) {
  DsaBackendDefaults result;
  result.kv_dtype = backend_is_auto(kv_dtype)
      ? (device.major >= 10 ? "fp8_e4m3" : "bfloat16")
      : kv_dtype == "bf16" ? "bfloat16" : std::string(kv_dtype);
  if (result.kv_dtype == "fp8_e4m3") {
    result.prefill = result.decode = device.major >= 10 ? "trtllm" : "flashmla_kv";
  } else {
    result.prefill = "flashmla_sparse";
    result.decode = device.major >= 10 ? "trtllm" : "fa3";
  }
  return result;
}

// Only pooled NoPE DSA opts into the Hopper FlashInfer implementation.
// Unpooled DSA and the automatic KV dtype keep resolve_dsa_backend_defaults'
// choices.
inline DsaBackendDefaults resolve_pooled_dsa_backend_defaults(std::string_view kv_dtype,
    const CudaBackendDomain& device) {
  auto defaults = resolve_dsa_backend_defaults(kv_dtype, device);
  if (device.major == 9 && defaults.kv_dtype == "fp8_e4m3")
    defaults.prefill = defaults.decode = "flashinfer_mla_sparse";
  return defaults;
}

// Currently implemented pooled NoPE DSA cache/backend pairs. The BF16
// FlashMLA prefill contract uses FA3 for the absorbed pooled tail.
inline void validate_pooled_dsa_backends(const DsaBackendDefaults& defaults) {
  if ((defaults.kv_dtype == "bfloat16" && defaults.prefill == "flashmla_sparse" &&
       defaults.decode == "fa3") ||
      (defaults.kv_dtype == "fp8_e4m3" && defaults.prefill == "trtllm" &&
       defaults.decode == "trtllm") ||
      (defaults.kv_dtype == "fp8_e4m3" && defaults.prefill == "flashinfer_mla_sparse" &&
       defaults.decode == "flashinfer_mla_sparse")) return;
  throw std::invalid_argument("--kv-cache-dtype " + defaults.kv_dtype +
      " requires an unimplemented pooled DSA prefill/decode backend pair: " +
      defaults.prefill + "/" + defaults.decode);
}

}  // namespace qvac_grid
