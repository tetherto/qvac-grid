#include "qvac_grid/models/deepseek_v4/deepseek_v4_hyperconnection.h"
#include <cuda_runtime_api.h>
#include <cmath>
#include <stdexcept>
namespace qvac_grid {
namespace {
std::int64_t sm_count(const at::Tensor& fn) {
  int sms = 0;
  if (!fn.is_cuda() || cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount,
                                             fn.get_device()) != cudaSuccess)
    throw std::runtime_error("cannot query CUDA SM count for MHC dispatch");
  return sms;
}
MhcParams parameters(const DeepseekV4ModelConfig& config) {
  if (config.hidden_size != 4096 || config.hc_mult != 4 || config.hc_sinkhorn_iters != 20 ||
      std::abs(config.rms_norm_eps - 1e-6) > 1e-12 || std::abs(config.hc_eps - 1e-6) > 1e-12)
    throw std::runtime_error("DeepSeek configuration does not match the packaged MHC ABI");
  return {config.hc_mult, config.hidden_size, config.rms_norm_eps, config.hc_eps,
          kDeepseekV4MhcPostMultValue, config.hc_sinkhorn_iters};
}
}  // namespace
DeepseekV4Hyperconnection::DeepseekV4Hyperconnection(
    const DeepseekV4Weights& weights,
    const DeepseekV4ModelConfig& config,
    DeepseekAotOps& ops,
    DeepGemmAot& deep_gemm,
    std::int64_t layer_id,
    std::string kind)
    : DeepseekV4Hyperconnection(
          weights, config, ops, deep_gemm,
          "model.layers." + std::to_string(layer_id) + ".hc_" + kind) {
  if (kind != "attn" && kind != "ffn")
    throw std::invalid_argument("DeepSeek hyperconnection kind must be attn or ffn");
}

DeepseekV4Hyperconnection::DeepseekV4Hyperconnection(
    const DeepseekV4Weights& weights, const DeepseekV4ModelConfig& config,
    DeepseekAotOps& ops, DeepGemmAot& /*deep_gemm: the package mHC kernels own the prenorm*/, std::string prefix)
    : normal_(std::make_unique<MHC>(weights.tensor(prefix + "_fn"), weights.tensor(prefix + "_scale"),
          weights.tensor(prefix + "_base"), parameters(config),
          sm_count(weights.tensor(prefix + "_fn")), ops.mhc_kernels())) {}
}  // namespace qvac_grid
