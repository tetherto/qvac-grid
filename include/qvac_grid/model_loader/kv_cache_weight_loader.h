#pragma once
#include "qvac_grid/model_loader/model_weights.h"
#include "qvac_grid/layers/quantization/modelopt_quant.h"

namespace qvac_grid {
// ModelOptQuantConfig.get_quant_method(RadixAttention).
inline bool has_modelopt_kv_cache_method(const QuantizationConfig* config) {
  const auto* modelopt = dynamic_cast<const ModelOptQuantConfig*>(config);
  return modelopt && modelopt->kv_cache_quant_algo() &&
         !modelopt->kv_cache_quant_algo()->empty();
}

// BaseKVCacheMethod, CUDA e4m3fn scales (no FNUZ conversion).
inline void process_kv_cache_scales(at::Tensor& key, at::Tensor& value) {
  auto k = key.item<double>(), v = value.item<double>();
  if (k > 0 && v > 0) {
    // Separate positive scales are preserved.
  } else if (k <= 0 && v <= 0) {
    k = v = 1.0;
  } else {
    TORCH_CHECK(k > 0, "KV cache k_scale must be positive when only one scale is valid");
    k = v = std::max(k, v);
  }
  key.fill_(k);
  value.fill_(v);
}

inline void register_kv_cache_scales(ModelWeights& weights, const std::string& prefix,
                                     const QuantizationConfig* config,
                                     at::Tensor& key, at::Tensor& value) {
  if (!has_modelopt_kv_cache_method(config)) return;
  key.fill_(-1.0);
  value.fill_(-1.0);
  weights.add(prefix + ".attn.k_scale", key, {}, false);
  weights.add(prefix + ".attn.v_scale", value, {}, false);
  weights.after_loading.push_back([&key, &value] { process_kv_cache_scales(key, value); });
}
}  // namespace qvac_grid
