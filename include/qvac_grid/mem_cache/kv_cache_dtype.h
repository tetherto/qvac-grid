#pragma once

#include <c10/core/ScalarType.h>
#include <stdexcept>
#include <string>
#include <string_view>

namespace qvac_grid {
// Supported dense KV choices. Quantization belongs to the current runner: an
// unquantized MTP does not inherit the target checkpoint's automatic FP8
// choice, but does inherit an explicit flag.
inline c10::ScalarType resolve_kv_cache_dtype(std::string_view requested,
    c10::ScalarType model_dtype, bool model_has_fp8_kv_quantization = false) {
  if (requested == "auto")
    return model_has_fp8_kv_quantization ? c10::ScalarType::Float8_e4m3fn : model_dtype;
  if (requested == "fp8_e4m3") return c10::ScalarType::Float8_e4m3fn;
  if (requested == "fp8_e5m2") return c10::ScalarType::Float8_e5m2;
  if (requested == "bf16" || requested == "bfloat16") return c10::ScalarType::BFloat16;
  throw std::invalid_argument("Unsupported dense kv_cache_dtype: " + std::string(requested));
}
}  // namespace qvac_grid
