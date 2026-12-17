#pragma once

#include <c10/core/ScalarType.h>

#include <string_view>
#include <vector>

#include "qvac_grid/model_executor/model_adapter.h"

namespace qvac_grid {

class QuantizationConfig;
// The target's KV cache dtype, as configure_kv_cache_dtype resolves it:
// `auto` follows the checkpoint's FP8 KV quantization (else BF16), and
// `fp8_e4m3` selects FP8 e4m3 for every checkpoint. K/V scales come from the
// checkpoint when it quantizes the KV cache, else they are 1.0.
[[nodiscard]] c10::ScalarType qwen3_5_kv_cache_dtype(std::string_view requested,
                                                    const QuantizationConfig* quantization);

// Qwen3.5's architectures.
[[nodiscard]] std::vector<ModelAdapterEntry> qwen3_5_model_adapter_entries();

}  // namespace qvac_grid
