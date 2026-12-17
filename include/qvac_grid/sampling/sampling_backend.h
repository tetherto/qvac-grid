#pragma once

#include <string_view>

namespace qvac_grid {

// --sampling-backend.
enum class SamplingBackend { kFlashInfer, kPyTorch };

// --sampling-backend: `flag` (empty when unset) resolves to flashinfer by
// default (every package ships FlashInfer's sampling kernels), pytorch under
// --enable-deterministic-inference whatever the flag says. ascend and other
// backends are rejected.
[[nodiscard]] SamplingBackend resolve_sampling_backend(std::string_view flag,
                                                       bool enable_deterministic_inference);

}  // namespace qvac_grid
