#pragma once

#include "qvac_grid/entrypoints/server_args.h"
#include <functional>

namespace qvac_grid {
// Resolved launch facts borrowed by the speculative-decoding checks.
// Algorithm aliases are resolved before these checks. No platform or scheduler
// owner.
struct SpeculativeValidationContext {
  std::string device;
  bool disaggregation_decode = false;
  bool disaggregation_decode_enable_radix_cache = false;
  bool dp_spec_prefill_coordination = false;
  bool enable_multi_layer_eagle = false;
  std::function<void(const std::string&)> warning;
};
// The common checks before algorithm dispatch. Registry
// validation and adaptive resolution keep their separate existing boundaries.
void validate_speculative_server_args(ServerArgs&, const SpeculativeValidationContext&);
}  // namespace qvac_grid
