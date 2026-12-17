#include "qvac_grid/entrypoints/speculative_server_args.h"
#include <stdexcept>

namespace qvac_grid {
void validate_speculative_server_args(ServerArgs& args, const SpeculativeValidationContext& c) {
  const auto& algorithm = args.speculative_algorithm;
  const bool none = algorithm.empty();
  const bool eagle = algorithm == "EAGLE" || algorithm == "EAGLE3";
  const bool dspark = algorithm == "DSPARK";
  const bool dflash = algorithm == "DFLASH";
  if (c.disaggregation_decode && c.disaggregation_decode_enable_radix_cache &&
      !none && !dspark && !eagle)
    throw std::invalid_argument("--disaggregation-decode-enable-radix-cache is incompatible "
        "with speculative decoding (--speculative-algorithm " + algorithm + ")");
  if (args.speculative_use_block_verification) {
    if (!eagle && !dflash && !dspark)
      throw std::invalid_argument("--speculative-use-block-verification only supports EAGLE / EAGLE3 / "
          "NEXTN / DFLASH / DSPARK.");
    if (c.device != "cuda")
      throw std::invalid_argument("--speculative-use-block-verification only supports CUDA or ROCm.");
    if (eagle) args.speculative_use_rejection_sampling = true;
  }
  if (const auto window = args.speculative_draft_window_size) {
    if (*window <= 0)
      throw std::invalid_argument("--speculative-draft-window-size must be positive, got " +
          std::to_string(*window) + ".");
    if (!eagle && !dflash && c.warning)
      c.warning("--speculative-draft-window-size has no effect with speculative_algorithm=" +
          (none ? "None" : algorithm) + " (honored by DFLASH, EAGLE-3, and the "
          "EAGLE/MTP/NEXTN draft-decode path on the Triton/FlashInfer draft backends).");
  }
  if (const auto sink = args.speculative_draft_sink_size) {
    if (*sink < 0)
      throw std::invalid_argument("--speculative-draft-sink-size must be non-negative, got " +
          std::to_string(*sink) + ".");
    if (!args.speculative_draft_window_size)
      throw std::invalid_argument("--speculative-draft-sink-size requires --speculative-draft-window-size.");
  }
  if (c.dp_spec_prefill_coordination && ((!eagle && !dspark) || c.enable_multi_layer_eagle))
    throw std::invalid_argument("DP spec/prefill coordination requires single-layer EAGLE, EAGLE3 or DSPARK");
}
}  // namespace qvac_grid
