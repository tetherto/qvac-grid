#include "qvac_grid/speculative/ngram_config.h"

#include "qvac_grid/entrypoints/server_args.h"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace qvac_grid {
void resolve_ngram_server_args(ServerArgs& args, std::string_view device,
                               bool enable_dp_attention) {
  if (device != "cuda" && device != "cpu" && device != "xpu")
    throw std::invalid_argument(
        "Ngram speculative decoding only supports CUDA, CPU, or XPU devices.");
  if (device == "cpu") args.disable_overlap_schedule = true;
  if (args.max_running_requests_unresolved) {
    args.max_running_requests = 48;
    args.max_running_requests_unresolved = false;
  }
  args.enable_mixed_chunk = false;
  args.speculative_eagle_topk = args.speculative_ngram_max_bfs_breadth;
  const auto unset = [&](std::string_view option, std::int64_t value) {
    return value == 0 && std::find(args.explicit_server_options.begin(),
        args.explicit_server_options.end(), option) == args.explicit_server_options.end();
  };
  if (unset("--speculative-num-draft-tokens", args.speculative_num_draft_tokens))
    args.speculative_num_draft_tokens = 12;
  if (unset("--speculative-num-steps", args.speculative_num_steps)) {
    const auto breadth = args.speculative_eagle_topk;
    if (breadth == 0)
      throw std::invalid_argument("integer division or modulo by zero");
    // Floor division: the step count rounds toward negative infinity. Invalid
    // corpus dimensions still reach the corpus's own validation.
    const auto count = args.speculative_num_draft_tokens;
    if (count == std::numeric_limits<std::int64_t>::min() && breadth == -1)
      throw std::invalid_argument("NGRAM derived step count exceeds the native int64 range");
    args.speculative_num_steps = count / breadth;
    if (count % breadth != 0 && ((count < 0) != (breadth < 0)))
      --args.speculative_num_steps;
  }
  if (args.speculative_ngram_external_corpus_path) {
    if (args.speculative_ngram_external_sam_budget <= 0)
      throw std::invalid_argument(
          "--speculative-ngram-external-sam-budget must be positive when "
          "--speculative-ngram-external-corpus-path is set.");
    if (args.speculative_ngram_external_corpus_max_tokens <= 0)
      throw std::invalid_argument(
          "--speculative-ngram-external-corpus-max-tokens must be positive when "
          "--speculative-ngram-external-corpus-path is set.");
    const auto budget_limit = static_cast<__int128>(args.speculative_num_draft_tokens) - 1;
    if (static_cast<__int128>(args.speculative_ngram_external_sam_budget) > budget_limit)
      throw std::invalid_argument(
          "speculative_ngram_external_sam_budget must be less than or equal to "
          "speculative_num_draft_tokens - 1 (" +
          (budget_limit < std::numeric_limits<std::int64_t>::min()
              ? "-" + std::to_string(
                  static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()) + 2)
              : std::to_string(static_cast<std::int64_t>(budget_limit))) + ").");
  }
  if (args.speculative_eagle_topk > 1 && args.page_size > 1 &&
      args.attention_backend != "flashinfer")
    throw std::invalid_argument(
        "speculative_eagle_topk(" + std::to_string(args.speculative_eagle_topk) +
        ") > 1 with page_size(" + std::to_string(args.page_size) +
        ") > 1 is unstable and produces incorrect results for paged attention backends. "
        "This combination is only supported for the 'flashinfer' backend.");
  if (enable_dp_attention)
    throw std::invalid_argument(
        "Currently ngram speculative decoding does not support dp attention.");
}
}  // namespace qvac_grid
