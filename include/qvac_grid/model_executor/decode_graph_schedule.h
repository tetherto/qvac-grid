#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace qvac_grid {

// The legacy --disable-cuda-graph disables both phases; each phase also has
// its own switch. Any argument record carrying the three raw switches
// (ServerArgs, ModelRuntimeContext, ScheduleArguments).
template <class Args>
[[nodiscard]] bool decode_cuda_graph_disabled(const Args& args) {
  return args.disable_cuda_graph || args.disable_decode_cuda_graph;
}
template <class Args>
[[nodiscard]] bool prefill_cuda_graph_disabled(const Args& args) {
  return args.disable_cuda_graph || args.disable_prefill_cuda_graph;
}

// No-padding mode captures every positive size; speculative mode otherwise
// uses denser small buckets. The result always ends at max_batch_size.
[[nodiscard]] std::vector<std::int64_t> generate_decode_cuda_graph_batch_sizes(
    std::int64_t max_batch_size, bool speculative,
    bool disable_padding = false);

// Token counts of the breakable prefill graph; empty when max_tokens is not
// positive.
[[nodiscard]] std::vector<std::int64_t> generate_prefill_cuda_graph_batch_sizes(
    std::int64_t max_tokens);

// The decode half of the CUDA graph configuration, after parsing and after the
// GPU-memory defaults fill in the graph settings.
struct DecodeCudaGraphResolution {
  std::int64_t max_bs = 0;
  std::vector<std::int64_t> bs;
};
struct DecodeCudaGraphInputs {
  std::int64_t tier_max_bs = 0;  // GPU-memory tier default
  // An explicit --max-running-requests (the GPU-memory defaults resolve before
  // the model and speculative defaults fill it in).
  std::optional<std::int64_t> max_running_requests;
  std::optional<std::int64_t> max_bs;  // --cuda-graph-max-bs-decode
  std::vector<std::int64_t> bs;        // --cuda-graph-bs-decode
  bool speculative = false;
  bool disable_padding = false;        // --disable-cuda-graph-padding
};
// The tier default is capped by an explicit running-request limit; an
// explicit list wins and sets max_bs to its maximum.
[[nodiscard]] DecodeCudaGraphResolution resolve_decode_cuda_graph_config(
    const DecodeCudaGraphInputs& inputs);

// Prefill graph limits: max_bs defaults to chunked_prefill_size (MLA
// caps it at 8192) and an explicit --max-total-tokens caps the default.
[[nodiscard]] std::vector<std::int64_t> resolve_prefill_cuda_graph_bs(
    std::optional<std::int64_t> max_bs, std::int64_t chunked_prefill_size,
    bool use_mla, std::optional<std::int64_t> max_total_tokens);

// Pads the graph's request limit to attention-TP alignment. Dummy rows reuse
// request slot zero and do not increase admission capacity.
[[nodiscard]] std::int64_t aligned_cuda_graph_request_capacity(
    std::int64_t request_pool_size, std::int64_t alignment);

// Aligns the request pool upward, filters buckets by captured token-row
// alignment, and adds the aligned pool size when the list exceeds it. Sorted
// and unique.
[[nodiscard]] std::vector<std::int64_t> get_batch_sizes_to_capture(
    const std::vector<std::int64_t>& decode_bs, std::int64_t request_pool_size,
    std::int64_t alignment = 1, std::int64_t captured_req_width = 1);

// Native CSV projection of a bucket list ("1,2,4"); empty means unset.
[[nodiscard]] std::vector<std::int64_t> parse_cuda_graph_batch_sizes(
    std::string_view csv);
[[nodiscard]] std::string format_cuda_graph_batch_sizes(
    const std::vector<std::int64_t>& sizes);

// Smallest captured bucket that can hold raw_batch. Zero when raw_batch is
// above every bucket; the caller stays eager.
[[nodiscard]] std::int64_t pad_decode_graph_batch(
    std::int64_t raw_batch, const std::vector<std::int64_t>& buckets);

}  // namespace qvac_grid
