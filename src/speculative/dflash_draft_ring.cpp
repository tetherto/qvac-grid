#include "qvac_grid/speculative/dflash_draft_ring.h"
#include "qvac_grid/speculative/dflash_utils.h"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace qvac_grid {
namespace {

std::int64_t checked_add(std::int64_t a, std::int64_t b) {
  if (a > std::numeric_limits<std::int64_t>::max() - b)
    throw std::overflow_error("DFLASH draft KV ring row count exceeds int64");
  return a + b;
}

std::int64_t checked_multiply(std::int64_t a, std::int64_t b) {
  if (a != 0 && b > std::numeric_limits<std::int64_t>::max() / a)
    throw std::overflow_error("DFLASH draft KV ring row count exceeds int64");
  return a * b;
}

std::int64_t ceil_div(std::int64_t n, std::int64_t d) {
  return n / d + (n % d != 0);
}

}  // namespace

std::optional<std::string> draft_kv_ring_unsupported_reason(
    const std::function<json::Value()>& load_draft_config,
    const std::optional<std::string>& draft_backend,
    const DFlashDraftRingContext& c) {
  if (c.disaggregation_mode != "null" && c.disaggregation_transfer_backend != "mooncake")
    return "the " + c.disaggregation_transfer_backend + " PD transfer backend does not send the ring";
  if (c.disaggregation_decode_host_receive_threshold < 1)
    return "decode host KV buffering receives only SWA state";
  if (c.enable_unified_memory)
    return "--enable-unified-memory places the draft KV in the target's pool";
  if (!draft_backend || (*draft_backend != "cutedsl_mla" && *draft_backend != "trtllm_mla"))
    return "draft backend " + dflash_config_repr(draft_backend ? json::Value(*draft_backend) : json::Value{}) +
        " has no window index path";
  const auto config = load_draft_config();
  if (!parse_dflash_draft_config(config).is_mla) return "the draft is not MLA";
  const auto types = get_dflash_layer_types(config);
  if (!types || types->empty() || std::any_of(types->begin(), types->end(), [](const auto& type) {
        return !type.is_string() || type.string() != "sliding_attention";
      }))
    return "not every draft layer is sliding_attention (" +
        dflash_config_repr(types ? json::Value(*types) : json::Value{}) + ")";
  if (c.dcp_size > 1) {
    if (!c.draft_attention_dcp_size)
      throw std::logic_error("DFLASH ring admission requires the model configuration's draft DCP policy");
    if (c.draft_attention_dcp_size(config, c.dcp_size) != c.dcp_size)
      return "the draft does not run DCP, so its rows are not DCP-collapsed";
  }
  return std::nullopt;
}

std::int64_t draft_kv_ring_rows_per_req(
    std::int64_t window_left, std::int64_t block_size, std::int64_t dcp_size) {
  if (window_left < 0 || block_size <= 0 || dcp_size <= 0)
    throw std::invalid_argument("DFLASH draft KV ring requires a non-negative "
                                "window_left and positive block_size/dcp_size");
  const auto span = checked_add(checked_add(window_left, 1), block_size);
  return checked_add(ceil_div(span, dcp_size), 1);
}

std::int64_t draft_kv_ring_pool_rows(
    std::int64_t req_to_token_rows, std::int64_t rows_per_req,
    std::int64_t page_size) {
  if (req_to_token_rows < 0 || rows_per_req <= 0 || page_size <= 0)
    throw std::invalid_argument("DFLASH draft KV ring requires non-negative "
                                "request rows and positive rows_per_req/page_size");
  const auto rows = checked_add(1, checked_multiply(req_to_token_rows, rows_per_req));
  return checked_multiply(ceil_div(rows, page_size), page_size);
}

}  // namespace qvac_grid
