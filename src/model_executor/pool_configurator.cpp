#include "qvac_grid/model_executor/pool_configurator.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <limits>
#include <stdexcept>
#include <utility>

namespace qvac_grid {
namespace {
std::int64_t checked(__int128 value) {
  if (value < 0 || value > std::numeric_limits<std::int64_t>::max())
    throw std::overflow_error("compressed-attention pool capacity exceeds int64");
  return static_cast<std::int64_t>(value);
}
std::int64_t ceil_align(std::int64_t value, std::int64_t alignment) {
  return checked((static_cast<__int128>(value) + alignment - 1) / alignment * alignment);
}
std::int64_t floor_count(double value) {
  if (!std::isfinite(value) || value < 0 ||
      value >= static_cast<double>(std::numeric_limits<std::int64_t>::max()))
    throw std::overflow_error("compressed-attention pool capacity exceeds int64");
  return static_cast<std::int64_t>(value);
}
int ratio_index(std::int64_t ratio) {
  switch (ratio) {
    case 1: return 1;
    case 2: return 2;
    case 4: return 3;
    case 128: return 4;
    default: return 0;
  }
}
std::string gigabytes(double bytes) {
  char text[32];
  std::snprintf(text, sizeof text, "%.2f", bytes / static_cast<double>(std::int64_t{1} << 30));
  return text;
}
// utils/common.py spec_decode_alloc_len_per_request.
std::int64_t spec_decode_alloc_len_per_request(std::int64_t page_size, std::int64_t steps,
                                               std::int64_t topk, std::int64_t draft) {
  auto len_per_topk = steps ? steps : 1;
  const auto spec_topk = topk ? topk : 1;
  auto spec_tokens = draft ? draft : 1;
  if (page_size > 1 && spec_topk > 1) {
    len_per_topk = ceil_align(len_per_topk + page_size, page_size);
    spec_tokens = ceil_align(spec_tokens, page_size);
  } else if (page_size > 1) {
    len_per_topk = ceil_align(len_per_topk, page_size);
    spec_tokens = ceil_align(spec_tokens, page_size);
  }
  return std::max(checked(static_cast<__int128>(len_per_topk) * spec_topk), spec_tokens);
}
}  // namespace

std::int64_t compute_swa_request_cap(const SwaRequestCapInputs& x) {
  if (x.page_size <= 0 || x.window <= 0 || x.attn_dp_size <= 0 || x.max_running_requests <= 0 ||
      x.speculative_num_draft_tokens < 0 || x.alloc_len_per_decode < 0 ||
      x.disaggregation_decode_extra_slots < 0)
    throw std::invalid_argument("invalid SWA request cap inputs");
  const auto draft = x.speculative_num_draft_tokens ? x.speculative_num_draft_tokens : 1;
  const auto eviction = std::max<std::int64_t>(1, x.swa_eviction_interval);
  // __________[padding][eviction_interval][window]; padding page-aligns eviction.
  const __int128 trailing = static_cast<__int128>(x.window) +
      static_cast<__int128>(eviction) * draft + x.page_size;
  std::int64_t decode_alloc = x.page_size;
  if (x.speculative)
    decode_alloc = x.disable_overlap_schedule
        // spec-v1: new_tokens_required_next_decode per request.
        ? spec_decode_alloc_len_per_request(x.page_size, x.speculative_num_steps,
                                            x.speculative_eagle_topk, x.speculative_num_draft_tokens)
        // spec-v2: the overlap allocator keeps 2 * alloc_len outstanding.
        : checked(2 * static_cast<__int128>(x.alloc_len_per_decode));
  const __int128 per_request = trailing + decode_alloc;
  const auto requests = std::max<std::int64_t>(1, x.max_running_requests / x.attn_dp_size);
  if (x.disaggregation_decode)
    return checked(per_request * requests + (static_cast<__int128>(x.window) + x.page_size) *
                                                x.disaggregation_decode_extra_slots);
  const std::int64_t chunks_in_flight = x.disable_overlap_schedule ? 1 : 2;
  return checked(per_request * requests +
                 static_cast<__int128>(chunks_in_flight) * x.chunked_prefill_size.value_or(0) +
                 x.page_size);
}

std::int64_t get_compress_state_ring_size(std::int64_t ratio, std::int64_t drafts) {
  if (drafts < 0) throw std::invalid_argument("negative speculative draft-token count");
  const bool speculative = drafts > 0;
  if (ratio == 2) {
    // Two positions are one pair; a speculative ring is the power of two
    // 1 << (drafts + 1).bit_length().
    if (!speculative) return 2;
    std::int64_t bits = 0;
    for (auto value = drafts + 1; value; value >>= 1) ++bits;
    if (bits >= 62) throw std::overflow_error("pair-state ring overflow");
    return std::int64_t{1} << bits;
  }
  if (ratio == 4) return speculative ? 16 : 8;
  if (ratio == 128) return speculative ? 256 : 128;
  throw std::invalid_argument("unsupported compress state ratio " + std::to_string(ratio));
}

DSV4PoolConfigurator::DSV4PoolConfigurator(Options options)
    : options_(std::move(options)) {
  const auto start = options_.start_layer;
  const auto end = options_.end_layer.value_or(options_.compress_ratios.size());
  if (start < 0 || end <= start ||
      end > static_cast<std::int64_t>(options_.compress_ratios.size()))
    throw std::invalid_argument("invalid compressed-attention layer range");
  options_.compress_ratios = std::vector<std::int64_t>(
      options_.compress_ratios.begin() + start, options_.compress_ratios.begin() + end);
  std::vector<std::int64_t> sources;
  for (const auto id : options_.kv_source_layer_ids)
    if (id >= start && id < end) sources.push_back(id - start);
  options_.kv_source_layer_ids = std::move(sources);
  const auto& x = options_;
  if (x.compress_ratios.empty() || x.qk_nope_head_dim <= 0 || x.qk_rope_head_dim < 0 ||
      x.index_head_dim <= 0 || x.sliding_window <= 0 || x.context_length <= 0 ||
      x.page_size <= 0 || x.kv_page_alignment <= 0 || x.index_page_size <= 0 ||
      x.attn_dp_size <= 0 || (x.max_running_requests && *x.max_running_requests <= 0) ||
      x.speculative_num_draft_tokens < 0 || x.alloc_len_per_decode < 0 ||
      x.disaggregation_decode_extra_slots < 0)
    throw std::invalid_argument("invalid compressed-attention memory pool configuration");
  // The pinned calculate_pool_sizes assertion.
  if (x.page_size % 128)
    throw std::invalid_argument("page_size must be multiple of 128 for compressed attention");
  // kv_cache_hook range checks.
  if (x.swa_full_tokens_ratio &&
      !(*x.swa_full_tokens_ratio > 0 && *x.swa_full_tokens_ratio <= 1.0))
    throw std::invalid_argument("--swa-full-tokens-ratio should be in range (0, 1.0].");
  if (x.swa_prefix_tails && *x.swa_prefix_tails < 0)
    throw std::invalid_argument("--swa-prefix-tails should be a non-negative integer.");
  // collect_sources_by_ratio: every ratio-4/128 layer, kv_source layers of 1/2.
  const auto layers = static_cast<std::int64_t>(x.compress_ratios.size());
  for (auto ratio : x.compress_ratios) {
    if (ratio != 0 && !ratio_index(ratio))
      throw std::invalid_argument("Unsupported compression ratio: " + std::to_string(ratio));
    if (ratio == 4 || ratio == 128) ++owners_[ratio_index(ratio)];
  }
  for (auto id : x.kv_source_layer_ids)
    if (id >= 0 && id < layers && (x.compress_ratios[id] == 1 || x.compress_ratios[id] == 2))
      ++owners_[ratio_index(x.compress_ratios[id])];
  kv_bytes_ = x.qk_nope_head_dim + 2 * x.qk_rope_head_dim + 8;
  indexer_bytes_per_token_ = x.index_head_dim + x.index_head_dim / 128 * 4;
  low_ratio_index_bytes_ = x.fp4_index ? low_ratio_fp4_index_bytes_per_token(x.index_head_dim)
                                       : low_ratio_index_bytes_per_token(x.index_head_dim);
  if (x.speculative) {
    // _assert_ring_serves_draft_tokens: the ring bounds the draft count.
    for (std::int64_t ratio : {4, 128}) {
      if (!num_layers(ratio)) continue;
      const auto ring = ring_size(ratio);
      const auto window = ratio * (ratio == 4 ? 2 : 1);
      const auto pad = ring > window ? ring - window + 2 : 0;
      if (x.speculative_num_draft_tokens > pad)
        throw std::invalid_argument("speculative_num_draft_tokens=" +
            std::to_string(x.speculative_num_draft_tokens) + " exceeds what the c" +
            std::to_string(ratio) + " compress state ring can keep resident (ring_size=" +
            std::to_string(ring) + " serves at most " + std::to_string(pad) + " draft tokens).");
    }
  }
  if (x.swa_full_tokens_ratio) swa_ratio_ = *x.swa_full_tokens_ratio;
  if (x.max_running_requests)
    requested_per_worker_ = std::max<std::int64_t>(1, *x.max_running_requests / x.attn_dp_size);
  // _resolve_swa_prefix_tails.
  if (x.swa_prefix_tails) swa_prefix_tails_ = *x.swa_prefix_tails;
  else if (!x.disable_radix_cache && requested_per_worker_)
    swa_prefix_tails_ = checked(4 * static_cast<__int128>(*requested_per_worker_));
  // _resolve_swa_cap_tokens: cap mode unless the ratio was set, requests are
  // unbounded or an unchunked prefill can write a whole prompt.
  if (!x.swa_full_tokens_ratio && requested_per_worker_ &&
      (x.disaggregation_decode || (x.chunked_prefill_size && *x.chunked_prefill_size > 0))) {
    const auto cap = compute_swa_request_cap({
        .page_size = x.page_size, .window = x.sliding_window, .attn_dp_size = x.attn_dp_size,
        .max_running_requests = *x.max_running_requests,
        .chunked_prefill_size = x.chunked_prefill_size,
        .disable_overlap_schedule = x.disable_overlap_schedule,
        .swa_eviction_interval = x.swa_eviction_interval, .speculative = x.speculative,
        .speculative_num_steps = x.speculative_num_steps,
        .speculative_eagle_topk = x.speculative_eagle_topk,
        .speculative_num_draft_tokens = x.speculative_num_draft_tokens,
        .alloc_len_per_decode = x.alloc_len_per_decode,
        .disaggregation_decode = x.disaggregation_decode,
        .disaggregation_decode_extra_slots = x.disaggregation_decode_extra_slots});
    const auto headroom = checked(static_cast<__int128>(swa_prefix_tails_) *
                                  (x.sliding_window + x.page_size));
    swa_cap_tokens_ = ceil_align(checked(static_cast<__int128>(cap) + headroom), x.page_size);
  }
  // _get_bytes_per_swa_token: c4 compress state is priced per SWA slot.
  const auto head_dim = x.qk_nope_head_dim + x.qk_rope_head_dim;
  const double c4_state_bytes = 2 * 2 * head_dim * 4 + 2 * 2 * x.index_head_dim * 4;
  bytes_per_swa_token_ = paged_kv_bytes_per_token(0) * layers +
      static_cast<double>(num_layers(4) ? ring_size(4) : 0) / x.page_size * c4_state_bytes *
          num_layers(4);
  // _get_bytes_per_full_token: cap mode moves SWA into fixed bytes.
  double compressed = 0;
  for (std::int64_t ratio : {4, 128, 1, 2})
    compressed += compressed_bytes_per_full_token(ratio) * num_layers(ratio);
  bytes_per_full_token_ = (swa_cap_tokens_ ? 0 : swa_ratio_ * bytes_per_swa_token_) + compressed;
  if (x.speculative) {
    // Reserve the draft worker by inflating per-token bytes by (T+1)/T.
    const double inflation = static_cast<double>(layers + 1) / layers;
    bytes_per_full_token_ *= inflation;
    bytes_per_swa_token_ *= inflation;
  }
  if (!(bytes_per_full_token_ > 0))
    throw std::invalid_argument("compressed-attention pool has no compressed KV storage");
}

std::int64_t DSV4PoolConfigurator::num_layers(std::int64_t ratio) const {
  return owners_[ratio_index(ratio)] * (ratio_index(ratio) != 0);
}

std::int64_t DSV4PoolConfigurator::ring_size(std::int64_t ratio) const {
  // resolve_compress_state_ring_size under the published speculative config.
  return get_compress_state_ring_size(
      ratio, options_.speculative ? options_.speculative_num_draft_tokens : 0);
}

double DSV4PoolConfigurator::paged_kv_bytes_per_token(std::int64_t ratio) const {
  // KVLayout.V4.page_bytes(page) / page, page = page_size / ratio.
  const auto page = options_.page_size / std::max<std::int64_t>(ratio, 1);
  return static_cast<double>(ceil_align(checked(static_cast<__int128>(kv_bytes_) * page),
                                        options_.kv_page_alignment)) / page;
}

double DSV4PoolConfigurator::compressed_bytes_per_full_token(std::int64_t ratio) const {
  if (ratio == 1 || ratio == 2)
    return (paged_kv_bytes_per_token(ratio) + low_ratio_index_bytes_) / ratio;
  if (ratio == 4)
    return paged_kv_bytes_per_token(4) / 4 + static_cast<double>(indexer_bytes_per_token_) / 4;
  return paged_kv_bytes_per_token(128) / 128;
}

double DSV4PoolConfigurator::low_ratio_kv_padding_bytes(std::int64_t full_tokens) const {
  const auto& x = options_;
  double padding = 0;
  for (std::int64_t ratio : {1, 2}) {
    const auto layers = num_layers(ratio);
    if (!layers) continue;
    // Main KV reserves a logical page of compressed slots; the indexer pool
    // reserves its own page on top (_num_dsv4_physical_kv_pages).
    const double main = x.page_size * paged_kv_bytes_per_token(ratio);
    const auto index_size = checked(static_cast<__int128>(full_tokens) + x.page_size) / ratio;
    const auto index_slots = ceil_align(checked(static_cast<__int128>(index_size) +
                                                x.index_page_size), x.index_page_size);
    const double index = static_cast<double>(index_slots - full_tokens / ratio) *
                         static_cast<double>(low_ratio_index_bytes_);
    padding += (main + index) * layers;
  }
  return padding;
}

double DSV4PoolConfigurator::swa_fixed_bytes() const {
  return swa_cap_tokens_ ? static_cast<double>(*swa_cap_tokens_) * bytes_per_swa_token_ : 0.;
}

std::int64_t DSV4PoolConfigurator::resolve_max_running_requests_per_worker(
    std::int64_t available_bytes) const {
  if (requested_per_worker_) return *requested_per_worker_;
  // Approximates ModelRunner._resolve_max_num_reqs; over-estimating is safe.
  const auto full = floor_count(static_cast<double>(available_bytes) / bytes_per_full_token_);
  auto estimated = floor_count(static_cast<double>(full) / options_.context_length * 512);
  estimated = std::max<std::int64_t>(std::min<std::int64_t>(estimated, 4096), 2048);
  return std::min(estimated, full / 2);
}

std::int64_t DSV4PoolConfigurator::num_req_slots(std::int64_t requests) const {
  return checked(static_cast<__int128>(requests) + 1 +
      (options_.disaggregation_decode ? options_.disaggregation_decode_extra_slots : 0));
}

std::int64_t DSV4PoolConfigurator::c2_state_rows(std::int64_t requests) const {
  if (!num_layers(2)) return 0;
  const auto ring = ring_size(2);
  // CompressStatePool allocates size + ring + 1 rows, padded to the ratio.
  return ceil_align(checked(static_cast<__int128>(num_req_slots(requests)) * ring + ring + 1), 2);
}

std::int64_t DSV4PoolConfigurator::c2_state_fixed_bytes(std::int64_t requests) const {
  const auto head_dim = options_.qk_nope_head_dim + options_.qk_rope_head_dim;
  return checked(static_cast<__int128>(c2_state_rows(requests)) * 2 * head_dim * 4 * num_layers(2));
}

std::int64_t DSV4PoolConfigurator::c128_state_fixed_bytes(std::int64_t requests) const {
  const auto layers = num_layers(128);
  if (!layers) return 0;
  const auto ring = ring_size(128);
  const auto rows = ceil_align(checked(static_cast<__int128>(num_req_slots(requests)) * ring +
                                       ring + 1), 128);
  const auto head_dim = options_.qk_nope_head_dim + options_.qk_rope_head_dim;
  return checked(static_cast<__int128>(rows) * 2 * head_dim * 4 * layers);
}

MemoryPoolConfig DSV4PoolConfigurator::compute_sizes(std::int64_t full_tokens) const {
  const auto page = options_.page_size;
  full_tokens = full_tokens / page * page;
  std::int64_t swa = 0;
  if (swa_cap_tokens_) {
    swa = *swa_cap_tokens_;
  } else {
    swa = floor_count(static_cast<double>(full_tokens) * swa_ratio_) / page * page;
    // validate_swa_pool_size: ratio sizing can under-size a request.
    if (options_.sliding_window + page >= swa)
      throw std::invalid_argument("SWA pool (" + std::to_string(swa) +
          " tokens) cannot hold even one request: the prefill admission floor is "
          "sliding_window_size (" + std::to_string(options_.sliding_window) +
          ") + page_size (" + std::to_string(page) +
          "). Increase --swa-full-tokens-ratio or the total KV budget.");
  }
  MemoryPoolConfig config;
  config.max_total_num_tokens = full_tokens;
  config.swa_max_total_num_tokens = swa;
  config.c4_max_total_num_tokens = full_tokens / 4;
  config.c128_max_total_num_tokens = full_tokens / 128;
  // The c4 ring is addressed per SWA page (swa_loc // page_size).
  config.c4_state_pool_size = num_layers(4) ? swa / page * ring_size(4) : 0;
  return config;
}

MemoryPoolConfig DSV4PoolConfigurator::calculate_pool_sizes(std::int64_t available_bytes) const {
  if (available_bytes <= 0)
    throw std::invalid_argument("KV memory budget must be positive");
  const auto requests = resolve_max_running_requests_per_worker(available_bytes);
  const double fixed = static_cast<double>(c128_state_fixed_bytes(requests)) +
      static_cast<double>(c2_state_fixed_bytes(requests)) + swa_fixed_bytes();
  const double budget = std::max(static_cast<double>(available_bytes) - fixed, 0.);
  const auto page = options_.page_size;
  auto full = floor_count(budget / bytes_per_full_token_) / page * page;
  // The coefficient excludes reserved pages; remove the pages that cover them.
  while (full > 0 && full * bytes_per_full_token_ + low_ratio_kv_padding_bytes(full) > budget)
    full -= page;
  if (full <= 0 && swa_cap_tokens_) {
    const auto minimum = fixed + page * bytes_per_full_token_ +
                         low_ratio_kv_padding_bytes(page);
    throw std::runtime_error("The SWA pool cap (" + std::to_string(*swa_cap_tokens_) +
        " tokens, " + gigabytes(swa_fixed_bytes()) + " GB) leaves no room for the full KV "
        "pool within the available " + gigabytes(static_cast<double>(available_bytes)) +
        " GB: shortfall=" + std::to_string(checked(static_cast<__int128>(
            std::ceil(std::max(minimum - available_bytes, 0.))))) +
        " bytes for fixed pools and one full KV page. Reduce --max-running-requests "
        "or increase --mem-fraction-static.");
  }
  return compute_sizes(full);
}

MemoryPoolConfig DSV4PoolConfigurator::calculate_pool_sizes_from_max_tokens(
    std::int64_t max_total_num_tokens) const {
  if (max_total_num_tokens <= 0)
    throw std::invalid_argument("max_total_num_tokens must be positive");
  return compute_sizes(max_total_num_tokens);
}

std::int64_t DSV4PoolConfigurator::resolve_max_num_reqs(std::int64_t token_capacity) const {
  if (token_capacity <= 0) throw std::invalid_argument("token capacity must be positive");
  if (requested_per_worker_) return std::min(*requested_per_worker_, token_capacity / 2);
  auto estimated = floor_count(static_cast<double>(token_capacity) / options_.context_length * 512);
  estimated = std::max<std::int64_t>(std::min<std::int64_t>(estimated, 4096), 2048);
  return std::min(estimated, token_capacity / 2);
}

MemoryPoolConfig DSV4PoolConfigurator::finalize_with_max_running_requests(
    MemoryPoolConfig config) const {
  if (config.max_running_requests <= 0)
    throw std::invalid_argument("pool finalization requires max_running_requests");
  config.c128_state_pool_size = num_layers(128)
      ? checked(static_cast<__int128>(num_req_slots(config.max_running_requests)) * ring_size(128))
      : 0;
  return config;
}

}  // namespace qvac_grid
