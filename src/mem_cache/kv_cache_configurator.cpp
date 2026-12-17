#include "qvac_grid/mem_cache/kv_cache_configurator.h"

#include <ATen/Functions.h>
#include <c10/cuda/CUDACachingAllocator.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "qvac_grid/distributed/nccl_group.h"
#include "qvac_grid/model_executor/memory_defaults.h"

namespace qvac_grid {
namespace {

constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;

std::int64_t checked_bytes(__int128 value, const char* what) {
  if (value < 0 || value > std::numeric_limits<std::int64_t>::max())
    throw std::overflow_error(std::string(what) + " exceeds int64 capacity");
  return static_cast<std::int64_t>(value);
}

std::int64_t aligned_down(std::int64_t value, std::int64_t alignment) {
  if (alignment <= 0)
    throw std::invalid_argument("KV page size must be positive");
  return value / alignment * alignment;
}

double rest_memory_gib(const KvCacheConfiguratorOptions& options,
                       const KvCacheMemoryProfile& profile) {
  return profile_available_memory_gib({
      .pre_model_load_available_bytes = profile.pre_model_load_available_bytes,
      .available_bytes = profile.available_bytes,
      .mem_fraction_static = options.mem_fraction_static,
      .multimodal = options.multimodal,
      .omitted_resident_bytes = options.omitted_resident_bytes});
}

std::int64_t auto_mamba_cache_size(double rest_gib, std::int64_t per_slot,
                                   double full_memory_ratio,
                                   std::int64_t draft_tokens,
                                   std::int64_t mamba_ratio,
                                   std::int64_t fixed_bytes = 0) {
  const double budget =
      rest_gib * full_memory_ratio / (1.0 + full_memory_ratio) * kGiB;
  const double per_req = static_cast<double>(per_slot);
  if (draft_tokens > 0) {
    const double draft = static_cast<double>(draft_tokens);
    return static_cast<std::int64_t>(std::floor(
        (budget - per_req * (1.0 + draft)) /
        (per_req * (1.0 + draft / static_cast<double>(mamba_ratio)))));
  }
  // Without draft tokens: floor((budget - fixed_bytes - per_slot) / per_slot).
  return static_cast<std::int64_t>(std::floor(
      (budget - static_cast<double>(fixed_bytes) - per_req) / per_req));
}

}  // namespace

KVCacheConfigurator::KVCacheConfigurator(KvCacheConfiguratorOptions options)
    : options_(std::move(options)) {}

MemoryPools KVCacheConfigurator::configure(const MemoryPoolBuildConfig& c) {
  if (c.max_running_requests <= 0 || c.context_length <= 0)
    throw std::invalid_argument("memory pools require positive request/context capacities");
  MemoryPools result;
  const auto& l = c.layout;
  const auto row_capacity = l.request_row_capacity.value_or(c.context_length);
  if (row_capacity < c.context_length)
    throw std::invalid_argument("request row capacity is smaller than the context length");
  result.requests = c.request_pool ? c.request_pool : std::make_shared<RequestToTokenPool>(
      c.max_running_requests, row_capacity, c.device);
  if (result.requests->size() != c.max_running_requests ||
      result.requests->max_context_length() < row_capacity ||
      result.requests->req_to_token().device() != c.device)
    throw std::invalid_argument("shared request pool does not match resolved pool configuration");
  if (l.kv_page_size > 0) {
    if (c.max_total_tokens <= 0 || l.kv_head_dim <= 0)
      throw std::invalid_argument("paged pools require positive KV geometry/capacity");
    // Attention keeps the public context; allocation
    // uses the borrowed request rows, which may carry speculative headroom.
    result.paged = std::make_shared<PagedAttentionKvPool>(
        c.max_running_requests + 1, c.context_length, l.kv_page_size,
        (c.max_total_tokens + l.kv_page_size - 1) / l.kv_page_size,
        l.kv_head_dim, c.device, l.kv_dtype, l.defer_kv_storage,
        result.requests->req_to_token());
  }
  if (l.dsa_pool) {
    auto descriptor = *l.dsa_pool;
    descriptor.size = c.max_total_tokens;
    descriptor.max_running_requests = c.max_running_requests;
    result.dsa = std::make_shared<DSATokenToKVPool>(descriptor, c.device);
  }
  if (c.recurrent_slots > 0) {
    auto pool = std::make_shared<MambaStatePool>(c.recurrent_slots, c.device);
    try {
      if (l.gated_delta_layers > 0)
        pool->reserve_gdn_layers(l.gated_delta_layers, l.gated_delta_conv_width,
            l.gated_delta_conv_length, l.gated_delta_value_heads,
            l.gated_delta_value_dim, l.gated_delta_key_dim,
            l.gated_delta_conv_dtype, l.gated_delta_state_dtype);
      if (l.extra_state_layers > 0)
        pool->reserve_ple_layers(l.extra_state_layers, l.extra_state_width, l.extra_state_length);
    } catch (const c10::OutOfMemoryError&) {
      throw std::runtime_error("not enough GPU memory for the " +
          std::to_string(c.recurrent_slots) +
          "-slot recurrent-state pool (max_mamba_cache_size); pass a smaller "
          "--max-mamba-cache-size or --max-running-requests");
    }
    if (l.gated_delta_layers > 0 && l.speculative_verify_steps > 0) {
      const auto rows = l.speculative_verify_rows > 0
          ? l.speculative_verify_rows : c.max_running_requests;
      const bool replay = l.replayssm_spec_cache_len > 0;
      // The ReplaySSM spec-verify ring or the lossless tuple verify replaces
      // the per-step SSM states; the convolution windows stay (conv rollback
      // reads them).
      pool->reserve_speculative(rows, l.speculative_verify_steps,
          l.speculative_verify_topk,
          /*intermediate_temporal=*/!replay && !l.speculative_verify_tuples);
      if (l.speculative_verify_tuples) pool->reserve_verify_tuples();
      // The ring is indexed by request row (row 0 pads), so it has one row
      // more than the requests.
      if (replay)
        pool->reserve_replayssm_spec(std::max(rows, c.max_running_requests + 1),
            l.replayssm_spec_cache_len,
            l.gated_delta_key_heads, l.speculative_verify_steps);
    } else if (l.replayssm_spec_cache_len > 0 && !c.kda_state) {
      throw std::invalid_argument("the ReplaySSM spec-verify ring requires GDN layers and "
                                  "speculative verify state");
    }
    if (c.kda_state) {
      if (c.kda_layers <= 0)
        throw std::invalid_argument("KDA pool requires positive layer count");
      pool->reserve_kda_layers(c.kda_layers, *c.kda_state);
      for (std::int64_t layer = 0; layer < c.kda_layers; ++layer)
        pool->register_kda_layer(*c.kda_state);
      if (l.replayssm_spec_cache_len > 0) {
        const auto rows = l.speculative_verify_rows > 0 ? l.speculative_verify_rows : c.max_running_requests;
        pool->reserve_speculative(rows, l.speculative_verify_steps, 1, false);
        pool->reserve_replayssm_spec(rows, l.replayssm_spec_cache_len,
            pool->packed_gdn_temporal().size(2), l.speculative_verify_steps);
      }
    }
    result.recurrent = std::move(pool);
  }
  return result;
}

std::int64_t KVCacheConfigurator::compute_cell_size(
    const ModelMemoryLayout& layout, std::int64_t eagle_draft_layers) {
  const auto price_layers = [](const auto& layers) {
    __int128 bytes = 0;
    for (const auto& layer : layers) {
      if (layer.kv_heads <= 0 || layer.key_head_dim <= 0 ||
          layer.value_head_dim <= 0)
        throw std::invalid_argument(
            "attention KV layer descriptor is incomplete");
      const auto element =
          static_cast<std::int64_t>(c10::elementSize(layer.dtype));
      bytes += static_cast<__int128>(layer.kv_heads) *
               (layer.key_head_dim + layer.value_head_dim) * element;
      const bool has_qsa = layer.qsa_index_heads != 0 ||
                           layer.qsa_index_head_dim != 0 ||
                           layer.qsa_compress_ratio != 0;
      if (has_qsa) {
        if (layer.qsa_index_heads <= 0 || layer.qsa_index_head_dim <= 0 ||
            layer.qsa_compress_ratio <= 0)
          throw std::invalid_argument("QSA KV layer descriptor is incomplete");
        // The QSA index state dtype is BF16.  Each layer's compressed key row
        // is floored before summing layers.
        bytes += static_cast<__int128>(layer.qsa_index_heads) *
                 layer.qsa_index_head_dim * 2 / layer.qsa_compress_ratio;
      }
    }
    return bytes;
  };
  __int128 target = price_layers(layout.attention_layers);
  const auto price_dsa = [](DsaKvPoolDescriptor d) {
    __int128 bytes = 0;
    // Validate geometry without borrowing a previously measured capacity.
    d.size = d.page_size;
    d.max_running_requests = 1;
    d.validate();
    bytes += static_cast<__int128>(d.kv_cache_dim()) *
              c10::elementSize(d.dtype) * d.layer_ids.size();
    // Round each FP8-key + FP32-scale row before multiplying by active index
    // layers.
    const auto active = d.skip_topk_layers.empty() ? d.layer_ids.size() :
        static_cast<std::size_t>(std::count(d.skip_topk_layers.begin(),
                                          d.skip_topk_layers.end(), false));
    const auto row = d.index_head_dim + d.index_head_dim / 128 * 4;
    bytes += static_cast<__int128>((row + d.index_kpool - 1) / d.index_kpool) * active;
    return bytes;
  };
  if (layout.dsa_pool) target += price_dsa(*layout.dsa_pool);
  if (layout.draft_dsa_pool) {
    if (eagle_draft_layers > 0 && static_cast<std::size_t>(eagle_draft_layers) !=
        layout.draft_dsa_pool->layer_ids.size())
      throw std::invalid_argument("EAGLE draft layer count disagrees with draft DSA descriptors");
    target += price_dsa(*layout.draft_dsa_pool);
  }
  if (!layout.draft_attention_layers.empty()) {
    if (eagle_draft_layers > 0 &&
        static_cast<std::size_t>(eagle_draft_layers) !=
            layout.draft_attention_layers.size())
      throw std::invalid_argument(
          "EAGLE draft layer count disagrees with draft KV descriptors");
    target += price_layers(layout.draft_attention_layers);
  }
  if (target <= 0)
    throw std::invalid_argument("KV cache has no attention-layer descriptors");
  if (eagle_draft_layers < 0)
    throw std::invalid_argument("EAGLE draft layer count cannot be negative");
  if (eagle_draft_layers > 0 && layout.draft_attention_layers.empty() && !layout.draft_dsa_pool) {
    if (layout.dsa_pool)
      throw std::invalid_argument(
          "DSA draft KV requires explicit draft storage descriptors; index-share layers cannot use the target layer-ratio estimate");
    // The target layer-ratio estimate: int(cell * (1 + draft_layers / layers)).
    target = target *
             (static_cast<__int128>(layout.attention_layers.size()) +
              eagle_draft_layers) /
             static_cast<std::int64_t>(layout.attention_layers.size());
  }
  return checked_bytes(target, "KV cell size");
}

std::int64_t KVCacheConfigurator::compute_recurrent_slot_size(
    const ModelMemoryLayout& layout) {
  __int128 bytes = 0;
  for (const auto& layer : layout.recurrent_layers) {
    if (layer.convolution_width < 0 || layer.convolution_length < 0 ||
        layer.state_heads < 0 || layer.state_value_dim < 0 ||
        layer.state_key_dim < 0)
      throw std::invalid_argument(
          "recurrent-state layer descriptor is negative");
    bytes += static_cast<__int128>(layer.convolution_width) *
             layer.convolution_length *
             c10::elementSize(layer.convolution_dtype);
    bytes += static_cast<__int128>(layer.state_heads) * layer.state_value_dim *
             layer.state_key_dim * c10::elementSize(layer.state_dtype);
  }
  return checked_bytes(bytes, "recurrent slot size");
}

std::int64_t KVCacheConfigurator::compute_replayssm_ring_bytes_per_request(
    const ModelMemoryLayout& layout) {
  if (layout.replayssm_spec_cache_len <= 0) return 0;
  if (!layout.recurrent_layers.empty() && layout.gated_delta_layers == 0) {
    __int128 bytes = 0;
    for (const auto& layer : layout.recurrent_layers) {
      const auto dtype_bytes = c10::elementSize(layer.convolution_dtype);
      const __int128 k = layer.state_key_dim, v = layer.state_value_dim;
      bytes += static_cast<__int128>(layer.state_heads) * layout.replayssm_spec_cache_len *
          ((k + v) * dtype_bytes + (k + 1) * sizeof(float));
    }
    return checked_bytes(bytes, "KDA speculative ring");
  }
  if (layout.gated_delta_layers <= 0) return 0;
  if (layout.gated_delta_key_heads <= 0)
    throw std::invalid_argument("ReplaySSM ring sizing needs the GDN key heads");
  const auto len = layout.replayssm_spec_cache_len;
  const auto hv = layout.gated_delta_value_heads, hk = layout.gated_delta_key_heads;
  const auto conv = static_cast<std::int64_t>(c10::elementSize(layout.gated_delta_conv_dtype));
  __int128 per_layer = static_cast<__int128>(hv) * len * layout.gated_delta_value_dim * conv  // d
      + static_cast<__int128>(hk) * len * layout.gated_delta_key_dim * conv                    // k
      + static_cast<__int128>(hv) * len * 4;                                                   // g
  if (layout.gated_delta_conv_dtype != at::kFloat)  // d and normalized-k low parts
    per_layer += static_cast<__int128>(hv) * len * layout.gated_delta_value_dim * conv +
                 static_cast<__int128>(hk) * len * layout.gated_delta_key_dim * conv;
  return checked_bytes(per_layer * layout.gated_delta_layers, "ReplaySSM ring");
}

std::int64_t KVCacheConfigurator::compute_verify_tuple_bytes_per_request(
    const ModelMemoryLayout& layout, std::int64_t draft_tokens) {
  if (draft_tokens <= 0)
    throw std::invalid_argument("verify tuple sizing needs the draft tokens");
  __int128 bytes = 0;
  for (const auto& layer : layout.recurrent_layers) {
    // One shared [width, draft_tokens + length - 1] window buffer per row.
    if (layer.convolution_width > 0 && layer.convolution_length > 0)
      bytes += static_cast<__int128>(layer.convolution_width) *
               (draft_tokens + layer.convolution_length - 1) *
               c10::elementSize(layer.convolution_dtype);
    // FP32 (u, k, g) per step whatever the state dtype.
    bytes += static_cast<__int128>(layer.state_heads) *
             (layer.state_value_dim + layer.state_key_dim + 1) * draft_tokens * sizeof(float);
  }
  return checked_bytes(bytes, "GDN verify tuples");
}

std::int64_t KVCacheConfigurator::calculate_mamba_ratio(
    bool radix_cache, bool overlap_schedule, MambaCacheStrategy strategy) {
  if (!radix_cache) return 1;
  constexpr std::int64_t kBase = 3;
  switch (strategy) {
    case MambaCacheStrategy::NoBuffer:
      return kBase;
    case MambaCacheStrategy::ExtraBuffer:
      return kBase + (overlap_schedule ? 2 : 1);
    case MambaCacheStrategy::ExtraBufferLazy:
      if (!overlap_schedule)
        throw std::invalid_argument(
            "lazy mamba extra-buffer strategy requires overlap scheduling");
      return kBase + 1;
  }
  throw std::invalid_argument("unknown mamba cache strategy");
}

KvCacheConfiguration KVCacheConfigurator::configure(
    const KvCacheMemoryProfile& profile) const {
  if (profile.pre_model_load_available_bytes <= 0 ||
      profile.available_bytes <= 0)
    throw std::invalid_argument(
        "KV memory profile must contain positive byte counts");
  if (!(options_.mem_fraction_static > 0.0 &&
        options_.mem_fraction_static <= 1.0))
    throw std::invalid_argument("mem_fraction_static must be in (0, 1]");
  if (options_.context_length <= 0 || options_.page_size <= 0)
    throw std::invalid_argument(
        "KV context length and page size must be positive");
  if (options_.omitted_resident_bytes < 0 || options_.max_total_tokens < 0 ||
      options_.max_mamba_cache_size < 0 ||
      options_.speculative_num_draft_tokens < 0)
    throw std::invalid_argument("KV cache sizing inputs cannot be negative");
  if (!(options_.mamba_full_memory_ratio > 0.0))
    throw std::invalid_argument("mamba_full_memory_ratio must be positive");
  if (options_.attn_dp_size <= 0)
    throw std::invalid_argument("attention DP size must be positive");
  if (options_.speculative_verify_row_alignment <= 0)
    throw std::invalid_argument("speculative verify row alignment must be positive");
  // An explicit request limit becomes max(1, limit // attn_dp_size) per DP
  // worker.
  const auto dp = static_cast<std::size_t>(options_.attn_dp_size);
  const std::size_t requested_per_worker = options_.max_running_requests > 0
      ? std::max<std::size_t>(1, options_.max_running_requests / dp) : 0;

  KvCacheConfiguration result;
  result.kv_cell_bytes =
      compute_cell_size(options_.layout, options_.eagle_draft_layers);
  result.recurrent_slot_bytes = compute_recurrent_slot_size(options_.layout);
  result.mamba_ratio = calculate_mamba_ratio(
      options_.radix_cache, options_.overlap_schedule, options_.mamba_strategy);

  double rest_gib = rest_memory_gib(options_, profile);
  // ReplaySSM drops the per-step intermediate_ssm scratch (the joint solve
  // sizes persistent slots like non-speculative serving); GDN's request-scoped
  // ring is fixed bytes.
  const std::int64_t ring_per_request =
      compute_replayssm_ring_bytes_per_request(options_.layout);
  const bool replayssm = ring_per_request > 0;
  const bool kda_replay = replayssm && options_.layout.gated_delta_layers == 0;
  if (replayssm && requested_per_worker == 0)
    throw std::invalid_argument("ReplaySSM ring sizing requires max_running_requests");
  __int128 convolution_per_request = 0;
  if (kda_replay) {
    for (const auto& layer : options_.layout.recurrent_layers)
      convolution_per_request += static_cast<__int128>(layer.convolution_width) *
          layer.convolution_length * c10::elementSize(layer.convolution_dtype) *
          options_.speculative_num_draft_tokens;
  }
  const std::int64_t spec_draft_tokens =
      replayssm ? 0 : options_.speculative_num_draft_tokens;
  // The lossless tuple verify's real scratch per verify row (0 when off).
  const bool verify_tuples = options_.layout.speculative_verify_tuples && spec_draft_tokens > 0;
  if (options_.layout.speculative_verify_tuples && replayssm)
    throw std::invalid_argument("the GDN tuple verify and --enable-linear-replayssm-spec "
                                "are mutually exclusive");
  const std::int64_t tuple_row_bytes = verify_tuples
      ? compute_verify_tuple_bytes_per_request(options_.layout, spec_draft_tokens) : 0;
  if (result.recurrent_slot_bytes > 0) {
    if (options_.max_mamba_cache_size > 0) {
      // Per DP shard: a value below attn_dp_size leaves no slot and is
      // rejected below.
      result.max_mamba_cache_size = options_.max_mamba_cache_size / options_.attn_dp_size;
    } else {
      if (!options_.radix_cache && requested_per_worker > 0) {
        // Without the radix cache, no extra state slots are retained, so an
        // explicit request limit is the pool size.
        result.max_mamba_cache_size =
            static_cast<std::int64_t>(std::min<std::size_t>(
                requested_per_worker,
                static_cast<std::size_t>(
                    std::numeric_limits<std::int64_t>::max())));
      } else {
        const __int128 rows = static_cast<__int128>(requested_per_worker) + 1;
        const auto convolution = checked_bytes(convolution_per_request * rows,
                                              "speculative convolution windows");
        const auto ring = checked_bytes(ring_per_request * rows, "ReplaySSM ring");
        result.max_mamba_cache_size = auto_mamba_cache_size(
            rest_gib - static_cast<double>(convolution) / kGiB,
            result.recurrent_slot_bytes, options_.mamba_full_memory_ratio,
            spec_draft_tokens, result.mamba_ratio, ring);
        if (verify_tuples && requested_per_worker > 0 && result.max_mamba_cache_size >= 0) {
          // The solve prices each running request's verify scratch as
          // draft_tokens full states; the tuple verify needs far less. Spend
          // the difference on slots while they still cap the running
          // requests (mamba_ratio slots each, up to the request limit) and
          // leave the rest to the KV cache, so neither shrinks.
          const __int128 ratio = result.mamba_ratio;
          const __int128 per_req = result.recurrent_slot_bytes;
          const __int128 max_reqs = static_cast<__int128>(requested_per_worker);
          const __int128 capped = std::min<__int128>(max_reqs, result.max_mamba_cache_size / ratio);
          const __int128 freed = (capped + 1) * (per_req * spec_draft_tokens - tuple_row_bytes);
          const __int128 extra = std::min<__int128>(max_reqs - capped,
              freed / (ratio * per_req + tuple_row_bytes));
          const __int128 slots = ratio * (capped + extra);
          if (slots > result.max_mamba_cache_size)
            result.max_mamba_cache_size = checked_bytes(slots, "max_mamba_cache_size");
        }
      }
    }
    if (result.max_mamba_cache_size <= 0)
      throw std::runtime_error(
          "not enough GPU memory for the recurrent (linear-attention) state "
          "cache: computed max_mamba_cache_size=" +
          std::to_string(result.max_mamba_cache_size) +
          "; increase --mem-fraction-static or reduce "
          "--speculative-num-draft-tokens");

    const std::int64_t mamba_request_cap =
        result.max_mamba_cache_size / result.mamba_ratio;
    if (mamba_request_cap <= 0)
      throw std::runtime_error("max_mamba_cache_size=" +
                               std::to_string(result.max_mamba_cache_size) +
                               " is too small to serve any request (" +
                               std::to_string(result.mamba_ratio) +
                               " state slots per request)");
    if (replayssm) {
      // KDA verify uses positional scratch for the live batch and one discard
      // row. GDN cursors use the request pool's configured row range.
      const auto live = kda_replay
          ? std::min(requested_per_worker, static_cast<std::size_t>(mamba_request_cap))
          : requested_per_worker;
      const __int128 rows = static_cast<__int128>(live) + 1;
      result.replayssm_ring_bytes = checked_bytes(ring_per_request * rows, "ReplaySSM ring");
      result.speculative_scratch_bytes = checked_bytes(convolution_per_request * rows,
                                                       "speculative convolution windows");
      rest_gib -= static_cast<double>(result.speculative_scratch_bytes) / kGiB;
    }
    if (spec_draft_tokens > 0) {
      if (options_.max_running_requests == 0)
        throw std::invalid_argument(
            "speculative recurrent sizing requires max_running_requests");
      const auto requested = static_cast<std::int64_t>(std::min<std::size_t>(
          requested_per_worker,
          static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max())));
      const std::int64_t capped = std::min(requested, mamba_request_cap);
      const __int128 alignment = options_.speculative_verify_row_alignment;
      const auto aligned_rows = (capped + alignment - 1) / alignment * alignment;
      const auto verify_rows = aligned_rows + options_.speculative_verify_discard_row;
      if (verify_tuples) {
        // The rows' real scratch, not a full state per draft token.
        result.speculative_scratch_bytes = checked_bytes(
            verify_rows * tuple_row_bytes, "speculative verify tuples");
      } else {
        const auto bytes_per_step = checked_bytes(
            verify_rows * result.recurrent_slot_bytes,
            "speculative recurrent scratch per step");
        result.speculative_scratch_bytes = checked_bytes(
            static_cast<__int128>(bytes_per_step) *
                options_.speculative_num_draft_tokens,
            "speculative recurrent scratch");
      }
      rest_gib -= static_cast<double>(result.speculative_scratch_bytes) / kGiB;
    }
    const std::int64_t state_bytes =
        checked_bytes(static_cast<__int128>(result.max_mamba_cache_size + 1) *
                          result.recurrent_slot_bytes + result.replayssm_ring_bytes,
                      "recurrent state pool");
    rest_gib -= static_cast<double>(state_bytes) / kGiB;
  } else if (options_.max_mamba_cache_size > 0) {
    throw std::invalid_argument(
        "max_mamba_cache_size was set for a model with no recurrent layers");
  }

  result.available_pool_bytes = static_cast<std::int64_t>(rest_gib * kGiB);
  if (result.available_pool_bytes <= 0)
    throw std::runtime_error(
        "not enough GPU memory for the KV cache after recurrent-state and "
        "speculative allocations");
  result.profiled_token_capacity = aligned_down(
      result.available_pool_bytes / result.kv_cell_bytes, options_.page_size);
  if (result.profiled_token_capacity <= 0)
    throw std::runtime_error(
        "not enough GPU memory for one page of the KV cache");

  result.max_total_tokens = result.profiled_token_capacity;
  if (options_.max_total_tokens > 0) {
    if (options_.max_total_tokens > result.profiled_token_capacity)
      std::cerr << "max_total_tokens=" << options_.max_total_tokens
                << " is larger than the profiled value "
                << result.profiled_token_capacity
                << "; using the profiled value\n";
    result.max_total_tokens =
        std::min(options_.max_total_tokens, result.profiled_token_capacity);
    result.max_total_tokens =
        aligned_down(result.max_total_tokens, options_.page_size);
  }
  if (result.max_total_tokens <= 0)
    throw std::runtime_error("the constrained KV cache holds no token pages");

  const auto estimated = static_cast<std::size_t>(std::clamp<std::int64_t>(
      static_cast<std::int64_t>(static_cast<double>(result.max_total_tokens) /
                                static_cast<double>(options_.context_length) *
                                512.0),
      2048, 4096));
  const std::size_t token_cap =
      static_cast<std::size_t>(result.max_total_tokens / 2);
  result.max_running_requests =
      std::min(requested_per_worker > 0 ? requested_per_worker : estimated,
               token_cap);
  if (result.recurrent_slot_bytes > 0) {
    const std::size_t mamba_cap = static_cast<std::size_t>(
        result.max_mamba_cache_size / result.mamba_ratio);
    if (mamba_cap < result.max_running_requests)
      std::cerr << "max_running_requests is capped to " << mamba_cap
                << " by the mamba state cache (max_mamba_cache_size="
                << result.max_mamba_cache_size << ", " << result.mamba_ratio
                << " state slots per request)\n";
    result.max_running_requests =
        std::min(result.max_running_requests, mamba_cap);
  }
  if (result.max_running_requests == 0)
    throw std::runtime_error("resolved max_running_requests is zero");
  return result;
}

std::int64_t KVCacheConfigurator::minimum_available_bytes(
    std::span<const int> devices, const std::shared_ptr<NcclGroup>& group) {
  if (devices.empty())
    throw std::invalid_argument(
        "memory profiling requires at least one CUDA device");
  c10::cuda::CUDACachingAllocator::emptyCache();
  std::int64_t minimum = std::numeric_limits<std::int64_t>::max();
  for (const int device : devices) {
    const auto available = available_device_memory_bytes(device);
    minimum = std::min(minimum, available);
    if (std::getenv("QVAC_GRID_MEMORY_PROFILE_TRACE")) {
      // The pre-load probe can precede the first ATen CUDA allocation.
      // Reading diagnostics must not initialize or query an absent allocator.
      const auto stats = c10::cuda::CUDACachingAllocator::get()->initialized()
          ? c10::cuda::CUDACachingAllocator::getDeviceStats(device)
          : c10::CachingDeviceAllocator::DeviceStats{};
      const auto all = static_cast<std::size_t>(c10::CachingAllocator::StatType::AGGREGATE);
      std::fprintf(stderr, "KV memory input: device=%d available=%lld allocated=%lld reserved=%lld\n",
          device, static_cast<long long>(available),
          static_cast<long long>(stats.allocated_bytes[all].current),
          static_cast<long long>(stats.reserved_bytes[all].current));
      if (c10::cuda::CUDACachingAllocator::get()->initialized()) {
        std::map<std::pair<std::size_t, std::size_t>, std::size_t> blocks;
        for (const auto& segment : c10::cuda::CUDACachingAllocator::snapshot().segments) {
          if (segment.device != device) continue;
          std::fprintf(stderr, "KV allocator segment: device=%d size=%zu allocated=%zu\n",
              device, segment.total_size, segment.allocated_size);
          for (const auto& block : segment.blocks) {
            std::fprintf(stderr, "KV allocator block: device=%d requested=%zu size=%zu allocated=%d\n",
                device, block.requested_size, block.size, block.allocated);
            if (block.allocated) ++blocks[{block.requested_size, block.size}];
          }
        }
        for (const auto& [sizes, count] : blocks)
          std::fprintf(stderr, "KV allocator blocks: device=%d requested=%zu size=%zu count=%zu\n",
              device, sizes.first, sizes.second, count);
      }
    }
  }
  if (!group || group->world_size() <= 1) return minimum;
  if (group->devices().size() != devices.size())
    throw std::invalid_argument(
        "memory profile devices do not match the collective group");
  std::vector<at::Tensor> values;
  values.reserve(devices.size());
  for (const int device : devices)
    values.push_back(at::full(
        {1}, minimum,
        at::TensorOptions().device(at::kCUDA, device).dtype(at::kLong)));
  group->all_reduce_min(values);
  return values.front().item<std::int64_t>();
}

}  // namespace qvac_grid
