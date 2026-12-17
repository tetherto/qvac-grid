#include "qvac_grid/models/glm5_next/glm5_next_forward_metadata.h"
#include "qvac_grid/utils/host_tensor.h"

#include <limits>
#include <numeric>
#include <stdexcept>

namespace qvac_grid {
Glm5NextForwardMetadata make_glm5_next_forward_metadata(const ForwardBatch& b,
    const std::vector<std::int64_t>& slots, std::int64_t capacity, std::int64_t conv,
    std::int64_t requests, bool flashinfer) {
  const auto mode = b.logical_forward_mode();
  const bool verify = is_target_verify(mode);
  if (mode != ForwardMode::EXTEND && !is_decode_or_idle(mode) && !verify)
    throw std::invalid_argument("GLM recurrent metadata requires extend/decode/idle/target verify");
  const auto n = static_cast<std::size_t>(b.batch_size);
  if (b.batch_size < 0 || (b.batch_size == 0 && !is_idle(mode)) ||
      b.req_pool_indices_cpu.size() != n || capacity <= 0 ||
      capacity > std::numeric_limits<std::int32_t>::max() || conv <= 0)
    throw std::invalid_argument("GLM recurrent metadata has invalid request/pool geometry");
  // Any uniform verify input (EAGLE's typed input, or DFLASH's block) sets the
  // width; padding rows and tree links come only from the typed EAGLE input.
  const auto* spec = verify ? dynamic_cast<const Glm5NextVerifyInput*>(b.spec_info.get()) : nullptr;
  const auto width = verify && b.spec_info ? b.spec_info->uniform_verify_tokens() : 0;
  const auto real = spec && spec->real_batch_size >= 0 ? spec->real_batch_size :
      b.original_batch_size.value_or(b.batch_size);
  if (verify && (width <= 0 || requests <= 0 ||
      requests > std::numeric_limits<std::int32_t>::max() || real < 0 || (!real && !b.original_global_num_tokens_cpu) ||
      real > b.batch_size || real > requests ||
      width > std::numeric_limits<std::int32_t>::max() / b.batch_size ||
      b.num_tokens() != b.batch_size * width))
    throw std::invalid_argument("GLM target verify requires typed draft width, request capacity and dense token rows");
  if (verify)
    for (std::int64_t i = 0; i < real; ++i)
      if (b.req_pool_indices_cpu[i] > requests)
        throw std::invalid_argument("GLM verify request exceeds request capacity");
  auto working = resolve_mamba_cache_indices(b.req_pool_indices_cpu, slots, capacity,
      real, verify ? -1 : 0);
  auto indices = host_tensor(working, at::kInt, b.device);
  Glm5NextForwardMetadata result;
  if (verify) {
    // Verify intermediate-state indices: positional rows beyond the request
    // capacity share the pool's extra discard row.
    result.linear = GatedDeltaBatch::positional_target_verify(indices, width, requests, real);
    if (!spec) return result;
    if (spec->retrieve_next_token.defined() != spec->retrieve_next_sibling.defined())
      throw std::invalid_argument("GLM verify tree requires both child and sibling links");
    if (spec->retrieve_next_token.defined()) {
      for (const auto& t : {spec->retrieve_next_token, spec->retrieve_next_sibling})
        if (t.device() != b.device || t.scalar_type() != at::kInt || !t.is_contiguous() ||
            t.sizes() != at::IntArrayRef({b.batch_size, width}))
          throw std::invalid_argument("GLM verify tree links require contiguous int32 [batch,draft width]");
      result.linear.retrieve_next_token = spec->retrieve_next_token;
      result.linear.retrieve_next_sibling = spec->retrieve_next_sibling;
      result.linear.retrieve_parent_token = at::empty_like(spec->retrieve_next_token);
    }
    // Prefix/working state is committed only after verification accepts tokens.
    return result;
  }
  if ((b.mamba_track_indices_cpu && b.mamba_track_indices_cpu->size() != n) ||
      (b.mamba_track_mask_cpu && b.mamba_track_mask_cpu->size() != n) ||
      (b.mamba_track_seqlens_cpu && b.mamba_track_seqlens_cpu->size() != n))
    throw std::invalid_argument("GLM recurrent track plan has inconsistent row counts");
  const auto track_slot = [&](std::size_t i) {
    const auto dst = b.mamba_track_indices_cpu ? (*b.mamba_track_indices_cpu)[i] : 0;
    if (dst <= 0 || dst > capacity)
      throw std::invalid_argument("GLM recurrent track destination is outside its pool");
    return dst;
  };
  if (is_decode_or_idle(mode)) {
    if (b.num_tokens() < b.batch_size ||
        (!b.original_batch_size && b.num_tokens() != b.batch_size))
      throw std::invalid_argument("GLM decode requires one logical token per request");
    result.linear = GatedDeltaBatch::decode_step(indices);
    // KDA's safe-gate recurrence consumes the per-sequence packed-token
    // indptr in decode too (one token for each active request).
    result.linear.query_start_loc = at::arange(b.batch_size + 1,
        b.input_ids.options().dtype(at::kInt));
    std::vector<std::int64_t> src, dst;
    for (std::size_t i = 0; i < n; ++i)
      if (b.mamba_track_mask_cpu && (*b.mamba_track_mask_cpu)[i]) {
        src.push_back(working[i]); dst.push_back(track_slot(i));
      }
    if (!src.empty()) {
      result.linear.track_ssm_final_src = host_tensor(src, at::kLong, b.device);
      result.linear.track_ssm_final_dst = host_tensor(dst, at::kLong, b.device);
    }
    return result;
  }
  if (!b.extend_seq_lens_cpu || !b.extend_prefix_lens_cpu ||
      b.extend_seq_lens_cpu->size() != n || b.extend_prefix_lens_cpu->size() != n)
    throw std::invalid_argument("GLM extend requires host sequence and prefix lengths");
  const std::vector<std::int64_t> lens(b.extend_seq_lens_cpu->begin(), b.extend_seq_lens_cpu->end());
  const std::vector<std::int64_t> prefix(b.extend_prefix_lens_cpu->begin(), b.extend_prefix_lens_cpu->end());
  for (std::size_t i = 0; i < n; ++i)
    if (lens[i] <= 0 || prefix[i] < 0)
      throw std::invalid_argument("GLM extend requires positive token counts and nonnegative prefixes");
  if (std::accumulate(lens.begin(), lens.end(), std::int64_t{0}) > b.num_tokens())
    throw std::invalid_argument("GLM packed extend lengths exceed its input tokens");
  result.linear = GatedDeltaBatch::extend(lens, prefix, indices);
  std::vector<std::int64_t> seq(n, -1), destinations(n, 0);
  for (std::size_t i = 0; i < n; ++i)
    if (b.mamba_track_seqlens_cpu && (*b.mamba_track_seqlens_cpu)[i] >= 0) {
      seq[i] = (*b.mamba_track_seqlens_cpu)[i];
      destinations[i] = track_slot(i);
    }
  // The KDA backend retains FP32 unaligned snapshots; shared metadata
  // supplies raw-input convolution windows and final-state copies at aligned
  // boundaries.
  result.track = make_kda_track_metadata(lens, prefix, seq, destinations, b.device, 64, flashinfer);
  result.linear.set_extend_tracking(make_gated_delta_extend_track(lens, prefix, seq,
      destinations, std::vector<std::int64_t>(working.begin(), working.end()), conv,
      64, ChunkStateLayout::TritonChunkStates, b.device));
  return result;
}
}  // namespace qvac_grid
