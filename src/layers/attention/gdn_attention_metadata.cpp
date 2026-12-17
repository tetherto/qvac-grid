#include "qvac_grid/layers/attention/gdn_attention_metadata.h"
#include "qvac_grid/layers/attention/gdn_verify_tuples.h"
#include "qvac_grid/speculative/spec_input.h"
#include "qvac_grid/utils/host_tensor.h"
#include "qvac_grid/mem_cache/mamba_state_pool.h"
#include "qvac_grid/kernels/package_kernels.h"
#include <c10/cuda/CUDAException.h>

#include <algorithm>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>

namespace qvac_grid {
namespace {

CUstream current_stream(const at::Device& device) {
  return reinterpret_cast<CUstream>(
      c10::cuda::getCurrentCUDAStream(device.index()).stream());
}

std::int64_t cdiv(std::int64_t a, std::int64_t b) { return (a + b - 1) / b; }

std::int64_t next_power_of_2(std::int64_t x) {
  std::int64_t n = 1;
  while (n < x) n <<= 1;
  return n;
}

std::uint32_t u32(std::int64_t value) { return static_cast<std::uint32_t>(value); }

std::string options(std::string_view prefix) {
  return "{" + std::string(prefix) + "'debug': False, 'instrumentation_mode': ''}";
}

// Chunk indices: (sequence, chunk) pairs, int32.
at::Tensor chunk_indices(const std::vector<std::int64_t>& lens, std::int64_t chunk,
                         const at::Device& device, std::int64_t& count) {
  std::vector<std::int32_t> flat;
  for (std::size_t sequence = 0; sequence < lens.size(); ++sequence)
    for (std::int64_t index = 0; index < cdiv(lens[sequence], chunk); ++index) {
      flat.push_back(static_cast<std::int32_t>(sequence));
      flat.push_back(static_cast<std::int32_t>(index));
    }
  count = static_cast<std::int64_t>(flat.size() / 2);
  return host_tensor(flat, at::kInt, device).view({count, 2});
}

}  // namespace

std::vector<std::int32_t> resolve_mamba_cache_indices(
    const std::vector<std::int64_t>& request_rows,
    const std::vector<std::int64_t>& request_to_state,
    std::int64_t capacity, std::int64_t real_requests, std::int32_t padding_index) {
  if (capacity <= 0 || capacity > std::numeric_limits<std::int32_t>::max() ||
      real_requests < 0 || real_requests > static_cast<std::int64_t>(request_rows.size()) ||
      (padding_index != 0 && padding_index != -1))
    throw std::invalid_argument("Mamba request mapping has invalid pool or padding geometry");
  std::vector<std::int32_t> result;
  result.reserve(request_rows.size());
  for (std::size_t i = 0; i < request_rows.size(); ++i) {
    const auto row = request_rows[i];
    if (i >= static_cast<std::size_t>(real_requests)) {
      if (row != 0)
        throw std::invalid_argument("Mamba padded request must use reserved request row zero");
      result.push_back(padding_index);
      continue;
    }
    if (row <= 0 || static_cast<std::size_t>(row) >= request_to_state.size() ||
        request_to_state[row] <= 0 || request_to_state[row] > capacity)
      throw std::invalid_argument("Mamba active request has no valid recurrent slot");
    result.push_back(static_cast<std::int32_t>(request_to_state[row]));
  }
  return result;
}

void track_mamba_states_all_layers(
    const PackageKernels& kernels, MambaStatePool& pool,
    const at::Tensor& cache_indices, const at::Tensor& track_mask,
    const at::Tensor& track_indices, std::int64_t batch_size,
    bool check_freed_slots) {
  if (batch_size == 0) return;
  const auto& conv = pool.packed_gdn_convolution();
  const auto& ssm = pool.packed_gdn_temporal();
  if (batch_size < 0 || !conv.defined() || !ssm.defined() ||
      !conv.is_cuda() || !conv.is_contiguous() || !ssm.is_contiguous() ||
      conv.size(0) != ssm.size(0) || conv.size(1) != ssm.size(1) ||
      !cache_indices.defined() || !track_mask.defined() || !track_indices.defined() ||
      cache_indices.dim() != 1 || cache_indices.size(0) < batch_size ||
      track_mask.dim() != 1 || track_mask.size(0) < batch_size ||
      track_mask.scalar_type() != at::kBool ||
      track_indices.dim() != 1 || track_indices.size(0) < batch_size ||
      track_indices.scalar_type() != at::kLong ||
      (cache_indices.scalar_type() != at::kInt && cache_indices.scalar_type() != at::kLong) ||
      !cache_indices.is_contiguous() || !track_mask.is_contiguous() ||
      !track_indices.is_contiguous() || ssm.device() != conv.device() ||
      cache_indices.device() != conv.device() || track_mask.device() != conv.device() ||
      track_indices.device() != conv.device())
    throw std::invalid_argument("Mamba tracking requires packed pools and matching device row metadata");
  // Launch geometry of track_mamba_state_if_needed_kernel.
  constexpr std::int64_t block = 8192, chunk_bytes = 32768, programs_per_sm = 4;
  const auto conv_elements = conv.numel() / (conv.size(0) * conv.size(1));
  const auto ssm_elements = ssm.numel() / (ssm.size(0) * ssm.size(1));
  const auto conv_chunk = std::max<std::int64_t>(block, chunk_bytes / conv.element_size());
  const auto ssm_chunk = std::max<std::int64_t>(block, chunk_bytes / ssm.element_size());
  const auto conv_chunks = cdiv(conv_elements, conv_chunk);
  const auto ssm_chunks = cdiv(ssm_elements, ssm_chunk);
  int sms = 0;
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, conv.device().index()));
  const auto programs = std::min(batch_size * conv.size(0) * (conv_chunks + ssm_chunks),
      programs_per_sm * sms);
  TritonLaunchArgs args;
  args.pointer(conv).pointer(ssm).pointer(cache_indices).pointer(track_mask).pointer(track_indices)
      .integer(conv.stride(0)).integer(conv.stride(1))
      .integer(ssm.stride(0)).integer(ssm.stride(1)).integer(batch_size).integer(conv.size(0))
      .constexpr_int(conv_elements).constexpr_int(ssm_elements)
      .constexpr_int(conv_chunk).constexpr_int(ssm_chunk)
      .constexpr_int(conv_chunks).constexpr_int(ssm_chunks)
      .constexpr_int(std::max<std::int64_t>(16, next_power_of_2(batch_size)))
      .constexpr_int(block).constexpr_bool(check_freed_slots);
  kernels.launch_triton("track_mamba_state_if_needed_kernel", args,
      options("'num_warps': 8, "), {u32(programs), 1, 1}, current_stream(conv.device()));
}

GatedDeltaBatch GatedDeltaBatch::extend(const std::vector<std::int64_t>& extend_lens,
                                        const std::vector<std::int64_t>& prefix_lens,
                                        const at::Tensor& cache_indices,
                                        bool needs_chunk_metadata) {
  const auto device = cache_indices.device();
  GatedDeltaBatch batch;
  batch.num_sequences = static_cast<std::int64_t>(extend_lens.size());
  batch.cache_indices = cache_indices;
  batch.extend_lens_cpu.assign(extend_lens.begin(), extend_lens.end());
  std::vector<std::int32_t> starts{0};
  std::vector<bool> initial;
  for (std::size_t i = 0; i < extend_lens.size(); ++i) {
    starts.push_back(starts.back() + static_cast<std::int32_t>(extend_lens[i]));
    initial.push_back(prefix_lens[i] > 0);
    batch.max_extend_len = std::max(batch.max_extend_len, extend_lens[i]);
  }
  batch.num_tokens = starts.back();
  batch.query_start_loc = host_tensor(starts, at::kInt, device);
  batch.has_initial_state = host_tensor(initial, at::kBool, device);
  if (!needs_chunk_metadata) return batch;
  batch.chunk_indices_64 = chunk_indices(extend_lens, 64, device, batch.num_chunks_64);
  // prepare_chunk_offsets: cat([0], cdiv(lens, 64)).cumsum(-1), int32 -> int64.
  std::vector<std::int32_t> per_sequence{0};
  for (auto len : extend_lens) per_sequence.push_back(static_cast<std::int32_t>(cdiv(len, 64)));
  batch.chunk_offsets_64 = host_tensor(per_sequence, at::kInt, device).cumsum(-1);
  // Output chunks: BT = min(64, max(16, next_power_of_2(tokens))).
  batch.chunk_o_bt = std::min<std::int64_t>(64, std::max<std::int64_t>(16, next_power_of_2(batch.num_tokens)));
  batch.chunk_indices_o = batch.chunk_o_bt == 64
                              ? batch.chunk_indices_64
                              : chunk_indices(extend_lens, batch.chunk_o_bt, device, batch.num_chunks_o);
  if (batch.chunk_o_bt == 64) batch.num_chunks_o = batch.num_chunks_64;
  return batch;
}

const GatedDeltaBatch& GatedDeltaExtendPlan::prepare(
    const std::vector<std::int64_t>& extend_lens,
    const std::vector<std::int64_t>& prefix_lens,
    const at::Tensor& cache_indices, bool needs_chunk_metadata) {
  if (extend_lens.empty() || extend_lens.size() != prefix_lens.size() ||
      !cache_indices.defined() || cache_indices.dim() != 1 ||
      cache_indices.numel() != static_cast<std::int64_t>(extend_lens.size()))
    throw std::invalid_argument("GDN extend plan requires matching sequence metadata");
  std::vector<bool> initial;
  initial.reserve(prefix_lens.size());
  std::int64_t tokens = 0;
  for (std::size_t i = 0; i < extend_lens.size(); ++i) {
    if (extend_lens[i] <= 0 || prefix_lens[i] < 0 ||
        extend_lens[i] > std::numeric_limits<std::int32_t>::max() - tokens)
      throw std::invalid_argument("GDN extend plan requires positive lengths and nonnegative prefixes");
    tokens += extend_lens[i];
    initial.push_back(prefix_lens[i] > 0);
  }
  if (batch_) {
    if (lengths_ != extend_lens || initial_ != initial ||
        needs_chunk_metadata_ != needs_chunk_metadata ||
        !batch_->cache_indices.is_same(cache_indices))
      throw std::logic_error("GDN extend plan reused for a different forward");
    return *batch_;
  }
  batch_ = GatedDeltaBatch::extend(extend_lens, prefix_lens, cache_indices,
                                  needs_chunk_metadata);
  lengths_ = extend_lens;
  initial_ = std::move(initial);
  needs_chunk_metadata_ = needs_chunk_metadata;
  return *batch_;
}

GatedDeltaExtendTrack make_gated_delta_extend_track(
    const std::vector<std::int64_t>& extend_lens, const std::vector<std::int64_t>& prefix_lens,
    const std::vector<std::int64_t>& track_seqlens, const std::vector<std::int64_t>& track_slots,
    const std::vector<std::int64_t>& working_slots, std::int64_t conv_state_len,
    std::int64_t chunk, ChunkStateLayout layout, const at::Device& device) {
  std::int64_t num_tokens = 0;
  for (const std::int64_t len : extend_lens) num_tokens += len;
  std::vector<std::int64_t> conv_rows, conv_dst, h_src, h_dst, final_src, final_dst;
  std::vector<std::int64_t> checkpoint_cu{0};
  std::int64_t query_start = 0;
  std::int64_t h_offset = 0;  // chunk states before sequence i
  for (std::size_t i = 0; i < extend_lens.size(); ++i) {
    if (track_seqlens[i] >= 0) {
      const std::int64_t lens = track_seqlens[i] - prefix_lens[i];
      const std::int64_t aligned = lens / chunk * chunk;
      for (std::int64_t j = 0; j < conv_state_len; ++j)
        conv_rows.push_back(std::clamp<std::int64_t>(query_start + aligned - conv_state_len + j, 0,
                                                     num_tokens - 1));
      conv_dst.push_back(track_slots[i]);
      if (lens % chunk == 0) {
        final_src.push_back(working_slots[i]);
        final_dst.push_back(track_slots[i]);
      } else {
        // Triton h[k] is the state before chunk k; FlashInfer checkpoint k
        // the state after it.
        h_src.push_back(h_offset + lens / chunk -
                        (layout == ChunkStateLayout::FlashInferCheckpoints ? 1 : 0));
        h_dst.push_back(track_slots[i]);
      }
    }
    query_start += extend_lens[i];
    const std::int64_t states = layout == ChunkStateLayout::FlashInferCheckpoints
                                    ? extend_lens[i] / chunk
                                    : (extend_lens[i] - 1) / chunk + 1;
    h_offset += states;
    checkpoint_cu.push_back(h_offset);
  }
  GatedDeltaExtendTrack track;
  if (conv_dst.empty()) return track;
  for (const std::int64_t source : h_src)
    if (source < 0)
      throw std::invalid_argument("tracked GDN state precedes the first FlashInfer checkpoint");
  const auto to_device = [&](const std::vector<std::int64_t>& values) {
    return host_tensor(values, at::kLong, device);
  };
  track.conv_indices = to_device(conv_rows).view({-1, conv_state_len});
  track.conv_dst = to_device(conv_dst);
  track.h_src = to_device(h_src);
  track.h_dst = to_device(h_dst);
  track.final_src = to_device(final_src);
  track.final_dst = to_device(final_dst);
  // FlashInfer returns checkpoints only when asked; ask only when an unaligned
  // row needs one.
  if (layout == ChunkStateLayout::FlashInferCheckpoints && !h_src.empty()) {
    track.checkpoint_cu_starts = to_device(checkpoint_cu);
    track.num_checkpoints = checkpoint_cu.back();
    track.checkpoint_every_n_tokens = chunk;
  }
  return track;
}

void GatedDeltaBatch::set_extend_tracking(const std::vector<std::int64_t>& extend_lens,
                                          const std::vector<std::int64_t>& prefix_lens,
                                          const std::vector<std::int64_t>& track_seqlens,
                                          const std::vector<std::int32_t>& track_slots,
                                          const std::vector<std::int32_t>& working_slots,
                                          std::int64_t conv_state_len, std::int64_t chunk,
                                          ChunkStateLayout layout) {
  const GatedDeltaExtendTrack track = make_gated_delta_extend_track(
      extend_lens, prefix_lens, track_seqlens,
      std::vector<std::int64_t>(track_slots.begin(), track_slots.end()),
      std::vector<std::int64_t>(working_slots.begin(), working_slots.end()), conv_state_len,
      chunk, layout, cache_indices.device());
  set_extend_tracking(track);
}

void GatedDeltaBatch::set_extend_tracking(const GatedDeltaExtendTrack& track) {
  if (!track.defined()) return;
  track_conv_indices = track.conv_indices;
  track_conv_dst = track.conv_dst;
  track_ssm_h_src = track.h_src;
  track_ssm_h_dst = track.h_dst;
  track_ssm_final_src = track.final_src;
  track_ssm_final_dst = track.final_dst;
  checkpoint_cu_starts = track.checkpoint_cu_starts;
  num_checkpoints = track.num_checkpoints;
  checkpoint_every_n_tokens = track.checkpoint_every_n_tokens;
}

GatedDeltaBatch GatedDeltaBatch::decode_step(const at::Tensor& cache_indices) {
  GatedDeltaBatch batch;
  batch.decode = true;
  batch.num_sequences = cache_indices.size(0);
  batch.num_tokens = batch.num_sequences;
  batch.cache_indices = cache_indices;
  return batch;
}

GatedDeltaBatch GatedDeltaBatch::target_verify_step(const at::Tensor& cache_indices,
                                                    std::int64_t draft_tokens,
                                                    const at::Tensor& intermediate_indices,
                                                    std::int64_t real_sequences) {
  GatedDeltaBatch batch;
  batch.target_verify = true;
  batch.draft_tokens = draft_tokens;
  batch.num_sequences = cache_indices.size(0);
  batch.num_tokens = batch.num_sequences * draft_tokens;
  batch.cache_indices = cache_indices;
  batch.intermediate_indices = intermediate_indices;
  // Uniform draft_token_num tokens per sequence; padded rows start and end
  // at the real tokens' end.
  batch.query_start_loc =
      at::arange(0, batch.num_tokens + 1, draft_tokens,
                 at::TensorOptions().device(cache_indices.device()).dtype(at::kInt));
  if (real_sequences >= 0 && real_sequences < batch.num_sequences)
    batch.query_start_loc.narrow(0, real_sequences + 1, batch.num_sequences - real_sequences)
        .fill_(real_sequences * draft_tokens);
  return batch;
}

GatedDeltaBatch GatedDeltaBatch::positional_target_verify(const at::Tensor& cache_indices,
    std::int64_t draft_tokens, std::int64_t discard_row, std::int64_t real_sequences) {
  const auto sequences = cache_indices.size(0);
  if (discard_row < 0 || discard_row > std::numeric_limits<std::int32_t>::max() ||
      real_sequences < 0 || real_sequences > std::min(sequences, discard_row))
    throw std::invalid_argument("positional verify requires live rows within the request capacity");
  auto indices = at::arange(sequences, cache_indices.options().dtype(at::kInt)).clamp_max(discard_row);
  auto batch = target_verify_step(cache_indices, draft_tokens, indices, real_sequences);
  batch.positional_scratch_rows = std::min(sequences, discard_row + 1);
  return batch;
}

GatedDeltaBatch GatedDeltaBatch::target_verify_batch(const ForwardBatch& forward,
    const at::Tensor& cache_indices, const at::Tensor& intermediate_indices) {
  const auto* spec = dynamic_cast<const TreeSpecInput*>(forward.spec_info.get());
  if (!is_target_verify(forward.forward_mode) || !spec || !spec->is_verify_input() ||
      spec->num_tokens_per_req() <= 0 || forward.batch_size <= 0 ||
      cache_indices.dim() != 1 || cache_indices.numel() != forward.batch_size ||
      intermediate_indices.dim() != 1 || intermediate_indices.numel() != forward.batch_size ||
      cache_indices.device() != forward.device || intermediate_indices.device() != forward.device)
    throw std::invalid_argument("target verify requires speculative width and target working/scratch rows");
  auto batch = target_verify_step(cache_indices, spec->num_tokens_per_req(), intermediate_indices);
  if (forward.num_token_non_padded.defined())
    batch.query_start_loc = at::minimum(batch.query_start_loc,
        forward.num_token_non_padded.to(batch.query_start_loc.options()));
  if (spec->retrieve_next_token.defined() != spec->retrieve_next_sibling.defined())
    throw std::invalid_argument("target verify requires both child and sibling links");
  if (spec->retrieve_next_token.defined()) {
    for (const auto& links : {spec->retrieve_next_token, spec->retrieve_next_sibling})
      if (links.device() != forward.device || !links.is_contiguous() ||
          (links.scalar_type() != at::kInt && links.scalar_type() != at::kLong) ||
          links.sizes() != at::IntArrayRef({forward.batch_size, spec->num_tokens_per_req()}))
        throw std::invalid_argument("target verify links require contiguous integer [batch,width] tensors");
    batch.retrieve_next_token = spec->retrieve_next_token;
    batch.retrieve_next_sibling = spec->retrieve_next_sibling;
    batch.retrieve_parent_token = at::empty_like(spec->retrieve_next_token);
  }
  return batch;
}

VerifyCommitSteps verify_commit_steps(const PackageKernels& kernels,
                                      const at::Tensor& accept_index,
                                      const at::Tensor& accept_lens,
                                      const at::Tensor& seq_lens, std::int64_t draft_tokens,
                                      std::int64_t track_interval) {
  const at::Tensor index = accept_index.contiguous();
  const std::int64_t bs = accept_lens.size(0);
  const auto i64 = accept_lens.options().dtype(at::kLong);
  VerifyCommitSteps steps;
  steps.last_correct = at::empty({bs}, i64);
  const bool has_track = seq_lens.defined();
  steps.track = has_track ? at::empty({bs}, i64) : at::Tensor();
  TritonLaunchArgs args;
  args.pointer(index).pointer(accept_lens).pointer(has_track ? seq_lens : accept_lens)
      .pointer(steps.last_correct).pointer(has_track ? steps.track : steps.last_correct)
      .integer(draft_tokens).integer(index.size(1)).integer(track_interval)
      .constexpr_bool(has_track);
  kernels.launch_triton("_fused_commit_track_indices_kernel", args, options(""),
                        {u32(bs), 1, 1}, current_stream(accept_lens.device()));
  return steps;
}

namespace {
constexpr std::int64_t kScatterBlock = 1024;
// A recurrent state is a megabyte per layer and request: longer copies per
// launched block keep the memory pipeline full.
constexpr std::int64_t kStateScatterBlock = 8192;
constexpr const char* kStateScatter = "_fused_mamba_state_scatter_with_mask_kernel";
constexpr const char* kConvScatter = "_fused_conv_window_scatter_multi_kernel";
}  // namespace

TritonLaunchArgs commit_state_scatter_args(const at::Tensor& src, const at::Tensor& dst,
    const at::Tensor& idx, const at::Tensor& step, const at::Tensor& src_rows) {
  TritonLaunchArgs args;
  args.pointer(src).pointer(dst).pointer(idx).pointer(step).pointer(src_rows)
      .constexpr_int(dst.numel() / (dst.size(0) * dst.size(1)))
      .integer(src.stride(0)).integer(src.stride(1)).integer(src.stride(2))
      .integer(dst.stride(0)).integer(dst.stride(1))
      .integer(src.size(1)).integer(src.size(2)).integer(dst.size(1))
      .constexpr_int(kStateScatterBlock);
  return args;
}
TritonLaunchArgs commit_conv_scatter_args(const at::Tensor& meta, const at::Tensor& idx1,
    const at::Tensor& st1, const at::Tensor& idx2, const at::Tensor& st2, std::int64_t n1,
    const at::Tensor& src, const at::Tensor& dst) {
  TritonLaunchArgs args;
  args.pointer(meta).pointer(idx1).pointer(st1).pointer(idx2).pointer(st2).integer(n1)
      .integer(src.size(1)).integer(src.size(2)).integer(dst.size(1))
      .constexpr_int(1).constexpr_int(12).constexpr_int(kScatterBlock);
  return args;
}

namespace {
constexpr char kKdaFold[] = "kda_replayssm_exact_fold_kernel";
const auto kKdaFoldOptions = options("'num_warps': 1, 'num_stages': 3, ");

TritonLaunchArgs kda_fold_args(const at::Tensor& state, const KDAReplaySSMRing& ring,
    const at::Tensor& slots, const at::Tensor& lens, const at::Tensor& rows,
    const at::Tensor& track_slots, const at::Tensor& track_steps) {
  const bool track = track_slots.defined();
  const auto k = state.size(4), v = state.size(3);
  TritonLaunchArgs args;
  args.pointer(state).pointer(ring.raw_v).pointer(ring.raw_k).pointer(ring.gate)
      .pointer(ring.beta).pointer(slots).pointer(lens)
      .pointer(track ? track_slots : slots).pointer(track ? track_steps : lens);
  for (const auto dim : {1, 0}) {
    for (const auto* tensor : {&state, &ring.raw_v, &ring.raw_k, &ring.gate, &ring.beta})
      args.constexpr_int(tensor->stride(dim));
  }
  args.constexpr_int(slots.stride(0)).constexpr_int(lens.stride(0))
      .constexpr_int(track ? track_slots.stride(0) : 0).constexpr_int(track ? track_steps.stride(0) : 0)
      .constexpr_int(ring.raw_k.size(2)).constexpr_int(state.size(2))
      .constexpr_int(k).constexpr_int(v).constexpr_int(next_power_of_2(k))
      .constexpr_int(std::min<int64_t>(next_power_of_2(v), 8))
      .constexpr_int(ring.raw_v.size(-2)).constexpr_bool(true)
      .constexpr_int(0).constexpr_bool(track).pointer(rows).constexpr_int(rows.stride(0)).constexpr_bool(true);
  return args;
}
}  // namespace

void commit_verify_states(const PackageKernels& kernels, MambaStatePool& pool,
                          const at::Tensor& state_indices, const VerifyCommitSteps& steps,
                          const at::Tensor& track_indices) {
  const std::int64_t n1 = steps.last_correct.size(0);
  if (n1 == 0) return;
  const auto device = pool.packed_gdn_temporal().device();
  const auto stream = current_stream(device);
  // fused_mamba_state_scatter_with_mask(temporal, intermediate_ssm, ...).
  const auto scatter_ssm = [&](const at::Tensor& dst_indices, const at::Tensor& step_indices) {
    const at::Tensor& dst = pool.packed_gdn_temporal();
    const at::Tensor& src = pool.packed_gdn_intermediate_temporal();
    const std::int64_t requests = step_indices.size(0);
    const std::int64_t elem = dst.numel() / (dst.size(0) * dst.size(1));
    const at::Tensor idx = dst_indices.to(at::kInt).contiguous();
    const at::Tensor step = step_indices.to(at::kInt).contiguous();
    // Request i reads scratch row i.
    const at::Tensor src_rows = at::arange(requests, step.options());
    auto args = commit_state_scatter_args(src, dst, idx, step, src_rows);
    kernels.launch_triton(kStateScatter, args, options(""),
                          {u32(requests), u32(dst.size(0)), u32(cdiv(elem, kStateScatterBlock))}, stream);
  };
  const bool track = track_indices.defined();
  const auto& ring = pool.kda_spec_ring();
  if (ring.defined()) {
    const auto& state = pool.packed_gdn_temporal();
    const auto slots = state_indices.slice(0, 0, n1).to(at::kInt).contiguous();
    const auto lens = steps.last_correct.to(at::kInt) + 1;
    const auto rows = at::arange(n1, slots.options());
    const auto track_slots = track ? track_indices.to(at::kLong).contiguous() : at::Tensor();
    const auto track_steps = track ? steps.track.to(at::kLong).contiguous() : at::Tensor();
    auto args = kda_fold_args(state, ring, slots, lens, rows, track_slots, track_steps);
    const auto v_tile = std::min<int64_t>(next_power_of_2(state.size(3)), 8);
    kernels.launch_triton(kKdaFold, args, kKdaFoldOptions,
        {u32(cdiv(state.size(3), v_tile)), u32(n1), u32(state.size(2)*state.size(0))}, stream);
  } else if (pool.verify_tuples_reserved()) {
    // The lossless tuple verify replays the accepted state from the
    // pre-verify slot state (verify ran without a state update). The in-place
    // replay overwrites the working slot, so the checkpoint replay, which
    // reads the same slot, runs first. Request i reads tuple row i.
    const auto& state = pool.packed_gdn_temporal();
    const auto& tuples = pool.packed_gdn_verify_tuples();
    const auto slots = state_indices.slice(0, 0, n1);
    const auto rows = at::arange(n1, slots.options().dtype(at::kLong));
    if (track) {
      const std::int64_t n2 = steps.track.size(0);
      replay_gdn_verify_tuples(kernels, state, tuples, slots.slice(0, 0, n2),
          rows.slice(0, 0, n2), steps.track, track_indices.slice(0, 0, n2));
    }
    replay_gdn_verify_tuples(kernels, state, tuples, slots, rows, steps.last_correct);
  } else {
    scatter_ssm(state_indices, steps.last_correct);
    if (track) scatter_ssm(track_indices, steps.track);
  }
  // fused_conv_window_scatter_multi over the single conv type: the meta row of
  // (dst = conv, src = the sliding-window view of intermediate_conv).
  const at::Tensor& dst = pool.packed_gdn_convolution();
  const at::Tensor src = pool.packed_gdn_intermediate_convolution_windows();
  const std::int64_t elem = dst.size(2) * dst.size(3);
  const at::Tensor idx1 = state_indices.contiguous();
  const at::Tensor st1 = steps.last_correct.contiguous();
  const at::Tensor idx2 = track ? track_indices.contiguous() : idx1;
  const at::Tensor st2 = track ? steps.track.contiguous() : st1;
  const std::int64_t n2 = track ? steps.track.size(0) : 0;
  auto args = commit_conv_scatter_args(pool.speculative_convolution_scatter_metadata(), idx1, st1,
                                idx2, st2, n1, src, dst);
  kernels.launch_triton(kConvScatter, args, options(""),
                        {u32(n1 + n2), u32(dst.size(0)), u32(cdiv(elem, kScatterBlock))}, stream);
  commit_ple_verify_states(kernels, pool, state_indices, steps, track_indices);
}

// The PLE short-convolution windows and the n-gram context part roll the
// accepted step into the working slot (and the checkpoint slot), like the GDN
// states above.
void commit_ple_verify_states(const PackageKernels& kernels, MambaStatePool& pool,
                              const at::Tensor& state_indices, const VerifyCommitSteps& steps,
                              const at::Tensor& track_indices) {
  const std::int64_t n1 = steps.last_correct.size(0);
  const at::Tensor& ple = pool.packed_ple_convolution();
  if (n1 == 0 || !ple.defined() || ple.numel() == 0) return;
  const bool track = track_indices.defined();
  const auto stream = current_stream(ple.device());
  const at::Tensor src = pool.packed_ple_intermediate_convolution_windows();
  const std::int64_t elem = ple.size(2) * ple.size(3);
  const at::Tensor idx1 = state_indices.contiguous();
  const at::Tensor st1 = steps.last_correct.contiguous();
  const at::Tensor idx2 = track ? track_indices.contiguous() : idx1;
  const at::Tensor st2 = track ? steps.track.contiguous() : st1;
  const std::int64_t n2 = track ? steps.track.size(0) : 0;
  auto args = commit_conv_scatter_args(pool.speculative_ple_convolution_scatter_metadata(), idx1, st1,
                                idx2, st2, n1, src, ple);
  kernels.launch_triton(kConvScatter, args, options(""),
                        {u32(n1 + n2), u32(ple.size(0)), u32(cdiv(elem, kScatterBlock))}, stream);
  const at::Tensor& context = pool.ngram_context();
  const at::Tensor& intermediate = pool.ngram_intermediate_context();
  if (!context.defined()) return;
  // Masked speculative-state scatter over the n-gram part: dst [1, slots, C]
  // context, src [1, rows, steps, C] per-step snapshots.
  const auto dst = context.unsqueeze(0);
  const auto ngram_src = intermediate.unsqueeze(0);
  const std::int64_t ngram_elem = context.size(1);
  const auto scatter = [&](const at::Tensor& dst_indices, const at::Tensor& step_indices) {
    const std::int64_t requests = step_indices.size(0);
    const at::Tensor idx = dst_indices.slice(0, 0, requests).to(at::kInt).contiguous();
    const at::Tensor step = step_indices.to(at::kInt).contiguous();
    const at::Tensor src_rows = at::arange(requests, step.options());
    auto ngram = commit_state_scatter_args(ngram_src, dst, idx, step, src_rows);
    kernels.launch_triton(kStateScatter, ngram, options(""),
                          {u32(requests), u32(dst.size(0)), u32(cdiv(ngram_elem, kStateScatterBlock))}, stream);
  };
  scatter(idx1, st1);
  if (track) scatter(idx2, st2);
}

std::vector<std::pair<std::string, std::string>> commit_verify_states_warmup_keys(
    const CommitVerifyStateTensors& pool, std::int64_t max_requests) {
  // commit_verify_states for N requests: int32 [N] working slots, int64 [N]
  // steps and, when tracking, int64 [N] checkpoint slots. Every other
  // argument is the pool's; N reaches only the conv scatters' row count.
  std::set<std::pair<std::string, std::string>> keys;
  if (!pool.temporal.defined() || max_requests < 1) return {};
  const auto key = [](const TritonLaunchArgs& args) { return args.key(options("")); };
  for (const auto n : triton_integer_class_values(max_requests)) {
    const auto i32 = triton_key_tensor(at::kInt, {n});
    const auto i64 = triton_key_tensor(at::kLong, {n});
    if (pool.intermediate_temporal.defined())
      keys.emplace(kStateScatter, key(commit_state_scatter_args(
          pool.intermediate_temporal, pool.temporal, i32, i32, i32)));
    if (pool.tuples.defined())
      keys.emplace(kGDNVerifyTupleReplayKernel, gdn_verify_tuple_replay_args(
          pool.temporal, pool.tuples, i64, i64, i64, i32).key(gdn_verify_tuple_replay_options()));
    const auto conv = [&](const at::Tensor& meta, const at::Tensor& src, const at::Tensor& dst) {
      keys.emplace(kConvScatter, key(commit_conv_scatter_args(meta, i32, i64, i32, i64, n, src, dst)));
      keys.emplace(kConvScatter, key(commit_conv_scatter_args(meta, i32, i64, i64, i64, n, src, dst)));
    };
    conv(pool.convolution_metadata, pool.intermediate_convolution, pool.convolution);
    if (pool.ple_convolution.defined() && pool.ple_convolution.numel()) {
      conv(pool.ple_metadata, pool.ple_intermediate_convolution, pool.ple_convolution);
      if (pool.ngram_context.defined())
        keys.emplace(kStateScatter, key(commit_state_scatter_args(
            pool.ngram_intermediate_context.unsqueeze(0), pool.ngram_context.unsqueeze(0),
            i32, i32, i32)));
    }
  }
  return {keys.begin(), keys.end()};
}

void prepare_commit_verify_states(const PackageKernels& kernels, MambaStatePool& pool,
                                  std::int64_t max_requests) {
  if (!pool.speculative_reserved() || !pool.packed_gdn_temporal().defined()) return;
  if (pool.kda_spec_ring().defined() && max_requests > 0) {
    // All row tensors are contiguous. Their count changes only the launch grid.
    const auto i32 = triton_key_tensor(at::kInt, {1});
    const auto i64 = triton_key_tensor(at::kLong, {1});
    for (const auto track : {false, true}) {
      auto args = kda_fold_args(pool.packed_gdn_temporal(), pool.kda_spec_ring(), i32, i32, i32,
          track ? i64 : at::Tensor(), track ? i64 : at::Tensor());
      kernels.prepare_triton(kKdaFold, args.key(kKdaFoldOptions));
    }
  }
  CommitVerifyStateTensors tensors{pool.packed_gdn_temporal(),
      pool.packed_gdn_intermediate_temporal(), pool.packed_gdn_convolution(),
      pool.packed_gdn_intermediate_convolution_windows(),
      pool.speculative_convolution_scatter_metadata()};
  if (pool.verify_tuples_reserved()) tensors.tuples = pool.packed_gdn_verify_tuples();
  if (pool.packed_ple_convolution().defined() && pool.packed_ple_convolution().numel()) {
    tensors.ple_convolution = pool.packed_ple_convolution();
    tensors.ple_intermediate_convolution = pool.packed_ple_intermediate_convolution_windows();
    tensors.ple_metadata = pool.speculative_ple_convolution_scatter_metadata();
    tensors.ngram_context = pool.ngram_context();
    tensors.ngram_intermediate_context = pool.ngram_intermediate_context();
  }
  for (const auto& [kernel, key] : commit_verify_states_warmup_keys(tensors, max_requests))
    kernels.prepare_triton(kernel, key);
}

}  // namespace qvac_grid
