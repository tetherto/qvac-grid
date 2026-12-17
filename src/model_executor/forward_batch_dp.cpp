#include "qvac_grid/model_executor/forward_batch.h"
#include "qvac_grid/model_executor/two_batch_overlap.h"
#include "qvac_grid/layers/attention/attention_backend.h"
#include "qvac_grid/layers/logits_processor.h"
#include <algorithm>
#include <numeric>
#include <stdexcept>

namespace qvac_grid {
namespace {
at::Tensor pad(const at::Tensor& tensor, std::int64_t rows, std::int64_t fill = 0) {
  if (!tensor.defined() || tensor.size(0) >= rows) return tensor;
  auto shape = tensor.sizes().vec();
  shape[0] = rows - tensor.size(0);
  return at::cat({tensor, at::full(shape, fill, tensor.options())});
}
template<class T> void pad(std::optional<std::vector<T>>& rows, std::size_t count) {
  if (rows && rows->size() < count) rows->resize(count, T{});
}
void trim(at::Tensor& tensor, std::int64_t rows) {
  if (tensor.defined()) tensor = tensor.slice(0, 0, rows);
}
}

std::int64_t ForwardBatch::max_dp_batch_size() const {
  if (!original_global_num_tokens_cpu || original_global_num_tokens_cpu->empty())
    throw std::logic_error("DP CUDA graph replay requires raw per-rank request counts");
  return *std::max_element(original_global_num_tokens_cpu->begin(), original_global_num_tokens_cpu->end());
}

void ForwardBatch::init_dp_graph_counts(const DpAttentionConfig& config,
    std::int64_t tokens_per_request, std::int64_t logits_per_request, std::int64_t custom_max_bytes) {
  const auto shards = config.topology.attn_dp_size();
  if (batch_size <= 0 || tokens_per_request <= 0 || logits_per_request <= 0 ||
      num_tokens() != batch_size * tokens_per_request)
    throw std::invalid_argument("DP capture requires a populated fixed-width request bucket");
  const auto opts = input_ids.options().dtype(at::kLong);
  original_global_num_tokens_cpu.emplace(shards, batch_size);
  global_num_tokens_cpu.emplace(shards, num_tokens());
  global_num_tokens_for_logprob_cpu.emplace(shards, batch_size * logits_per_request);
  global_num_tokens_gpu = at::full({shards}, num_tokens(), opts);
  global_num_tokens_for_logprob_gpu = at::full({shards}, batch_size * logits_per_request, opts);
  global_dp_buffer_len = shards * num_tokens();
  dp_padding_mode = get_dp_padding_mode_in_cuda_graph(*global_num_tokens_cpu, config, custom_max_bytes);
  attn_tp_sequence_sharded = true;
  dp_local_start_pos = at::Tensor{};
  dp_local_num_tokens = at::Tensor{};
  (void)get_dp_local_info(*this, config);
}

void ForwardBatch::init_compact_verify_counts(const DpAttentionConfig& config, std::int64_t compact_shards) {
  const auto shards = config.topology.attn_dp_size();
  if (forward_mode != ForwardMode::TARGET_VERIFY || config.force_max_len ||
      config.topology.attn_tp_size() != 1 || compact_shards <= 0 || compact_shards > shards / 2)
    throw std::invalid_argument("compact verify requires independent attention ranks and a partial global batch");
  const auto n = num_tokens();
  auto& counts = global_num_tokens_cpu.value();
  std::fill(counts.begin() + compact_shards, counts.end(), 0);
  global_num_tokens_for_logprob_cpu = counts;
  global_num_tokens_gpu.narrow(0, compact_shards, shards - compact_shards).zero_();
  global_num_tokens_for_logprob_gpu.copy_(global_num_tokens_gpu);
  const auto slot = config.topology.attn_dp_rank(config.tp_rank);
  dp_local_start_pos.fill_(compact_shards == 1 ? 0 : std::min(slot, compact_shards) * n);
  dp_local_num_tokens = global_num_tokens_gpu[slot];
  global_dp_buffer_len = n * compact_shards;
  dp_padding_mode = DpPaddingMode::SUM_LEN;
}

void ForwardBatch::stage_compact_verify_counts(const ForwardBatch& live, std::int64_t slot, bool multiple_shards) {
  global_num_tokens_gpu.copy_(live.global_num_tokens_gpu);
  global_num_tokens_for_logprob_gpu.copy_(live.global_num_tokens_for_logprob_gpu);
  if (multiple_shards && slot > 0)
    dp_local_start_pos.copy_(live.global_num_tokens_gpu.narrow(0, 0, slot).sum());
}

void ForwardBatch::prepare_mlp_sync_batch(const DpAttentionConfig& config,
    std::int64_t seq_len_fill, const PackageKernels* kernels, std::int64_t custom_max_bytes,
    std::span<const std::int64_t> prefill_capture_buckets,
    bool prefill_graph_tolerates_sum_len, const AttentionBackend* attn_backend,
    const TpCpuAllGather* tp_cpu_group) {
  global_late_layer_num_tokens_cpu.reset();
  tbo_first_tokens.reset();
  // Decode (ordinary or EAGLE draft), TARGET_VERIFY, DRAFT_EXTEND_V2 and IDLE
  // share the per-request branch; a speculative input supplies the uniform
  // width its counts were scaled by (spec_scale_global_num_tokens).
  const bool speculative = is_target_verify(forward_mode) || is_draft_extend_v2(forward_mode);
  if (!(is_decode(forward_mode) || is_idle(forward_mode) || speculative ||
        forward_mode == ForwardMode::EXTEND || is_mixed(forward_mode)))
    throw std::invalid_argument("DP eager preparation requires decode/verify/draft-extend/extend/mixed/idle");
  const bool per_request = speculative || is_decode(forward_mode) || is_idle(forward_mode);
  if ((speculative && !spec_info) ||
      (spec_info && per_request && spec_info->num_tokens_per_req() <= 0))
    throw std::invalid_argument("DP speculative preparation requires its input's per-request width");
  if (original_batch_size)
    throw std::logic_error("DP batch preparation must be paired with post-forward restoration");
  if (!global_num_tokens_cpu || !global_num_tokens_for_logprob_cpu ||
      global_num_tokens_cpu->empty() ||
      global_num_tokens_cpu->size() != global_num_tokens_for_logprob_cpu->size())
    throw std::invalid_argument("DP eager preparation requires gathered token and logprob counts");
  auto counts = *global_num_tokens_cpu;
  if (counts.size() != 1 && counts.size() != static_cast<std::size_t>(config.topology.attn_dp_size()))
    throw std::invalid_argument("DP counts do not belong to this attention topology");
  const auto slot = counts.size() == 1 ? 0 : config.topology.attn_dp_rank(config.tp_rank);
  const auto alignment = config.topology.attn_tp_size();
  for (auto& n : counts) {
    if (n < 0) throw std::invalid_argument("DP token counts must be nonnegative");
    n = (n + alignment - 1) / alignment * alignment;
  }
  dp_padding_mode = get_dp_padding_mode(is_extend_in_batch, counts, config, custom_max_bytes);
  // A captured DP gather or rank-coupled MoE requires every shard to select
  // the same prefill bucket. The global vote and aligned counts are identical
  // on all ranks. Oversize or vetoed batches retain the ordinary eager padding
  // policy.
  if (can_run_dp_prefill_cuda_graph && is_extend_in_batch &&
      !prefill_capture_buckets.empty() && !prefill_graph_tolerates_sum_len) {
    // Independent attention ranks can leave an empty shard in IDLE and
    // still execute its experts on rows gathered from the busy shards.
    const bool pack_expert_rows = config.topology.moe_ep_size() > 1 && alignment == 1 &&
        *dp_padding_mode == DpPaddingMode::SUM_LEN &&
        std::find(counts.begin(), counts.end(), 0) != counts.end();
    if (pack_expert_rows) {
      can_run_dp_prefill_cuda_graph = false;
    } else {
      const auto max_tokens = *std::max_element(counts.begin(), counts.end());
      std::optional<std::int64_t> bucket;
      for (const auto size : prefill_capture_buckets)
        if (size >= max_tokens && (!bucket || size < *bucket)) bucket = size;
      if (bucket) {
        dp_padding_mode = DpPaddingMode::MAX_LEN;
        std::fill(counts.begin(), counts.end(), *bucket);
      }
    }
  }
  if (*dp_padding_mode == DpPaddingMode::MAX_LEN)
    std::fill(counts.begin(), counts.end(), *std::max_element(counts.begin(), counts.end()));
  if (config.tbo_threshold && is_extend_in_batch && *dp_padding_mode == DpPaddingMode::SUM_LEN &&
      counts.size() > 1 && config.tbo_chunk_size >= 2 &&
      std::all_of(counts.begin(), counts.end(), [&](auto n) { return n == config.tbo_chunk_size; })) {
    if (!tp_cpu_group || !*tp_cpu_group)
      throw std::logic_error("two-batch overlap requires the TP CPU group");
    const auto first = forward_mode == ForwardMode::EXTEND && extend_seq_lens_cpu
        ? tbo_split_tokens(*extend_seq_lens_cpu, *config.tbo_threshold) : 0;
    auto splits = (*tp_cpu_group)(first);
    if (splits.size() != counts.size() || splits[slot] != first)
      throw std::logic_error("two-batch split counts disagree with the attention topology");
    if (std::all_of(splits.begin(), splits.end(), [&](auto n) {
          return n == config.tbo_chunk_size / 2 && 2 * n == config.tbo_chunk_size;
        }))
      tbo_first_tokens = std::move(splits);
  }
  const auto tokens = counts[slot];
  if (tokens < num_tokens())
    throw std::invalid_argument("DP gathered local count is smaller than the prepared input");
  // Check before mutating the batch: a CUDA launch needs the packaged kernel.
  if (device.is_cuda() && !kernels)
    throw std::invalid_argument("DP eager preparation requires the kernel package");
  original_batch_size = batch_size;
  original_num_tokens = positions.size(0);
  global_dp_buffer_len = std::accumulate(counts.begin(), counts.end(), std::int64_t{0});
  global_num_tokens_padded_cpu = counts;
  attn_tp_sequence_sharded = true;
  auto bs = batch_size;
  if (per_request) {
    if (config.hybrid_ssm && spec_info && !spec_info->is_draft_input()) {
      // Hybrid-SSM verify batches keep their verify layout; an idle shard runs
      // its peers' TARGET_VERIFY over padding rows. Invert the scaling.
      if (is_idle(forward_mode)) {
        original_forward_mode = forward_mode;
        forward_mode = ForwardMode::TARGET_VERIFY;
      }
      bs = batch_size = tokens / spec_info->num_tokens_per_req();
    } else if (is_extend_in_batch && *dp_padding_mode == DpPaddingMode::MAX_LEN) {
      original_forward_mode = forward_mode;
      forward_mode = ForwardMode::EXTEND;
      if (seq_lens.size(0) == 0) {
        extend_num_tokens = tokens;
        extend_seq_lens = at::full({1}, tokens, seq_lens.options().dtype(at::kInt));
        extend_prefix_lens = at::zeros({1}, seq_lens.options());
        extend_start_loc = at::zeros({1}, seq_lens.options().dtype(at::kInt));
        seq_lens = at::full({1}, tokens, seq_lens.options());
        orig_seq_lens = at::full({1}, tokens,
            orig_seq_lens.defined() ? orig_seq_lens.options() : seq_lens.options().dtype(at::kInt));
        seq_lens_sum = tokens; seq_lens_cpu = {tokens};
        extend_prefix_lens_cpu = std::vector<std::int32_t>{0};
        extend_seq_lens_cpu = std::vector<std::int32_t>{static_cast<std::int32_t>(tokens)};
        extend_logprob_start_lens_cpu = std::vector<std::int32_t>{0};
        bs = batch_size = 1;
        global_num_token_non_padded_cpu = 0;
        if (global_num_token_non_padded.defined()) global_num_token_non_padded.zero_();
      } else {
        extend_num_tokens = bs;
        extend_seq_lens = at::ones_like(seq_lens);
        extend_prefix_lens = seq_lens - 1;
        extend_start_loc = at::arange(bs, seq_lens.options().dtype(at::kInt));
        extend_prefix_lens_cpu.emplace();
        for (auto n : seq_lens_cpu) extend_prefix_lens_cpu->push_back(n - 1);
        extend_seq_lens_cpu = std::vector<std::int32_t>(bs, 1);
        extend_logprob_start_lens_cpu = extend_prefix_lens_cpu;
      }
    } else {
      bs = batch_size = spec_info ? tokens / spec_info->num_tokens_per_req() : tokens;
    }
  } else if (is_extend(forward_mode)) extend_num_tokens = tokens;

  const auto host_ids = host_input_ids();
  input_ids = pad(input_ids, tokens);
  if (host_ids.defined()) {
    input_ids_upload_source = pad(host_ids, tokens);
    input_ids_upload_result = input_ids;
    input_ids_upload_version = input_ids.is_inference() ? -1 : input_ids._version();
  }
  input_embeds = pad(input_embeds, tokens);
  req_pool_indices = pad(req_pool_indices, bs);
  req_pool_indices_cpu.resize(bs, 0);
  seq_lens_sum += seq_len_fill * (bs - seq_lens.size(0));
  seq_lens = pad(seq_lens, bs, seq_len_fill);
  seq_lens_cpu.resize(bs, seq_len_fill);
  out_cache_loc = pad(out_cache_loc, tokens);
  encoder_lens = pad(encoder_lens, bs);
  positions = pad(positions, tokens);
  mamba_track_indices = pad(mamba_track_indices, bs);
  mamba_track_mask = pad(mamba_track_mask, bs);
  mamba_track_seqlens = pad(mamba_track_seqlens, bs);
  pad(mamba_track_indices_cpu, bs);
  pad(mamba_track_mask_cpu, bs); pad(mamba_track_seqlens_cpu, bs);
  if (mrope_positions.defined()) {
    auto transposed = pad(mrope_positions.transpose(0, 1), tokens);
    mrope_positions = transposed.transpose(0, 1).contiguous();
  }
  // Draft-extend padding uses the fixed per-request token width.
  const std::int64_t dummy_extend_len = spec_info && is_draft_extend_v2(forward_mode) &&
      spec_info->num_tokens_per_req() > 0 ? spec_info->num_tokens_per_req() : 0;
  extend_seq_lens = pad(extend_seq_lens, bs, dummy_extend_len);
  extend_prefix_lens = pad(extend_prefix_lens, bs);
  if (extend_seq_lens_cpu && extend_seq_lens_cpu->size() < static_cast<std::size_t>(bs))
    extend_seq_lens_cpu->resize(bs, static_cast<std::int32_t>(dummy_extend_len));
  pad(extend_prefix_lens_cpu, bs);
  pad(extend_logprob_start_lens_cpu, bs);
  global_num_tokens_cpu = counts;
  dp_local_start_pos = at::Tensor{}; dp_local_num_tokens = at::Tensor{};
  write_dp_token_counts(global_num_tokens_gpu, counts, kernels);
  // Exchanged here, not in the model forward: every rank reaches this point
  // after reshaping its batch and before it picks a prefill graph or eager.
  // ModelRunner.forward is the target's entry point.
  if (is_extend_in_batch && counts.size() > 1 && attn_backend) {
    if (const auto local_late_rows = attn_backend->late_layer_num_tokens(*this)) {
      if (!tp_cpu_group || !*tp_cpu_group)
        throw std::logic_error("the late-layer row exchange requires the TP CPU group");
      auto late_rows = (*tp_cpu_group)(*local_late_rows);
      // all_gather_single over the TP group into sync_group_size slots: one
      // count per DP rank needs attention TP 1.
      if (late_rows.size() != counts.size() || late_rows[slot] != *local_late_rows)
        throw std::logic_error("the late-layer row exchange needs one TP rank per DP rank");
      global_late_layer_num_tokens_cpu = std::move(late_rows);
    }
  }
}

void ForwardBatch::post_forward_mlp_sync_batch(LogitsProcessorOutput& output) {
  if (!original_batch_size || !original_num_tokens)
    throw std::logic_error("DP post-forward requires a prepared batch");
  if (original_forward_mode) forward_mode = *original_forward_mode;
  batch_size = *original_batch_size;
  trim(positions, *original_num_tokens);
  trim(seq_lens, batch_size); trim(req_pool_indices, batch_size);
  seq_lens_cpu.resize(batch_size); req_pool_indices_cpu.resize(batch_size);
  if (spec_info) {
    // Restore the draft input's out_cache_loc; the speculative worker reuses
    // its verify batch, so token and request rows go back too.
    trim(out_cache_loc, *original_num_tokens); trim(input_ids, *original_num_tokens);
    trim(extend_seq_lens, batch_size); trim(extend_prefix_lens, batch_size);
    if (extend_seq_lens_cpu) extend_seq_lens_cpu->resize(batch_size);
    if (extend_prefix_lens_cpu) extend_prefix_lens_cpu->resize(batch_size);
  }
  const auto output_rows = is_decode(forward_mode) || is_idle(forward_mode)
      ? batch_size : *original_num_tokens;
  trim(output.next_token_logits, output_rows);
  trim(output.hidden_states, output_rows);
  original_forward_mode.reset(); original_batch_size.reset(); original_num_tokens.reset();
}
}  // namespace qvac_grid
