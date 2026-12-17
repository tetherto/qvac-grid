#include "qvac_grid/layers/logits_processor.h"
#include <stdexcept>
#include <utility>
#include <numeric>
#include <algorithm>
#include "qvac_grid/distributed/multimem_all_gather.h"
#include "qvac_grid/distributed/nccl_group.h"
#include "qvac_grid/kernels/triton_specialization.h"
#include <c10/cuda/CUDAStream.h>

namespace qvac_grid {
at::Tensor LogitsProcessorOutput::concatenate_rows(
    const std::vector<at::Tensor>& partitions) {
  if (partitions.empty())
    throw std::invalid_argument("LogitsProcessorOutput: no row partitions");
  if (partitions.size() == 1)
    return partitions.front().contiguous();
  return at::cat(partitions, 0);
}

LogitsMetadata LogitsMetadata::from_forward_batch(const ForwardBatch& b) {
  if ((b.global_num_tokens_cpu || b.global_num_tokens_gpu.defined() ||
       b.global_num_tokens_for_logprob_cpu) && !b.global_num_tokens_for_logprob_gpu.defined())
    throw std::invalid_argument("LogitsProcessor: missing DP logprob token counts");
  if (b.return_hidden_states_before_norm)
    throw std::invalid_argument("LogitsProcessor: pre-norm hidden capture is not ported");
  if (b.token_ids_logprobs)
    for (const auto& ids : *b.token_ids_logprobs)
      if (!ids.empty()) throw std::invalid_argument("LogitsProcessor: token_ids_logprobs is not ported");
  LogitsMetadata m;
  m.forward_mode = b.original_forward_mode == ForwardMode::IDLE ? ForwardMode::IDLE : b.forward_mode;
  m.padded_idle_prefill = is_idle(m.forward_mode) && b.original_num_tokens == 0 &&
      (b.forward_mode == ForwardMode::EXTEND || (is_idle(b.forward_mode) && b.is_extend_in_batch));
  m.capture_hidden_mode = b.capture_hidden_mode;
  m.extend_seq_lens = b.extend_seq_lens;
  m.global_num_tokens_for_logprob_cpu = b.global_num_tokens_for_logprob_cpu;
  m.global_num_tokens_for_logprob_gpu = b.global_num_tokens_for_logprob_gpu;
  m.global_dp_buffer_len = b.global_dp_buffer_len;
  m.next_token_logits_buffer = b.next_token_logits_buffer;
  if (is_extend(m.forward_mode) && !is_target_verify(m.forward_mode) && b.return_logprob) {
    if (!b.extend_seq_lens_cpu || !b.extend_logprob_start_lens_cpu ||
        !b.top_logprobs_nums || !b.extend_input_logprob_token_ids_cpu)
      throw std::invalid_argument("LogitsProcessor: missing input logprob metadata");
    const auto& lengths = *b.extend_seq_lens_cpu;
    const auto& starts = *b.extend_logprob_start_lens_cpu;
    const auto& tops = *b.top_logprobs_nums;
    const auto& ids = *b.extend_input_logprob_token_ids_cpu;
    if (lengths.size() != starts.size() || lengths.size() != tops.size())
      throw std::invalid_argument("LogitsProcessor: inconsistent logprob metadata lengths");
    std::size_t offset = 0;
    for (std::size_t i = 0; i < lengths.size(); ++i) {
      if (lengths[i] <= 0 || starts[i] < 0 || starts[i] > lengths[i] || tops[i] < 0)
        throw std::invalid_argument("LogitsProcessor: invalid extend length/start/top-k");
      const auto count = static_cast<std::size_t>(lengths[i] - starts[i]);
      if (offset + count > ids.size()) throw std::invalid_argument("LogitsProcessor: short logprob token ids");
      InputLogprobRow row{lengths[i], starts[i], static_cast<std::uint32_t>(tops[i]), {}};
      row.token_ids.assign(ids.begin() + offset, ids.begin() + offset + count);
      m.input_logprob_rows.push_back(std::move(row));
      m.extend_return_logprob |= count > 0;
      offset += count;
    }
    if (offset != ids.size()) throw std::invalid_argument("LogitsProcessor: excess logprob token ids");
  }
  return m;
}

ForwardBatch LogitsMetadata::compute_dp_attention_metadata(const DpAttentionConfig& config) const {
  const auto& counts = global_num_tokens_for_logprob_gpu;
  if (!counts.defined() || counts.dim() != 1 || counts.scalar_type() != at::kLong ||
      counts.numel() != config.topology.attn_dp_size())
    throw std::invalid_argument("LogitsProcessor: expected one int64 logprob count per attention shard");
  ForwardBatch rows;
  rows.global_num_tokens_gpu = counts;
  rows.dp_padding_mode = DpPaddingMode::SUM_LEN;
  rows.global_dp_buffer_len = global_dp_buffer_len;
  if (global_num_tokens_for_logprob_cpu) {
    const auto& host = *global_num_tokens_for_logprob_cpu;
    if (host.size() != static_cast<std::size_t>(counts.numel()) ||
        std::any_of(host.begin(), host.end(), [](auto n) { return n < 0; }))
      throw std::invalid_argument("LogitsProcessor: invalid host logprob token counts");
    rows.global_dp_buffer_len = std::accumulate(host.begin(), host.end(), std::int64_t{0});
  }
  if (rows.global_dp_buffer_len < 0)
    throw std::invalid_argument("LogitsProcessor: negative DP buffer length");
  (void)get_dp_local_info(rows, config);
  return rows;
}

LogitsProcessor::LogitsProcessor(LogitsProcessorConfig config, const PackageKernels* kernels,
                               std::int64_t chunk_size,
                               std::optional<DpAttentionLogitsContext> dp_attention)
    : config_(config), kernels_(kernels), input_logprob_processor_(kernels, chunk_size),
      dp_attention_(std::move(dp_attention)) {
  if (config.vocab_size <= 0) throw std::invalid_argument("LogitsProcessor: invalid vocabulary size");
  if (config.enable_multi_item_scoring || config.return_full_logits)
    throw std::invalid_argument("LogitsProcessor: multi-item scoring and dLLM are not ported");
  if (config.enable_dp_attention != dp_attention_.has_value())
    throw std::invalid_argument("LogitsProcessor: DP attention requires worker-owned groups");
  if (config.enable_dp_lm_head && !dp_attention_)
    throw std::invalid_argument("LogitsProcessor: attention LM head requires worker-owned groups");
  if (dp_attention_) {
    const auto& dp = *dp_attention_;
    if (dp.config.hidden_size <= 0 || !dp.tp_group || !dp.attn_tp_group ||
        dp.tp_group->rank() != dp.config.tp_rank ||
        dp.tp_group->world_size() != dp.config.topology.tp_size() ||
        dp.attn_tp_group->rank() != dp.config.topology.attn_tp_rank(dp.config.tp_rank) ||
        dp.attn_tp_group->world_size() != dp.config.topology.attn_tp_size() ||
        dp.tp_group->devices() != dp.attn_tp_group->devices())
      throw std::invalid_argument("LogitsProcessor: DP groups differ from worker topology");
  }
}

bool LogitsProcessor::gather_dp_hidden_states() const {
  return dp_attention_ && !config_.enable_dp_lm_head &&
      dp_attention_->config.topology.attn_dp_size() > 1;
}

at::Tensor LogitsProcessor::_gather_attn_tp_logits(const at::Tensor& logits) const {
  auto& group = *dp_attention_->attn_tp_group;
  const auto size = group.world_size();
  if (size == 1) return logits;
  if (config_.vocab_size % size == 0) {
    auto output = at::empty({size, logits.size(0), config_.vocab_size / size}, logits.options());
    group.all_gather_into_tensor(output, logits);
    return output.permute({1, 0, 2}).reshape({logits.size(0), config_.vocab_size});
  }
  auto output = at::empty({config_.vocab_size, logits.size(0)}, logits.options()).t();
  auto slices = at::tensor_split(output, size, -1);
  group.all_gather_into_tensors(slices, logits);
  return output;
}

at::Tensor LogitsProcessor::_get_logits(const at::Tensor& hidden, const LMHeads& heads,
                                      const Gather& gather, const CopyLogits& copy_logits,
                                      const LogitsMetadata* metadata) const {
  if (heads.empty()) throw std::invalid_argument("LogitsProcessor: no LM head ranks");
  if (config_.enable_dp_lm_head && heads.size() != 1)
    throw std::invalid_argument("LogitsProcessor: attention LM head requires one process-rank head");
  if (heads.size() > 1 && !gather)
    throw std::invalid_argument("LogitsProcessor: TP logits require the caller's collective");
  at::Tensor head_input = hidden;
  std::optional<ForwardBatch> dp_rows;
  if (gather_dp_hidden_states()) {
    if (!metadata || !gather || heads.size() != 1)
      throw std::invalid_argument("LogitsProcessor: DP head requires metadata and a process-rank TP gather");
    const auto& dp = *dp_attention_;
    dp_rows = metadata->compute_dp_attention_metadata(dp.config);
    head_input = at::empty({dp_rows->global_dp_buffer_len, dp.config.hidden_size},
                          hidden.options().dtype(dp.config.dtype));
    auto local = hidden;
    dp_gather_replicate(head_input, local, *dp_rows, dp.config,
                        *dp.tp_group, *dp.attn_tp_group, kernels_);
  }
  std::vector<at::Tensor> shards;
  shards.reserve(heads.size());
  for (const auto& head : heads) {
    auto shard = head(head_input);
    if (config_.logit_scale) shard.mul_(*config_.logit_scale);
    // Gather in the LM-head output dtype, then cast the full logits to FP32.
    // Casting before the collective doubles BF16 communication.
    shards.push_back(shard);
  }
  auto logits = config_.enable_dp_lm_head ? _gather_attn_tp_logits(shards.front()) :
      gather ? gather(shards) : shards.front();
  if (dp_rows) {
    auto local = at::empty({hidden.size(0), logits.size(1)}, logits.options());
    dp_scatter(local, logits, *dp_rows, dp_attention_->config, kernels_);
    logits = std::move(local);
  }
  if (logits.size(1) < config_.vocab_size)
    throw std::invalid_argument("LogitsProcessor: gathered vocabulary is too small");
  if (logits.size(1) > config_.vocab_size)
    logits = logits.narrow(1, 0, config_.vocab_size);
  // logits_processor.py: the FP32 result goes to next_token_logits_buffer when
  // its shape matches, else to a fresh tensor.
  const at::Tensor* buffer = metadata && metadata->next_token_logits_buffer.defined()
      ? &metadata->next_token_logits_buffer : nullptr;
  if (buffer && (buffer->sizes() != logits.sizes() || buffer->scalar_type() != at::kFloat ||
                 buffer->device() != logits.device() || !buffer->is_contiguous()))
    buffer = nullptr;
  // The reusable gather buffer is consumed by a strided cast kernel.
  // Narrowing vocabulary must not add a materializing copy.
  if (!copy_logits && kernels_ && logits.is_cuda() && logits.dim()==2 && logits.stride(1)==1 &&
      (logits.scalar_type()==at::kBFloat16 || logits.scalar_type()==at::kHalf)) {
    auto output=buffer?*buffer:at::empty(logits.sizes(),logits.options().dtype(at::kFloat));
    const bool flat=logits.is_contiguous();
    const auto cols=flat?logits.numel():logits.size(1), rows=flat?1:logits.size(0);
    const auto cap=config_.final_logit_softcapping;
    const bool softcap=cap && *cap>0;
    TritonLaunchArgs args;
    args.pointer(logits);
    if(softcap)args.float32(static_cast<float>(*cap));else args.none();
    args.integer(cols).integer(flat?cols:logits.stride(0)).constexpr_int(1024)
        .pointer(output).integer(cols).constexpr_bool(true).constexpr_bool(softcap);
    if(logits.numel())kernels_->launch_triton("softcap_inplace_logits_kernel",args,
        "{'debug': False, 'instrumentation_mode': ''}",
        {static_cast<std::uint32_t>((cols+1023)/1024),static_cast<std::uint32_t>(rows),1},
        reinterpret_cast<CUstream>(c10::cuda::getCurrentCUDAStream(logits.get_device()).stream()));
    return output;
  }
  if (copy_logits) logits = copy_logits(logits);
  else if (buffer) logits = buffer->copy_(logits);
  else logits = logits.to(at::kFloat);
  if (config_.final_logit_softcapping && *config_.final_logit_softcapping > 0) {
    const auto cap = *config_.final_logit_softcapping;
    if (logits.is_cuda()) {
      if (!kernels_) throw std::invalid_argument("LogitsProcessor: CUDA softcap requires PackageKernels");
      // Vocabulary trimming can leave strided FP32 rows. Flatten only
      // contiguous tensors; otherwise launch one grid row per token and
      // preserve the actual stride (as the cast path above does).
      const bool flat = logits.is_contiguous();
      if (!flat && (logits.dim() != 2 || logits.stride(1) != 1))
        throw std::invalid_argument("LogitsProcessor: softcap requires contiguous columns");
      const auto cols = flat ? logits.numel() : logits.size(1);
      const auto rows = flat ? 1 : logits.size(0);
      TritonLaunchArgs args;
      args.pointer(logits).float32(static_cast<float>(cap)).integer(cols)
          .integer(flat ? cols : logits.stride(0)).constexpr_int(1024).none().integer(0)
          .constexpr_bool(false).constexpr_bool(true);
      if (logits.numel()) kernels_->launch_triton("softcap_inplace_logits_kernel", args,
          "{'debug': False, 'instrumentation_mode': ''}",
          {static_cast<std::uint32_t>((cols + 1023) / 1024), static_cast<std::uint32_t>(rows), 1},
          reinterpret_cast<CUstream>(c10::cuda::getCurrentCUDAStream(logits.device().index()).stream()));
    } else logits = cap * at::tanh(logits / cap);
  }
  return logits;
}

at::Tensor LogitsProcessor::_get_pruned_states(const at::Tensor& hidden,
                                               const LogitsMetadata& m) const {
  // Input-logprob pruning is owned by the existing InputLogprobProcessor;
  // forward wraps it so the chunk schedule and index construction stay shared.
  if (m.select_index.defined()) return hidden.index_select(0, m.select_index).contiguous();
  if (m.forward_mode == ForwardMode::EXTEND) {
    if (!m.extend_seq_lens.defined()) throw std::invalid_argument("LogitsProcessor: missing extend lengths");
    return hidden.index_select(0, m.extend_seq_lens.cumsum(0).to(at::kLong) - 1).contiguous();
  }
  return hidden;
}

LogitsProcessorOutput LogitsProcessor::forward(const at::Tensor& hidden,
    const LogitsMetadata& m, const LMHeads& heads, const Gather& gather,
    const AuxHiddenStates& aux) const {
  if (m.global_num_tokens_for_logprob_gpu.defined() && !dp_attention_)
    throw std::invalid_argument("LogitsProcessor: DP metadata requires worker-owned groups");
  if (m.forward_mode != ForwardMode::EXTEND && m.forward_mode != ForwardMode::DECODE &&
      m.forward_mode != ForwardMode::IDLE && m.forward_mode != ForwardMode::TARGET_VERIFY &&
      m.forward_mode != ForwardMode::DRAFT_EXTEND_V2)
    throw std::invalid_argument("LogitsProcessor: unported forward mode (including dLLM)");
  if (m.capture_hidden_mode != CaptureHiddenMode::NULL_MODE &&
      m.capture_hidden_mode != CaptureHiddenMode::FULL)
    throw std::invalid_argument("LogitsProcessor: only native FULL hidden capture is ported");
  LogitsProcessorOutput out;
  if (m.capture_hidden_mode == CaptureHiddenMode::FULL)
    out.hidden_states = has_aux_hidden_states(aux) ? pack_aux_hidden_states(aux) : hidden;
  // The attention-local head has no logits collective with other DP shards.
  // This shard ran padded prefill rows for the shared MLP but has no request.
  if (config_.enable_dp_lm_head && m.padded_idle_prefill) {
    out.next_token_logits = at::empty({0, config_.vocab_size}, hidden.options().dtype(at::kFloat));
    return out;
  }
  if (m.extend_return_logprob) {
    if (m.forward_mode != ForwardMode::EXTEND || m.select_index.defined())
      throw std::invalid_argument("LogitsProcessor: input logprobs require ordinary EXTEND");
    auto computed = input_logprob_processor_.forward(hidden, m.input_logprob_rows,
        [&](const at::Tensor& rows) { return _get_logits(rows, heads, gather, {}, &m); },
        gather_dp_hidden_states());
    out.next_token_logits = computed.sampled_logits;
    out.input_token_logprobs = std::move(computed.token_logprobs);
    out.input_top_logprobs = std::move(computed.top_logprobs);
  } else {
    auto rows = _get_pruned_states(hidden, m);
    out.next_token_logits = _get_logits(rows, heads, gather, {}, &m);
  }
  return out;
}

std::shared_ptr<MultimemAllGatherer> make_logits_gatherer(
    std::shared_ptr<NcclGroup> group, const PackageKernels& kernels,
    std::int64_t max_running_requests, std::int64_t speculative_num_draft_tokens,
    std::int64_t speculative_eagle_topk, bool use_attn_tp_group) {
  // Only a TP all-gather outside the attention TP group uses the gatherer.
  if (use_attn_tp_group || !group || !group->process_rank_mode() || group->world_size() <= 1)
    return nullptr;
  return std::make_shared<MultimemAllGatherer>(
      std::move(group), kernels,
      multimem_all_gather_recommended_max_tokens(max_running_requests,
                                                 speculative_num_draft_tokens,
                                                 speculative_eagle_topk, 0, 0,
                                                 /*include_prefill=*/false, /*floor=*/128),
      /*enabled=*/true, /*skip_entry_sync=*/true);
}
} // namespace qvac_grid
