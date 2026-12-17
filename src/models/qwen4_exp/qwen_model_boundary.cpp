#include "qvac_grid/distributed/multimem_all_gather.h"
#include "qvac_grid/models/qwen4_exp/qwen_model_boundary.h"

#include <c10/cuda/CUDAGuard.h>

#include "qvac_grid/model_executor/forward_batch.h"
#include "qvac_grid/layers/logits_processor.h"
#include "qvac_grid/models/qwen4_exp/qwen_dp_rows.h"
#include "qvac_grid/models/qwen4_exp/qwen_package_kernels.h"


#include <stdexcept>
#include <utility>
#include <vector>

namespace qvac_grid {
QwenModelBoundary::QwenModelBoundary(TorchCheckpoint &checkpoint,
                                     const QwenModelConfig &config,
                                     std::vector<int> devices,
                                     std::shared_ptr<NcclGroup> group,
                                     QwenWeightRegistries *weights,
                                     std::shared_ptr<NcclGroup> embedding_group,
                                     std::shared_ptr<NcclGroup> head_group)
    : devices_(std::move(devices)), hidden_size_(config.hidden_size),
      branches_(config.hc_count), vocab_size_(config.vocab_size),
      group_(std::move(group)),
      embedding_group_(embedding_group ? std::move(embedding_group) : group_),
      head_group_(head_group ? std::move(head_group) : group_) {
  if (!group_ || group_->world_size() <= 0 || devices_.empty() ||
      vocab_size_ % group_->world_size() != 0) {
    throw std::runtime_error("invalid Qwen4Exp model-boundary configuration");
  }
  for (const auto *partition : {embedding_group_.get(), head_group_.get()})
    if (partition != group_.get() &&
        (devices_.size() != 1 || partition->devices() != group_->devices() ||
         group_->world_size() % partition->world_size() != 0))
      throw std::runtime_error("Qwen4Exp vocabulary partitions must divide one process-rank TP group");
  const TensorInfo embedding_info = checkpoint.tensor_info(
      "model.language_model.embed_tokens.weight");
  if (embedding_info.shape !=
      std::vector<std::int64_t>{vocab_size_, hidden_size_} ||
      embedding_info.dtype != "BF16") {
    throw std::runtime_error("invalid Qwen4Exp embedding checkpoint layout");
  }
  const TensorInfo head_info = checkpoint.tensor_info("lm_head.weight");
  if (head_info.shape != std::vector<std::int64_t>{vocab_size_, hidden_size_} ||
      head_info.dtype != "BF16") {
    throw std::runtime_error("invalid Qwen4Exp LM-head checkpoint layout");
  }
  // A partition's rank: the process rank in its group, or the local rank in
  // the legacy single-process layout (one group spanning every device).
  const auto partition = [&](const NcclGroup &owner, std::size_t rank) {
    return LinearParallelGroup{
        static_cast<std::int64_t>(owner.process_rank_mode() ? owner.rank() : rank),
        owner.world_size()};
  };
  for (std::size_t rank = 0; rank < devices_.size(); ++rank) {
    const at::Device device(at::kCUDA, devices_[rank]);
    const c10::cuda::CUDAGuard guard(device);
    const auto* kernels = &qwen_package_kernels(devices_[rank]);
    VocabParallelOptions options{.prefix = "model.language_model.embed_tokens",
        .device = device,
        .tp_group = partition(*embedding_group_, rank),
        .kernels = kernels};
    auto embedding = std::make_unique<VocabParallelEmbedding>(vocab_size_, hidden_size_, options);
    auto *registry = qwen_weight_registry(weights, devices_[rank]);
    if (registry)
      registry->add(*embedding, options.prefix);
    else {
      embedding->weight_loader(
          embedding->param("weight"),
          checkpoint.view("model.language_model.embed_tokens.weight"), {});
      embedding->process_weights_after_loading();
    }
    embeddings_.push_back(std::move(embedding));
    options.prefix = "lm_head";
    options.tp_group = partition(*head_group_, rank);
    auto head = std::make_unique<ParallelLMHead>(vocab_size_, hidden_size_, options);
    if (registry)
      registry->add(*head, options.prefix);
    else {
      head->weight_loader(head->param("weight"),
                          checkpoint.view("lm_head.weight"), {});
      head->process_weights_after_loading();
    }
    lm_heads_.push_back(std::move(head));
  }
  mixer_ = std::make_unique<QwenHyperConnection>(
      checkpoint, "model.language_model.hyper_connection_mixer.",
      at::Device(at::kCUDA, devices_.front()), false, branches_, hidden_size_,
      config.hc_lowrank, config.rms_norm_eps, true,
      qwen_weight_registry(weights, devices_.front()));
}

const VocabParallelEmbedding &QwenModelBoundary::input_embeddings() const {
  if (embeddings_.size() != 1)
    throw std::logic_error("Qwen4Exp input embeddings are exposed per process-rank only");
  return *embeddings_.front();
}

const ParallelLMHead &QwenModelBoundary::lm_head() const {
  if (lm_heads_.size() != 1)
    throw std::logic_error("Qwen4Exp lm_head is exposed per process-rank only");
  return *lm_heads_.front();
}

at::Tensor QwenModelBoundary::embed(const at::Tensor &token_ids) const {
  return embed_base(token_ids).repeat({1, branches_});
}

at::Tensor QwenModelBoundary::embed_base(const at::Tensor &token_ids) const {
  if (token_ids.scalar_type() != at::kLong || !token_ids.device().is_cuda() ||
      token_ids.device().index() != devices_.front()) {
    throw std::invalid_argument("token IDs must be CUDA int64 on rank 0");
  }
  std::vector<at::Tensor> embeddings;
  embeddings.reserve(devices_.size());
  for (std::size_t rank = 0; rank < devices_.size(); ++rank) {
    const at::Device device(at::kCUDA, devices_[rank]);
    const c10::cuda::CUDAGuard guard(device);
    embeddings.push_back(embeddings_[rank]->forward(token_ids.flatten().to(device).contiguous()));
  }
  embedding_group_->all_reduce_sum(embeddings);
  return embeddings.front();
}

at::Tensor
QwenModelBoundary::final_hidden(const at::Tensor &branch_states) const {
  return mixer_->mix(branch_states).mixed;
}

at::Tensor QwenModelBoundary::logits(const at::Tensor &branch_states) const {
  return head_logits(final_hidden(branch_states));
}

at::Tensor QwenModelBoundary::prefill_logits(
    const at::Tensor &branch_states, const at::Tensor &extend_seq_lens) const {
  // Do not prune before the model-level mixer: its compiled GEMMs can
  // change rounding with row count, even in deterministic inference.
  const at::Tensor hidden = final_hidden(branch_states);
  LogitsProcessor processor({.vocab_size = vocab_size_});
  const at::Tensor selected = extend_seq_lens.defined()
      ? processor._get_pruned_states(hidden, LogitsMetadata{
            .forward_mode = ForwardMode::EXTEND,
            .extend_seq_lens = extend_seq_lens})
      : hidden.narrow(0, hidden.size(0) - 1, 1);
  return head_logits(selected);
}

at::Tensor QwenModelBoundary::head_logits(const at::Tensor &hidden) const {
  if (hidden.dim() != 2 || hidden.size(1) != hidden_size_) {
    throw std::invalid_argument("invalid Qwen LM-head input");
  }
  LogitsProcessor processor({.vocab_size = vocab_size_});
  LogitsProcessor::LMHeads heads;
  for (std::size_t rank = 0; rank < devices_.size(); ++rank) {
    heads.emplace_back([&, rank](const at::Tensor& rows) {
      const at::Device device(at::kCUDA, devices_[rank]);
      const c10::cuda::CUDAGuard guard(device);
      return lm_heads_[rank]->logits(rows.to(device));
    });
  }
  return processor._get_logits(hidden, heads, [&](const std::vector<at::Tensor>& shards) {
    if (group_->process_rank_mode())
      return logits_gatherer_ ? (*logits_gatherer_)(shards.front())
                              : group_->all_gather(shards.front());
    std::vector<at::Tensor> gathered;
    for (const auto& shard : shards) gathered.push_back(shard.to(hidden.device()));
    return at::cat(gathered, -1);
  });
}

at::Tensor
QwenModelBoundary::greedy_tokens(const at::Tensor &branch_states) const {
  return std::get<1>(logits(branch_states).max(-1));
}

at::Tensor QwenModelBoundary::dp_logits(const at::Tensor &branch_states,
                                        const QwenDpRows &dp,
                                        const at::Tensor &extend_seq_lens) const {
  // Do not prune before the model-level mixer (prefill_logits).
  const at::Tensor hidden = branch_states.size(0) > 0
      ? final_hidden(branch_states)
      : at::empty({0, hidden_size_}, branch_states.options());
  return dp_head_logits(hidden, dp, extend_seq_lens);
}

at::Tensor QwenModelBoundary::dp_head_logits(const at::Tensor &mixed, const QwenDpRows &dp,
                                             const at::Tensor &extend_seq_lens) const {
  if (devices_.size() != 1)
    throw std::logic_error("Qwen4Exp DP logits require one process-rank device");
  if (mixed.dim() != 2 || mixed.size(1) != hidden_size_)
    throw std::invalid_argument("invalid Qwen DP LM-head input");
  const bool attention_head = head_group_ != group_;
  const auto &workers = dp.dp();
  LogitsProcessor processor(
      {.vocab_size = vocab_size_, .enable_dp_attention = true,
       .enable_dp_lm_head = attention_head},
      &qwen_package_kernels(devices_.front()), 2048,
      DpAttentionLogitsContext{workers.config, workers.tp, workers.attn_tp});
  // The logits rows' counts (LogitsMetadata.global_num_tokens_for_logprob):
  // its own DP layout, independent of the attention rows' MLP padding.
  const ForwardBatch &batch = dp.batch();
  LogitsMetadata metadata;
  metadata.forward_mode = extend_seq_lens.defined() ? ForwardMode::EXTEND : ForwardMode::DECODE;
  metadata.extend_seq_lens = extend_seq_lens;
  metadata.global_num_tokens_for_logprob_cpu = batch.global_num_tokens_for_logprob_cpu;
  metadata.global_num_tokens_for_logprob_gpu = batch.global_num_tokens_for_logprob_gpu;
  metadata.global_dp_buffer_len = batch.global_dp_buffer_len;
  const at::Tensor hidden = processor._get_pruned_states(mixed, metadata);
  const LogitsProcessor::LMHeads heads{[&](const at::Tensor &rows) {
    const c10::cuda::CUDAGuard guard(at::Device(at::kCUDA, devices_.front()));
    return lm_heads_.front()->logits(rows);
  }};
  return processor._get_logits(hidden, heads, attention_head ? LogitsProcessor::Gather{}
      : LogitsProcessor::Gather([&](const std::vector<at::Tensor> &shards) {
          return logits_gatherer_ ? (*logits_gatherer_)(shards.front())
                                  : group_->all_gather(shards.front());
        }), {}, &metadata);
}

void QwenModelBoundary::dp_logits_idle(const QwenDpRows &dp) const {
  (void)dp_logits(at::empty({0, branches_ * hidden_size_},
                            at::TensorOptions().device(at::kCUDA, devices_.front())
                                .dtype(at::kBFloat16)),
                  dp);
}

} // namespace qvac_grid
