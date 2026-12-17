#pragma once
#include "qvac_grid/models/qwen4_exp/qwen4_exp_weight_loader.h"

#include <ATen/ATen.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "qvac_grid/distributed/nccl_group.h"
#include "qvac_grid/models/qwen4_exp/qwen_hyperconnection.h"
#include "qvac_grid/models/qwen4_exp/qwen_model_config.h"
#include "qvac_grid/model_loader/torch_checkpoint.h"
#include "qvac_grid/layers/vocab_parallel_embedding.h"

namespace qvac_grid {

class MultimemAllGatherer;
class PackageKernels;
class QwenDpRows;
struct ForwardBatch;

// Text-model entry/exit boundary for Qwen4Exp. The token embedding and untied
// LM head are vocabulary-sharded over all TP ranks, and the model-level
// hyperconnection mixer replaces a conventional final norm. Under attention
// DP the embedding partitions over attention TP and the LM head over TP, or
// over attention TP with --enable-dp-lm-head.
class QwenModelBoundary final {
public:
  QwenModelBoundary(TorchCheckpoint &checkpoint, const QwenModelConfig &config,
                    std::vector<int> devices, std::shared_ptr<NcclGroup> group,
                    QwenWeightRegistries *weights = nullptr,
                    std::shared_ptr<NcclGroup> embedding_group = nullptr,
                    std::shared_ptr<NcclGroup> head_group = nullptr);

  [[nodiscard]] at::Tensor embed(const at::Tensor &token_ids) const;
  [[nodiscard]] at::Tensor embed_base(const at::Tensor &token_ids) const;
  [[nodiscard]] at::Tensor final_hidden(const at::Tensor &branch_states) const;
  // The mixer final_hidden() runs, for QwenHyperConnection::set_next_mix.
  [[nodiscard]] const QwenHyperConnection* final_mixer() const noexcept {
    return mixer_.get();
  }
  [[nodiscard]] at::Tensor head_logits(const at::Tensor &hidden_states) const;
  [[nodiscard]] at::Tensor logits(const at::Tensor &branch_states) const;
  // Every prompt row is mixed before the sampling rows are selected from device
  // extend lengths. Undefined lengths select the final row for an unpacked
  // single-request forward.
  [[nodiscard]] at::Tensor prefill_logits(
      const at::Tensor &branch_states,
      const at::Tensor &extend_seq_lens = at::Tensor()) const;
  [[nodiscard]] at::Tensor greedy_tokens(const at::Tensor &branch_states) const;
  // Logits under attention DP: this shard's logits rows of `branch_states`
  // (every row; with `extend_seq_lens`, each request's last), their hidden
  // states gathered over attention DP for the TP LM head and the vocabulary
  // gather, then returned to this shard (the forward's
  // global_num_tokens_for_logprob counts).
  [[nodiscard]] at::Tensor dp_logits(const at::Tensor &branch_states,
                                     const QwenDpRows &dp,
                                     const at::Tensor &extend_seq_lens = at::Tensor()) const;
  // dp_logits of rows the caller already mixed (the MTP draft's own output
  // layer): the LM head and its DP exchange only.
  [[nodiscard]] at::Tensor dp_head_logits(const at::Tensor &mixed, const QwenDpRows &dp,
                                          const at::Tensor &extend_seq_lens = at::Tensor()) const;
  // The same exchange for an empty attention-DP shard (no local rows).
  void dp_logits_idle(const QwenDpRows &dp) const;
  // The logits gatherer (make_logits_gatherer) for the process-rank LM-head
  // gather; null gathers with NCCL.
  void set_logits_gatherer(std::shared_ptr<MultimemAllGatherer> gatherer) {
    logits_gatherer_ = std::move(gatherer);
  }
  // The input embeddings / LM head of this rank (process-per-rank TP).
  [[nodiscard]] const VocabParallelEmbedding &input_embeddings() const;
  [[nodiscard]] const ParallelLMHead &lm_head() const;

private:
  std::vector<int> devices_;
  std::int64_t hidden_size_;
  std::int64_t branches_;
  std::int64_t vocab_size_;
  std::shared_ptr<NcclGroup> group_;
  // The groups the embedding and LM head partition their vocabulary over.
  std::shared_ptr<NcclGroup> embedding_group_, head_group_;
  std::shared_ptr<MultimemAllGatherer> logits_gatherer_;
  std::vector<std::unique_ptr<VocabParallelEmbedding>> embeddings_;
  std::unique_ptr<QwenHyperConnection> mixer_;
  std::vector<std::unique_ptr<ParallelLMHead>> lm_heads_;
};

} // namespace qvac_grid
