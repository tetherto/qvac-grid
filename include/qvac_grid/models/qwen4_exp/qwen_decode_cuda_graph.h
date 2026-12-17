#pragma once

#include "qvac_grid/model_executor/cuda_graph_init.h"

#include <ATen/ATen.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

#include "qvac_grid/model_executor/decode_cuda_graph_types.h"
#include "qvac_grid/model_executor/forward_batch.h"
#include "qvac_grid/speculative/speculative_model.h"

namespace qvac_grid {

class QwenExecutableModel;

// Compatibility names for the shared runner's identity and state.
using QwenDecodeGraphExecutionKind = DecodeGraphExecutionKind;
using QwenDecodeGraphKey = DecodeGraphKey;
using QwenDecodeGraphState = DecodeGraphState;

struct QwenDecodeGraphConfig {
  // Decode, draft and draft-extend buckets (request rows aligned).
  std::vector<std::int64_t> batch_sizes;
  std::int64_t speculative_verify_width = 1;
  // TARGET_VERIFY buckets (the capture batch sizes with captured_req_width =
  // the verify width): batch_sizes is their subset.
  std::vector<std::int64_t> verify_batch_sizes;

  bool operator==(const QwenDecodeGraphConfig &) const = default;
};

struct QwenTargetVerifyGraphOutput {
  at::Tensor logits;
  at::Tensor hidden_states;
  SpeculativeStepState step_state;
};

// One DFLASH TARGET_VERIFY bucket (`batch` requests x `width` tokens) for the
// shared decode graph runner: Qwen's verify staging, FULL captures as the
// bucket's hidden states.
[[nodiscard]] std::unique_ptr<CudaGraphModel>
make_qwen_uniform_verify_graph(QwenExecutableModel &model, std::int64_t batch,
                               std::int64_t width);

[[nodiscard]] QwenDecodeGraphConfig
make_qwen_decode_graph_config(std::size_t max_running_requests,
                              std::string_view configured_batch_sizes = {},
                              std::int64_t speculative_verify_width = 1,
                              // Buckets are multiples of this (attention TP
                              // under attention DP).
                              std::int64_t alignment = 1);

// The TARGET_VERIFY speculative-state rows of a request limit: the graph
// request capacity rounded up to `alignment` (attention TP under attention
// DP), so every captured verify, draft and extend bucket has its rows.
[[nodiscard]] std::int64_t
qwen_speculative_verify_rows(std::int64_t max_running_requests, std::int64_t alignment);

// Model adapter and speculative graph owner. Ordinary decode delegates
// ownership/capture/replay to shared CudaGraphRunner; speculative extraction
// remains separate. Sampling and penalties are outside this component.
class QwenDecodeCudaGraphRunner final {
public:
  QwenDecodeCudaGraphRunner(QwenExecutableModel &model_runner, at::Device device,
                            QwenDecodeGraphConfig config);
  ~QwenDecodeCudaGraphRunner();

  QwenDecodeCudaGraphRunner(const QwenDecodeCudaGraphRunner &) = delete;
  QwenDecodeCudaGraphRunner &
  operator=(const QwenDecodeCudaGraphRunner &) = delete;

  [[nodiscard]] QwenDecodeGraphState state() const;
  [[nodiscard]] at::Tensor execute(ForwardBatch &batch);
  // `bucket` (attention DP): the bucket every shard replays this round, the
  // padded largest raw request count; 0 pads the local count. Under DP an
  // idle shard replays the bucket on padding rows (replay_idle_*).
  [[nodiscard]] QwenTargetVerifyGraphOutput execute_target_verify(
      const at::Tensor &token_ids, const at::Tensor &positions,
      const at::Tensor &state_index, const at::Tensor &recurrent_state_index,
      std::int64_t bucket = 0);
  // The captured bucket of a DP round whose largest shard runs `requests`
  // requests; nullopt when no bucket holds it (every shard runs eagerly).
  [[nodiscard]] std::optional<std::int64_t>
  speculative_dp_bucket(std::int64_t requests, bool verify) const;
  void replay_idle_target_verify(std::int64_t bucket);
  void replay_idle_mtp_draft(std::int64_t bucket);
  void replay_idle_mtp_extend(std::int64_t bucket);
  // One overlapped plain decode step from device inputs: token ids (int64,
  // the previous step's tokens), positions (int64) and logical slots (int32),
  // [batch] each. Returns the [batch, vocab] logits.
  [[nodiscard]] at::Tensor execute_decode_step(const at::Tensor &token_ids,
                                               const at::Tensor &positions,
                                               const at::Tensor &logical_slots);
  // The ordinary decode buckets ModelRunner::init_cuda_graphs captures
  // before the worker reports Ready.
  [[nodiscard]] CudaGraphInit::Decode decode_graph_init();
  // Capture every configured MTP bucket from largest to smallest before the
  // worker reports Ready. This order lets smaller shapes reuse the graph pool
  // carved by the largest shape instead of growing it while requests are
  // already running.
  void capture_speculative_steps();
  // Largest batch a speculative graph replays (the largest configured CUDA
  // graph batch size); larger batches are split by the caller.
  [[nodiscard]] std::int64_t max_speculative_batch() const;
  [[nodiscard]] at::Tensor execute_mtp_draft(
      const at::Tensor &token_ids, const at::Tensor &positions,
      const at::Tensor &target_hidden_states, const at::Tensor &state_index,
      const SpeculativeStepState &seed_step_state,
      std::size_t num_draft_tokens, std::int64_t bucket = 0);
  [[nodiscard]] QwenTargetVerifyGraphOutput
  execute_mtp_extend(const at::Tensor &token_ids, const at::Tensor &positions,
                     const at::Tensor &target_hidden_states,
                     const at::Tensor &state_index,
                     const at::Tensor &select_index, std::int64_t bucket = 0);
  [[nodiscard]] std::size_t node_count(const QwenDecodeGraphKey &key) const;
  void invalidate();

private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

} // namespace qvac_grid
