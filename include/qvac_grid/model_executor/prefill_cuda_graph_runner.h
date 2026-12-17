#pragma once

#include "qvac_grid/model_executor/breakable_cuda_graph.h"
#include "qvac_grid/layers/dp_attention.h"
#include <cstdint>
#include <limits>
#include <optional>
#include <vector>

namespace qvac_grid {

struct ForwardBatch;

// Model/backend boundary for breakable prefill. The adapter prepares attention
// metadata and runs the model's captured segments with eager attention bridges.
// Segment capture/replay uses PiecewiseCudaGraph and MultiDeviceCudaGraph.
class PrefillCudaGraphModel {
 public:
  virtual ~PrefillCudaGraphModel() = default;
  virtual void capture_prefill_shape(std::int64_t padded_tokens,
                                    std::int64_t live_tokens) = 0;
  virtual void finish_prefill_capture() = 0;
};

// Arguments of the local prefill replay check. Built from a ForwardBatch at
// forward time and from a ScheduleBatch for the DP vote.
// `input_embeds`: the forward replaces token lookup with embeddings
// (including native multimodal merges); `packed_prefill`: every row is a
// prefill row (the breakable adapters' MIXED contract).
struct PrefillReplayQuery {
  std::int64_t batch_size = 0;
  std::optional<std::int64_t> num_tokens;
  bool input_embeds = false;
  bool replace_embeds = false;
  bool is_target_verify = false;
  bool is_mixed = false;
  bool packed_prefill = true;
};

// The token buckets with every size-class boundary up to the largest bucket
// added (sorted, unique). A boundary is the last token count of a class over
// which the model's kernels keep one configuration (a split-K count, a tile,
// a fused path). Kernels that pick their configuration from the token count
// compute a padded bucket's live rows differently from the eager forward of
// those rows when the bucket lies in another class; with every boundary
// captured, the smallest bucket at or above a live count stays in its class.
[[nodiscard]] std::vector<std::int64_t> merge_prefill_size_class_boundaries(
    std::vector<std::int64_t> buckets, const std::vector<std::int64_t>& boundaries);
// Bucket choice: the smallest bucket at or above num_tokens, or zero (eager)
// when there is none or it pads more than 2x.
// A bucket above padded_replay_limit replays only token counts that fill it
// exactly (prefill_padded_replay_limit).
[[nodiscard]] std::int64_t select_prefill_graph_bucket(
    const std::vector<std::int64_t>& buckets, std::int64_t num_tokens,
    std::int64_t padded_replay_limit = std::numeric_limits<std::int64_t>::max());
// The largest token count a padded bucket may serve when the captured
// forward all-reduces rows of row_bytes each on a group whose reductions are
// size-invariant up to size_invariant_bytes (NcclGroup::
// size_invariant_all_reduce_bytes): above it the eager forward of the live
// rows and the bucket's replay reduce buffers of different sizes, which NCCL
// partitions differently, so only an exactly filled bucket matches the eager
// result.
[[nodiscard]] std::int64_t prefill_padded_replay_limit(std::int64_t size_invariant_bytes,
                                                       std::int64_t row_bytes);

// Token-bucket selection and startup lifecycle of the breakable prefill CUDA
// graph backend. Model-specific dummy inputs and attention buffers stay in
// the adapter, never in this shared component.
class PrefillCudaGraphRunner final {
 public:
  // max_batch_size: the backend's prefill_cuda_graph_max_batch_size for
  // captured attention metadata.
  PrefillCudaGraphRunner(std::vector<std::int64_t> token_buckets,
                        std::vector<int> devices,
                        std::int64_t max_capture_tokens,
                        bool supports_input_embeds = false,
                        std::optional<DpAttentionConfig> dp_attention = std::nullopt,
                        std::optional<std::int64_t> max_batch_size = std::nullopt);

  void configure_breakable(c10::MempoolId_t pool = {0, 0},
                           std::function<void()> capture_barrier = {},
                           std::shared_ptr<HiCacheGraphEvents> hicache_events = {},
                           const LayerTransferBinding* hicache_pool = nullptr);
  BreakableCudaGraph::Tensors run_breakable(
      const BreakableCudaGraph::Tensors&, const BreakableCudaGraph::Work&,
      const std::function<void(const std::function<void()>&)>& capture_context = {});
  [[nodiscard]] std::uint64_t breakable_replays() const noexcept;
  // prefill_padded_replay_limit for the captured forward; set before capture.
  void set_padded_replay_limit(std::int64_t tokens);
  [[nodiscard]] std::int64_t padded_replay_limit() const noexcept {
    return padded_replay_limit_;
  }

  void capture(PrefillCudaGraphModel& model);
  // The adapter owns its static batch; the shared runner supplies the worker's
  // rank geometry before capturing model work.
  void prepare_capture_batch(ForwardBatch&, std::int64_t padded_tokens) const;
  [[nodiscard]] bool can_run_graph(const ForwardBatch& batch) const;
  // Rank-local eligibility shared by can_run_graph and the scheduler's DP
  // prefill vote, so every DP rank reaches the same replay/eager decision.
  // Breakable capture keeps the logits/logprob tail eager, so logprobs and
  // hidden-state capture never disqualify replay.
  [[nodiscard]] bool can_replay_locally(const PrefillReplayQuery& query) const;
  // Zero means the existing eager path: no bucket, or >2x padding waste.
  // Using an enabled runner before successful startup capture is an error.
  [[nodiscard]] std::int64_t padded_num_tokens(std::int64_t num_tokens) const;
  [[nodiscard]] const std::vector<std::int64_t>& captured_num_tokens() const {
    return captured_;
  }
  [[nodiscard]] bool ready() const noexcept { return ready_; }

 private:
  std::vector<std::int64_t> buckets_;
  std::vector<int> devices_;
  std::int64_t max_capture_tokens_;
  std::int64_t padded_replay_limit_ = std::numeric_limits<std::int64_t>::max();
  std::vector<std::int64_t> captured_;
  bool started_ = false;
  bool ready_ = false;
  bool capturing_ = false;
  bool supports_input_embeds_ = false;
  std::optional<DpAttentionConfig> dp_attention_;
  std::optional<std::int64_t> max_batch_size_;
  std::unique_ptr<BreakableCudaGraph> breakable_;
};

}  // namespace qvac_grid
