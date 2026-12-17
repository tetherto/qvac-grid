#pragma once
#include "qvac_grid/models/qwen4_exp/qwen4_exp_weight_loader.h"

#include <ATen/ATen.h>

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "qvac_grid/distributed/nccl_group.h"
#include "qvac_grid/models/qwen4_exp/qwen_gated_delta.h"
#include "qvac_grid/model_loader/torch_checkpoint.h"

namespace qvac_grid {

// Owns every TP shard of one Qwen4Exp GatedDeltaNet layer in a single C++
// process. Each rank uses the packaged causal-convolution and recurrent
// kernels; NCCL combines the row-parallel output projection.
class QwenTensorParallelGatedDelta final {
public:
  QwenTensorParallelGatedDelta(
      TorchCheckpoint &checkpoint, GatedDeltaConfig config, std::string prefix,
      std::string common_ops_path, std::vector<int> devices,
      std::int64_t state_slots, std::shared_ptr<NcclGroup> group = nullptr,
      bool capture_collective_reference = false,
      std::vector<std::shared_ptr<MambaStatePool>> state_pools = {},
      bool defer_memory_pools = false,
      LinearAttnBackendOptions linear_attention = {}, QwenWeightRegistries *weights = nullptr);

  void bind_state_pools(
      std::span<const std::shared_ptr<MambaStatePool>> state_pools);

  [[nodiscard]] std::vector<at::Tensor> forward_breakable_prefill(
      const std::vector<at::Tensor> &hidden,
      const std::vector<at::Tensor> &positions, const QwenPrefillBatch &batch);
  void reset_state();
  void prepare_sequence(bool has_prefix, std::int64_t state_slot = -1);

  [[nodiscard]] at::Tensor forward_decode(const at::Tensor &hidden_states,
                                          const at::Tensor &state_indices);

  // Rank-resident decode path. Inputs and recurrent-state indices stay on
  // their owning devices, as with per-rank model runners.
  [[nodiscard]] std::vector<at::Tensor>
  forward_decode_ranks(const std::vector<at::Tensor> &hidden_states,
                       const std::vector<at::Tensor> &state_indices);

  [[nodiscard]] at::Tensor forward_prefill(const at::Tensor &hidden_states,
                                           const at::Tensor &state_indices,
                                           std::int64_t state_slot = -1);

  [[nodiscard]] std::vector<at::Tensor>
  forward_prefill_ranks(const std::vector<at::Tensor> &hidden_states,
                        const std::vector<at::Tensor> &state_indices,
                        std::int64_t state_slot = -1,
                        const std::vector<GatedDeltaExtendTrack> *tracks = nullptr);

  void prepare_graph_prefill(std::int64_t tokens, std::int64_t max_requests = 1);
  [[nodiscard]] std::vector<at::Tensor> forward_prefill_graph_ranks(
      const std::vector<at::Tensor> &hidden_states,
      const std::vector<at::Tensor> &state_indices);

  [[nodiscard]] std::vector<at::Tensor>
  forward_prefill_packed_ranks(const std::vector<at::Tensor> &hidden_states,
                               const std::vector<at::Tensor> &state_indices,
                               const std::vector<std::int32_t> &start_locs,
                               const std::vector<std::int32_t> &sequence_lens,
                               const std::vector<std::int64_t> &state_slots,
                               const std::vector<GatedDeltaExtendTrack> *tracks = nullptr);
  // The chunk-state source every rank's extend tracking uses.
  [[nodiscard]] ChunkStateLayout chunk_state_layout() const;

  [[nodiscard]] const at::Tensor &pre_collective_reference() const;

private:
  std::vector<int> devices_;
  std::shared_ptr<NcclGroup> group_;
  std::int64_t hidden_size_;
  std::vector<std::unique_ptr<QwenGatedDeltaDecode>> ranks_;
  bool capture_collective_reference_;
  at::Tensor pre_collective_reference_;
};

} // namespace qvac_grid
