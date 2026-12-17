#pragma once
#include "qvac_grid/models/qwen4_exp/qwen_model_config.h"
#include "qvac_grid/models/qwen4_exp/qwen4_exp_weight_loader.h"

#include <ATen/ATen.h>

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "qvac_grid/distributed/nccl_group.h"
#include "qvac_grid/mem_cache/paged_attention_kv_pool.h"
#include "qvac_grid/models/qwen4_exp/qwen_qsa_attention_decode.h"
#include "qvac_grid/model_loader/torch_checkpoint.h"

namespace qvac_grid {

struct QwenTpQsaOutput {
  at::Tensor output;
  bool selections_consistent;
};

struct QwenTpQsaRanksOutput {
  std::vector<at::Tensor> outputs;
  bool selections_consistent;
};

// Tensor-parallel QSA attention. Each rank owns its configured query heads,
// KV heads, row-parallel output shard and local KV state;
// NCCL sums the output projections.
class QwenTensorParallelQsaAttention final {
public:
  QwenTensorParallelQsaAttention(
      TorchCheckpoint &checkpoint, const QwenModelConfig &config, std::string prefix,
      std::string qsa_aot_module, std::vector<int> devices,
      std::int64_t state_slots, std::int64_t max_sequence_length,
      std::shared_ptr<NcclGroup> group = nullptr,
      bool capture_collective_reference = false,
      std::string flash_attention_ops = {},
      std::vector<std::shared_ptr<PagedAttentionKvPool>> kv_pools = {},
      bool defer_memory_pools = false, std::int64_t layer_id = 0,
      QwenWeightRegistries *weights = nullptr, std::int64_t verify_width = 1);

  void register_kv_pools(
      std::span<const std::shared_ptr<PagedAttentionKvPool>> kv_pools);
  void bind_kv_pool_storage();

  [[nodiscard]] std::vector<at::Tensor> forward_breakable_prefill(
      const std::vector<at::Tensor> &hidden,
      const std::vector<at::Tensor> &positions, const QwenPrefillBatch &batch);
  void release_prefill_bridges();
  void reset_state();
  void prepare_sequence(std::int64_t state_slot, std::int64_t prefix_length);
  void seed_prefix(const at::Tensor &hidden_states, const at::Tensor &positions,
                   std::int64_t state_slot);
  [[nodiscard]] at::Tensor forward_prefill(const at::Tensor &hidden_states,
                                           const at::Tensor &positions,
                                           std::int64_t state_slot);
  [[nodiscard]] std::vector<at::Tensor>
  forward_prefill_ranks(const std::vector<at::Tensor> &hidden_states,
                        const std::vector<at::Tensor> &positions,
                        std::int64_t state_slot);
  [[nodiscard]] std::vector<at::Tensor>
  forward_prefill_packed_ranks(const std::vector<at::Tensor> &hidden_states,
                               const std::vector<at::Tensor> &positions,
                               const std::vector<std::int32_t> &start_locs,
                               const std::vector<std::int32_t> &sequence_lens,
                               const std::vector<std::int64_t> &state_slots,
                               std::int64_t num_prefill_sequences = -1);
  [[nodiscard]] QwenTpQsaOutput forward(const at::Tensor &hidden_states,
                                        const at::Tensor &positions,
                                        const at::Tensor &state_indices);
  [[nodiscard]] QwenTpQsaRanksOutput forward_ranks(
      const std::vector<at::Tensor> &hidden_states,
      const std::vector<at::Tensor> &positions,
      const std::vector<at::Tensor> &state_indices,
      const std::vector<QwenQsaDecodeGraphMetadata> *graph_metadata = nullptr,
      const std::vector<at::Tensor> *reused_selected_tokens = nullptr,
      ForwardMode forward_mode = ForwardMode::DECODE);
  [[nodiscard]] std::vector<at::Tensor> last_selected_tokens() const;
  [[nodiscard]] const at::Tensor &pre_collective_reference() const;

private:
  std::int64_t hidden_size_;
  std::vector<int> devices_;
  std::shared_ptr<NcclGroup> group_;
  std::vector<std::unique_ptr<QwenQsaAttentionDecode>> ranks_;
  bool capture_collective_reference_;
  at::Tensor pre_collective_reference_;
};

} // namespace qvac_grid
