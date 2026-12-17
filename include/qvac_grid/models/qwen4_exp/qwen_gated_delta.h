#pragma once
#include "qvac_grid/models/qwen4_exp/qwen4_exp_weight_loader.h"

#include "qvac_grid/layers/attention/gated_delta_net.h"

#include <ATen/ATen.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "qvac_grid/kernels/aot_ops.h"
#include "qvac_grid/kernels/autotune_table.h"
#include "qvac_grid/mem_cache/mamba_state_pool.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/model_loader/torch_checkpoint.h"

namespace qvac_grid {

struct QwenPrefillBatch;

// Tensor-parallel decode implementation of Qwen4Exp/Qwen3.5 GatedDeltaNet.
// Matrix operations use LibTorch; the Triton kernels (projection split, causal
// convolution, gating, recurrence, gated RMSNorm) launch through the Qwen4Exp
// kernel package (qwen_package_kernels), which compiles a missing
// specialization in its Triton sidecar process.
class QwenGatedDeltaDecode final {
public:
  QwenGatedDeltaDecode(TorchCheckpoint &checkpoint, GatedDeltaConfig config, std::string prefix,
                       std::string common_ops_path,
                       const at::Device &device,
                       std::int64_t tensor_parallel_rank,
                       std::int64_t tensor_parallel_size,
                       std::int64_t state_slots,
                       std::shared_ptr<MambaStatePool> state_pool = nullptr,
                       bool defer_state_pool = false,
                       LinearAttnBackendOptions linear_attention = {}, ModelWeights *weights = nullptr);

  void bind_state_pool(std::shared_ptr<MambaStatePool> state_pool);

  [[nodiscard]] at::Tensor forward_breakable_prefill(
      const at::Tensor &hidden, const QwenPrefillBatch &batch, std::size_t rank);

  void reset_state();
  void prepare_sequence(bool has_prefix, std::int64_t state_slot = -1);

  // Returns this TP rank's row-parallel contribution [batch, hidden_size]. The
  // caller performs the tensor-parallel all-reduce.
  [[nodiscard]] at::Tensor forward_decode(const at::Tensor &hidden_states,
                                          const at::Tensor &state_indices,
                                          bool use_layer_stages = true);

  // Processes one complete prompt sequence in a single batched call and
  // commits its convolution/recurrent state for subsequent decode tokens.
  // track: the prefix-cache checkpoints of this extend
  // (make_gated_delta_extend_track with chunk_state_layout()), or null.
  [[nodiscard]] at::Tensor forward_prefill(const at::Tensor &hidden_states,
                                           const at::Tensor &state_indices,
                                           std::int64_t state_slot = -1,
                                           const GatedDeltaExtendTrack *track = nullptr);

  // tokens: the graph's rows per request (4 prepares TARGET_VERIFY for up to
  // max_requests requests).
  void prepare_graph_prefill(std::int64_t tokens, std::int64_t max_requests = 1);
  [[nodiscard]] at::Tensor
  forward_prefill_graph(const at::Tensor &hidden_states,
                        const at::Tensor &state_indices);

  // Processes request-major packed prompt/chunk rows. state_indices contains
  // one device-resident recurrent-state slot per sequence; state_slots is its
  // host mirror used only for prefix-state bookkeeping (never read back from
  // the GPU). start_locs must describe dense, ordered packed rows.
  [[nodiscard]] at::Tensor
  forward_prefill_packed(const at::Tensor &hidden_states,
                         const at::Tensor &state_indices,
                         const std::vector<std::int32_t> &start_locs,
                         const std::vector<std::int32_t> &sequence_lens,
                         const std::vector<std::int64_t> &state_slots,
                         const GatedDeltaExtendTrack *track = nullptr);

  // Where an extend's tracked unaligned states come from: FlashInfer's
  // checkpoints, or the Triton chunk states (no FlashInfer prefill, as under
  // --enable-deterministic-inference).
  [[nodiscard]] ChunkStateLayout chunk_state_layout() const noexcept;

  [[nodiscard]] const at::Tensor &convolution_state() const;
  [[nodiscard]] const at::Tensor &recurrent_state() const;

private:
  [[nodiscard]] GatedDeltaBatch prefill_packed_metadata(
      std::int64_t tokens, const at::Tensor& state_indices,
      const std::vector<std::int32_t>& start_locs,
      const std::vector<std::int32_t>& sequence_lens,
      const std::vector<std::int64_t>& state_slots,
      const GatedDeltaExtendTrack* track, GatedDeltaExtendPlan* plan = nullptr);

  [[nodiscard]] at::Tensor prefill_packed_core(
      const at::Tensor &qkvz, const at::Tensor &ba,
      const at::Tensor &state_indices, const std::vector<std::int32_t> &start_locs,
      const std::vector<std::int32_t> &sequence_lens,
      const std::vector<std::int64_t> &state_slots,
      const GatedDeltaExtendTrack *track, bool contiguous_input,
      GatedDeltaExtendPlan* plan = nullptr);

  [[nodiscard]] at::Tensor recurrent_reference(const at::Tensor &mixed_qkv,
                                               const at::Tensor &a,
                                               const at::Tensor &b,
                                               const at::Tensor &state_indices);
  [[nodiscard]] GDNOutputLayout output_layout(std::int64_t tokens) const;

  GatedDeltaConfig config_;
  AotOps aot_ops_;
  PackageKernels *kernels_ = nullptr;
  std::unique_ptr<GDNKernelDispatcher> dispatcher_;
  // is_arch_support_pdl(), queried once: USE_GDC and launch_pdl.
  bool pdl_supported_ = false;
#ifdef QVAC_GRID_ENABLE_FLASHINFER_GDN_AOT
  // The package's recorded Triton autotune choices, loaded on the first
  // chunked (Triton) prefill.
  std::unique_ptr<AutotuneTable> chunk_tuning_;
#endif
  at::Device device_;
  std::int64_t tp_rank_;
  std::int64_t tp_size_;
  std::int64_t key_heads_;
  std::int64_t value_heads_;
  std::int64_t key_width_;
  std::int64_t value_width_;
  std::int64_t conv_width_;
  std::shared_ptr<MambaStatePool> state_pool_;
  std::size_t state_layer_ = 0;
  std::int64_t state_slots_ = 0;

  std::unique_ptr<GatedDeltaLayer> layer_;
  at::Tensor in_qkvz_weight_;
  at::Tensor in_ba_weight_;
  at::Tensor out_weight_;
  at::Tensor conv_weight_;
  at::Tensor a_log_;
  at::Tensor dt_bias_;
  at::Tensor norm_weight_;
  at::Tensor conv_state_;
  at::Tensor recurrent_state_;
  at::Tensor prefill_query_start_;
  at::Tensor prefill_has_initial_;
  at::Tensor graph_prefill_query_start_;
  at::Tensor graph_prefill_has_initial_;
  std::vector<bool> prefill_has_initial_by_slot_;
  at::Tensor gated_output_;
  at::Tensor gated_rstd_;
  at::Tensor target_verify_conv_intermediate_;
  at::Tensor target_verify_recurrent_intermediate_;
  GDNVerifyTuples target_verify_tuples_;  // or the tuples standing in for it
  at::Tensor target_verify_intermediate_indices_;
  at::Tensor target_verify_query_start_;
  std::int64_t target_verify_width_ = 0;
  std::int64_t prefill_tokens_{-1};
};

} // namespace qvac_grid
