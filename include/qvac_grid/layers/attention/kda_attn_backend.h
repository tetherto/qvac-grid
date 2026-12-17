#pragma once
#include "qvac_grid/layers/attention/attention_backend.h"
#include "qvac_grid/layers/attention/kda_kernel_dispatcher.h"
#include "qvac_grid/mem_cache/mamba_state_pool.h"

namespace qvac_grid {
class AttentionBackendRegistry;
class KDAFusedDecode;
struct KDAAttentionBackendParameters {
  const PackageKernels& kernels;
  const AutotuneTable& tuning;
  LinearAttnBackends backends = {"triton", "triton", "triton"};
  // linear_attn_config.gate_lower_bound (safe-gate KDA); FlashInfer prefill
  // compiles its module for this value before capture.
  std::optional<double> lower_bound;
};
void register_kda_attention_backend(AttentionBackendRegistry&);
struct KDATrackMetadata {
  at::Tensor chunk_indices;  // local chunk boundary per sequence; -1 untracked
  at::Tensor batch_rows;     // rows whose FP32 snapshots must be retained
  at::Tensor destinations;   // prefix-cache slots for those rows
  at::Tensor checkpoint_cu_starts, checkpoint_indices;
  std::int64_t checkpoint_interval = 64;
};
// Build once with the host forward metadata, outside capture. Unlike GDN's
// BF16 chunk states, KDA snapshots the recurrence accumulator in FP32.
[[nodiscard]] KDATrackMetadata make_kda_track_metadata(
    const std::vector<std::int64_t>& extend_lens,
    const std::vector<std::int64_t>& prefix_lens,
    const std::vector<std::int64_t>& track_seqlens,
    const std::vector<std::int64_t>& track_slots, const at::Device& device,
    std::int64_t state_chunk_size = 64, bool flashinfer_checkpoints = false);

struct KDAForwardArgs final : AttentionForwardArgs {
  KDAForwardArgs(const at::Tensor& conv_weight, const at::Tensor& a_log,
      const at::Tensor& dt_bias, const at::Tensor& a, const at::Tensor& b,
      MambaStatePool& pool, std::size_t pool_layer, const GatedDeltaBatch& batch,
      std::optional<double> lower_bound = {}, const KDATrackMetadata* track = nullptr)
      : conv_weight(conv_weight), a_log(a_log), dt_bias(dt_bias), a(a), b(b),
        pool(pool), pool_layer(pool_layer), batch(batch), lower_bound(lower_bound), track(track) {}
  const at::Tensor& conv_weight;
  const at::Tensor& a_log;
  const at::Tensor& dt_bias;
  const at::Tensor& a;
  const at::Tensor& b;
  MambaStatePool& pool;
  std::size_t pool_layer;
  const GatedDeltaBatch& batch;
  std::optional<double> lower_bound;
  const KDATrackMetadata* track;
  const KDAFusedDecode* fused_decode = nullptr;
  // A kernel that applies the gated output norm itself sets
  // output_norm_consumed; target verify needs the FP32 weight for it.
  at::Tensor output_norm_gate, output_norm_weight;
  double output_norm_eps = 0;
  mutable bool output_norm_consumed = false;
  // This backend trims MLP padding itself.
  [[nodiscard]] bool trims_padded_rows() const override { return true; }
};

class KDAAttnBackend final : public MambaAttnBackendBase {
 public:
  KDAAttnBackend(const PackageKernels& kernels, const AutotuneTable& tuning,
      LinearAttnBackends backends = {"triton","triton","triton"},
      std::optional<double> lower_bound = {})
      : kernels_(kernels), tuning_(tuning), dispatcher_(kernels,std::move(backends),lower_bound) {
    // Recurrent state has no KV lengths, as GDNAttnBackend.
    needs_cpu_seq_lens = false;
  }
  void init_cuda_graph_state(std::int64_t, std::int64_t) override {}
  std::int64_t get_cuda_graph_seq_len_fill_value() const override { return 1; }
  at::Tensor forward_decode(const at::Tensor&, const at::Tensor&, const at::Tensor&,
      const RadixAttention&, ForwardBatch&, bool, const AttentionForwardArgs*) override;
  at::Tensor forward_extend(const at::Tensor&, const at::Tensor&, const at::Tensor&,
      const RadixAttention&, ForwardBatch&, bool, const AttentionForwardArgs*) override;
 private:
  const PackageKernels& kernels_;
  const AutotuneTable& tuning_;
  KDAKernelDispatcher dispatcher_;
};
}  // namespace qvac_grid
