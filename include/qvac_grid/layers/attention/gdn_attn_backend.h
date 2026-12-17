#pragma once
#include "qvac_grid/layers/attention/attention_backend.h"
#include "qvac_grid/layers/attention/gated_delta_net.h"
#include <functional>
#include <map>

namespace qvac_grid {
class AttentionBackendRegistry;
struct GDNAttentionBackendParameters {
  const PackageKernels* kernels = nullptr;
  LinearAttnBackends backends;
  std::optional<GDNKernelConfig> geometry;
};
void register_gdn_attention_backend(AttentionBackendRegistry&);
struct GDNForwardArgs final : AttentionForwardArgs {
  GDNForwardArgs(const GatedDeltaNet& layer, const GatedDeltaBatch& batch,
                 MambaStatePool& pool, const at::Tensor& ba, at::Tensor& z)
      : layer(layer), batch(batch), pool(pool), ba(ba), z(z) {}
  const GatedDeltaNet& layer;
  const GatedDeltaBatch& batch;
  MambaStatePool& pool;
  const at::Tensor& ba;
  at::Tensor& z;
  // This backend trims MLP padding itself.
  [[nodiscard]] bool trims_padded_rows() const override { return true; }
};
// Executes the shared convolution/state core and GDNKernelDispatcher.
// Weights stay in GatedDeltaNet and recurrent state stays in MambaStatePool.
class GDNAttnBackend final : public MambaAttnBackendBase {
 public:
  // GDN metadata never reads host sequence lengths.
  GDNAttnBackend() { needs_cpu_seq_lens = false; }
  explicit GDNAttnBackend(std::unique_ptr<GDNKernelDispatcher> dispatcher)
      : dispatcher_(std::move(dispatcher)) { needs_cpu_seq_lens = false; }
  bool extend_uses_state_checkpoints() const {
    return dispatcher_ && dispatcher_->extend_uses_state_checkpoints();
  }
  void bind_request_state_resolver(std::function<at::Tensor(const at::Tensor&)> resolver,
      std::int64_t capacity) {
    resolve_state_ = std::move(resolver);
    request_capacity_ = capacity;
  }
  void init_forward_metadata_in_graph(ForwardBatch&) override;
  void init_forward_metadata_out_graph(ForwardBatch&, bool capture = false) override;
  const GatedDeltaBatch& verify_metadata() const;
  // Recurrent graph storage is already allocated by MambaStatePool.
  void init_cuda_graph_state(std::int64_t, std::int64_t) override {}
  std::int64_t get_cuda_graph_seq_len_fill_value() const override { return 1; }
  at::Tensor forward_decode(const at::Tensor&, const at::Tensor&, const at::Tensor&,
      const RadixAttention&, ForwardBatch&, bool, const AttentionForwardArgs*) override;
  at::Tensor forward_extend(const at::Tensor&, const at::Tensor&, const at::Tensor&,
      const RadixAttention&, ForwardBatch&, bool, const AttentionForwardArgs*) override;
 private:
  at::Tensor verify_scratch_rows(std::int64_t batch_size, const at::TensorOptions& options) const;
  std::function<at::Tensor(const at::Tensor&)> resolve_state_;
  std::int64_t request_capacity_ = 0;
  std::unique_ptr<GDNKernelDispatcher> dispatcher_;
  std::map<std::pair<std::int64_t, std::int64_t>, std::shared_ptr<AttentionMetadata>> verify_graph_metadata_;
};
}  // namespace qvac_grid
