#pragma once

#include "qvac_grid/layers/attention/attention_backend.h"
#include "qvac_grid/layers/attention/attention_registry.h"
#include "qvac_grid/kernels/aot_kernel_package.h"
#include "qvac_grid/kernels/flash_attention_ops.h"
#include "qvac_grid/mem_cache/paged_attention_kv_pool.h"
#include "qvac_grid/kernels/package_kernels.h"

#include <map>

namespace qvac_grid {
struct PagedAttentionSpecInput;
class FlashAttentionPlan;

struct FlashAttentionMetadata final : AttentionMetadata {
  at::Tensor cache_seqlens_int32, cu_seqlens_q, cu_seqlens_k, page_table;
  at::Tensor scheduler_metadata;
  std::int64_t max_seq_len_q = 1, max_seq_len_k = 0;
};

// Ordinary paged MHA path of the FlashAttention backend. Model
// adapters supply the pool layer mapping; this backend owns no model state.
class FlashAttentionBackend final : public AttentionBackend {
 public:
  FlashAttentionBackend(PagedAttentionKvPool& pool,
      std::map<std::int64_t, std::size_t> layer_slots,
      std::shared_ptr<FlashAttentionOps> ops, std::int64_t heads,
      std::int64_t kv_heads, bool deterministic = false, bool has_softcap = false,
      const PackageKernels* kernels = nullptr, at::Tensor req_to_token = {});
  static std::shared_ptr<FlashAttentionMetadata> build_metadata(
      PagedAttentionKvPool&, const ForwardBatch&, const at::Tensor& req_to_token = {});
  std::unique_ptr<PagedAttentionPlan> create_plan(bool cuda_graph) override;
  bool creates_paged_plans() const override { return true; }
  void init_forward_metadata_out_graph(ForwardBatch&, bool = false) override;
  void init_forward_metadata_in_graph(ForwardBatch&) override;
  void init_cuda_graph_state(std::int64_t, std::int64_t) override;
  std::int64_t get_cuda_graph_seq_len_fill_value() const override { return 1; }
  at::Tensor forward_decode(const at::Tensor&, const at::Tensor&, const at::Tensor&,
      const RadixAttention&, ForwardBatch&, bool, const AttentionForwardArgs*) override;
  at::Tensor forward_extend(const at::Tensor&, const at::Tensor&, const at::Tensor&,
      const RadixAttention&, ForwardBatch&, bool, const AttentionForwardArgs*) override;
 private:
  at::Tensor run(const at::Tensor&, const at::Tensor&, const at::Tensor&,
      const RadixAttention&, ForwardBatch&, bool, const AttentionForwardArgs*);
  void init_device_speculative_metadata(const PagedAttentionSpecInput&, FlashAttentionPlan&,
                                        const ForwardBatch&);
  PagedAttentionKvPool& pool_;
  at::Tensor req_to_token_;
  std::map<std::int64_t, std::size_t> layer_slots_;
  std::shared_ptr<FlashAttentionOps> ops_;
  std::int64_t heads_, kv_heads_, num_splits_;
  bool has_softcap_;
  TVMFFISafeCallType store_cache_ = nullptr;
  const PackageKernels* kernels_;
  std::int64_t graph_max_bs_ = 0;
  std::map<std::int64_t, std::shared_ptr<FlashAttentionMetadata>> graph_metadata_;
};

struct FlashAttentionBackendParameters {
  const AotKernelPackage& package;
  const PackageKernels& kernels;
  KernelSelection selection;
  PagedAttentionKvPool& pool;
  std::map<std::int64_t, std::size_t> layer_slots;
  std::int64_t heads, kv_heads;
  bool deterministic = false, has_softcap = false;
  at::Tensor req_to_token;
};
void register_flashattention_backend(AttentionBackendRegistry&);

}  // namespace qvac_grid
