#pragma once
#include "qvac_grid/models/deepseek_v4/deepseek_aot_ops.h"
#include "qvac_grid/kernels/flash_mla_aot.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/layers/attention/attention_head_padding.h"
#include "qvac_grid/model_executor/forward_mode.h"
#include <map>
#include <memory>
namespace qvac_grid {
class RadixAttention;
struct ForwardBatch;
// One forward owns this metadata. Never reuse across slot rebinding, chunks or
// graph replay: source caches may have changed even when addresses did not.
class DeepseekV41SparsePrefill {
 public:
  DeepseekV41SparsePrefill(const PackageKernels& kernels, DeepseekAotOps& ops,
      const std::vector<std::int64_t>& sequence_lengths,
      const std::vector<std::int64_t>& extend_lengths,
      const at::Tensor& positions, const at::Tensor& requests,
      const at::Tensor& request_to_token, const at::Tensor& full_to_swa,
      std::int64_t window, std::int64_t page_size);
  struct Gather { at::Tensor slots, compressed_base, swa_base; };
  const Gather& compressed(std::int64_t ratio, const at::Tensor& page_table);
  std::pair<at::Tensor,at::Tensor> indices(std::int64_t ratio,
      const at::Tensor& page_table, const at::Tensor& raw_indices);
  // `query_padding`: the forward's zeroed kernel-width query buffer; the
  // projection wrote the real heads into it.
  // Without one the query is padded here, a fresh buffer per layer.
  at::Tensor forward(FlashMlaAot& flash, const at::Tensor& query,
      const at::Tensor& sink, const at::Tensor& swa_cache,
      const at::Tensor& compressed_cache, std::int64_t ratio,
      const at::Tensor& page_table, const at::Tensor& raw_indices,
      const RadixAttention& layer, ForwardBatch& batch,
      AttentionHeadPadding* query_padding = nullptr,
      const at::Tensor& padded_sink = {});
  // MegaAttention (FlashMLA fused_norm_rope_attn_rope_cast_fwd) over the same
  // gathered KV and indices: query is unroped in the fused Q layout with 64
  // heads; returns (out_fp8, out_sf) for the FP8 wo_a.
  std::pair<at::Tensor,at::Tensor> forward_mega(FlashMlaAot& flash, const at::Tensor& query,
      const at::Tensor& sink, const at::Tensor& swa_cache,
      const at::Tensor& compressed_cache, std::int64_t ratio,
      const at::Tensor& page_table, const at::Tensor& raw_indices,
      const at::Tensor& cos_sin_cache, std::int64_t wv_groups);
  const at::Tensor& swa_slots() const { return swa_slots_; }
 private:
  struct Gathered { at::Tensor kv, indices, lengths; };
  Gathered gather(const at::Tensor& query, const at::Tensor& swa_cache,
      const at::Tensor& compressed_cache, std::int64_t ratio,
      const at::Tensor& page_table, const at::Tensor& raw_indices);
  DeepseekAotOps* ops_;
  std::int64_t window_,page_,rows_;
  std::vector<std::int64_t> lengths_;
  at::Tensor seq_,starts_,positions_,gather_lengths_,swa_offsets_,swa_slots_;
  std::map<std::int64_t,Gather> compressed_;
  std::pair<at::Tensor,at::Tensor> c0_;
  at::Tensor workspace_;
  const void* head_cache_{};
  const void* head_slots_{};
  std::int64_t head_rows_{};
};
// The schedule belongs to this forward and ratio.
struct DeepseekV41DecodeSchedule { at::Tensor metadata, splits; };
// SM100 swap-AB sparse attention: a Gluon partial kernel followed by a
// Triton combine. DeepseekV4AttnBackend uses it for decode,
// target verify and draft extend with at most MAX_ROWS rows, 16 or 32 local
// heads and the 584-byte V4 KV layout. Its reduction order affects parity.
//
// kernel_dispatch.json selects swapab_gluon and its max_rows. The sidecar
// compiles both kernels on eager warmup before graph capture. Each call
// allocates its own scratch buffers.
class DeepseekV41SwapabAttention {
 public:
  // nullptr unless the package's kernel_dispatch selects swapab_gluon.
  [[nodiscard]] static std::unique_ptr<DeepseekV41SwapabAttention> from_package(
      const PackageKernels& kernels);
  DeepseekV41SwapabAttention(const PackageKernels& kernels, std::int64_t max_rows);
  // True for decode, target verify and draft extend v2 batches it can run.
  // query views real heads [rows,heads,512]; caches use FlashMLA's
  // [pages,page,1,bytes] views.
  [[nodiscard]] bool selects(const at::Tensor& query, const at::Tensor& swa_cache,
      const at::Tensor& compressed_cache, ForwardMode mode) const;
  // Attention over the SWA and compressed caches, without inverse RoPE:
  // [rows, heads, 512] in the query dtype.
  [[nodiscard]] at::Tensor forward(const at::Tensor& query, const at::Tensor& swa_cache,
      const at::Tensor& swa_indices, const at::Tensor& swa_lengths, const at::Tensor& sink,
      const at::Tensor& compressed_cache, const at::Tensor& compressed_indices,
      const at::Tensor& compressed_lengths) const;
 private:
  const PackageKernels* kernels_;
  std::int64_t max_rows_;
};
at::Tensor deepseek_v41_sparse_decode(FlashMlaAot& flash,
    const at::Tensor& query, const at::Tensor& sink,
    const at::Tensor& swa_cache, const at::Tensor& swa_indices,
    const at::Tensor& swa_lengths, std::int64_t page_size,
    const at::Tensor& compressed_cache, const at::Tensor& compressed_indices,
    const at::Tensor& compressed_lengths, std::int64_t ratio,
    DeepseekV41DecodeSchedule& schedule,
    const RadixAttention& layer, ForwardBatch& batch,
    AttentionHeadPadding* query_padding = nullptr,
    const at::Tensor& padded_sink = {},
    const DeepseekV41SwapabAttention* swapab = nullptr);
}  // namespace qvac_grid
