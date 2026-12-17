#pragma once

#include <ATen/ATen.h>
#include <ATen/core/dispatch/Dispatcher.h>

#include <cstdint>
#include <string>
#include <memory>

#include "qvac_grid/kernels/aot_library.h"
#include "qvac_grid/model_loader/kernel_manifest.h"

namespace qvac_grid {

// FA3 ships in a separate wheel. Select by the package's declared dispatcher
// exports, retaining the ordinary exact shape/topology checks.
const KernelArtifactRecord& resolve_fa3_artifact(const KernelManifest&, KernelSelection);

// Direct C++/dispatcher entrypoint for the precompiled FlashAttention
// v3 extension. Loading the shared object registers the existing AOT operator;
// no Python interpreter or runtime compiler is involved.
class FlashAttentionOps final {
 public:
  explicit FlashAttentionOps(std::string flash_ops_path);
  explicit FlashAttentionOps(std::unique_ptr<AotLibrary> library);

  [[nodiscard]] at::Tensor varlen(
      const at::Tensor& query,
      const at::Tensor& key,
      const at::Tensor& value,
      const at::Tensor& cu_seqlens_query,
      const at::Tensor& cu_seqlens_key,
      std::int64_t max_query_length,
      std::int64_t max_key_length,
      double softmax_scale,
      const at::Tensor& seqused_key = at::Tensor(), bool causal = false) const;

  [[nodiscard]] at::Tensor paged(const at::Tensor& query,
      const at::Tensor& key, const at::Tensor& value,
      const at::Tensor& page_table, const at::Tensor& cache_seqlens,
      const at::Tensor& cu_seqlens_query, const at::Tensor& cu_seqlens_key_new,
      std::int64_t max_query_length, double scale, bool causal,
      std::int64_t window_left, std::int64_t window_right, double softcap,
      std::int64_t num_splits, const at::Tensor& scheduler_metadata = {},
      const at::Tensor& output = {}, const at::Tensor& k_descale = {},
      const at::Tensor& v_descale = {}) const;
  [[nodiscard]] at::Tensor scheduler_metadata(std::int64_t batch_size,
      std::int64_t max_key_length, std::int64_t heads, std::int64_t kv_heads,
      std::int64_t head_dim, at::ScalarType dtype, const at::Tensor& cache_seqlens,
      const at::Tensor& cu_seqlens_query, std::int64_t page_size,
      bool has_softcap, std::int64_t num_splits) const;

  // The NoPE MLA call: qv carries all QK channels, q/k are absent, and
  // latent KV is shared by the query heads.
  [[nodiscard]] at::Tensor mla_nope(const at::Tensor& qv,
      const at::Tensor& latent_cache, const at::Tensor& token_table,
      const at::Tensor& cache_seqlens, const at::Tensor& cu_seqlens_query,
      const at::Tensor& cu_seqlens_key, double scale, double softcap,
      std::int64_t num_splits) const;

 private:
  std::unique_ptr<AotLibrary> flash_ops_;
  c10::OperatorHandle forward_;
  c10::OperatorHandle scheduler_;
};

}  // namespace qvac_grid
