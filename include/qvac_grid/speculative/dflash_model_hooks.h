#pragma once
#include "qvac_grid/kernels/fused_kv_materialize.h"
#include "qvac_grid/layers/radix_attention.h"
#include <functional>

namespace qvac_grid {
class ParallelLMHead;
// The draft model's candidate computation and selector. The shared worker
// borrows this interface; the draft model owns all parameters.
class DFlashSelectorHooks {
 public:
  virtual ~DFlashSelectorHooks() = default;
  virtual std::int64_t selector_top_k() const = 0;
  virtual std::pair<at::Tensor, at::Tensor> compute_candidates(const at::Tensor&) = 0;
  virtual at::Tensor build_selector_lattice(const at::Tensor& ids, const at::Tensor& unary,
      const at::Tensor& hidden, const at::Tensor& anchors) const = 0;
  virtual std::pair<at::Tensor, at::Tensor> sample_selector_path(const at::Tensor& ids,
      const at::Tensor& scores, const at::Tensor& uniforms, const at::Tensor& temperatures,
      const at::Tensor& greedy) const = 0;
};
// Typed access to each draft layer's self-attention. The draft model owns these
// objects; the shared worker never owns model parameters.
class DFlashContextAttention {
 public:
  virtual ~DFlashContextAttention() = default;
  virtual const RadixAttention& descriptor() const = 0;
  virtual std::pair<at::Tensor, at::Tensor> kv_proj_only(const at::Tensor&) const = 0;
  virtual at::Tensor apply_k_norm(const at::Tensor&) const = 0;
  virtual at::Tensor apply_k_rope(const at::Tensor&, at::Tensor) const = 0;
  virtual std::optional<FusedKVMaterializeLayer> fused_context_kv_layer() const = 0;
};
class DFlashModelHooks {
 public:
  virtual ~DFlashModelHooks() = default;
  virtual std::pair<std::int64_t, at::ScalarType> input_embedding_geometry() const {
    throw std::logic_error("draft model does not expose input embedding geometry");
  }
  virtual void set_block_size(std::int64_t) {
    throw std::logic_error("draft model does not expose DFlash block configuration");
  }
  // A selector borrows the target head. Plain drafts project through the
  // target head in the worker and have no model-owned binding to install.
  virtual void bind_target_lm_head(const ParallelLMHead&, bool,
      const std::function<at::Tensor(const at::Tensor&)>&) {}
  virtual std::size_t context_layer_count() const = 0;
  virtual const DFlashContextAttention& context_attention(std::size_t) const = 0;
  virtual at::Tensor project_target_hidden(const at::Tensor&) const = 0;
  virtual at::Tensor prepare_context_hidden_for_kv(std::size_t, const at::Tensor& h) const { return h; }
  virtual bool supports_fused_context_kv() const { return true; }
};
}  // namespace qvac_grid
