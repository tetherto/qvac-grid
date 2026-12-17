#pragma once

#include "qvac_grid/layers/attention/attention_backend.h"

namespace qvac_grid {
namespace layer_boundary { class AttentionInputs; }

struct ForwardContext {
  AttentionBackend& attn_backend;
  bool defer_moe_finalize = false;
  bool attn_input_scattered = false;
  std::shared_ptr<layer_boundary::AttentionInputs> attn_inputs;
  bool is_prefill = false;
};

bool has_forward_context() noexcept;
ForwardContext& get_forward_context();
AttentionBackend& get_attn_backend();

// C++ workers may use more than one host thread. Scope nesting restores the
// previous context even when a model throws; contexts never own the backend.
class ForwardContextScope final {
 public:
  explicit ForwardContextScope(ForwardContext context);
  ~ForwardContextScope();
  ForwardContextScope(const ForwardContextScope&) = delete;
  ForwardContextScope& operator=(const ForwardContextScope&) = delete;
 private:
  ForwardContext context_;
  ForwardContext* previous_;
};

// Restore just the selected flag, retaining writes to other forward state.
// In particular, finalize scopes must not restore stale attention inputs
// after a consumer clears them.
class ForwardFlagScope final {
 public:
  ForwardFlagScope(bool ForwardContext::* flag, bool value);
  ~ForwardFlagScope();
  ForwardFlagScope(const ForwardFlagScope&) = delete;
  ForwardFlagScope& operator=(const ForwardFlagScope&) = delete;
 private:
  ForwardContext& context_;
  bool ForwardContext::* flag_;
  bool previous_;
};

}  // namespace qvac_grid
