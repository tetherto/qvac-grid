#include "qvac_grid/model_executor/forward_context.h"

namespace qvac_grid {
namespace { thread_local ForwardContext* current = nullptr; }

bool has_forward_context() noexcept { return current != nullptr; }
ForwardContext& get_forward_context() {
  if (!current) throw std::logic_error("no attention forward context active");
  return *current;
}
AttentionBackend& get_attn_backend() { return get_forward_context().attn_backend; }
ForwardContextScope::ForwardContextScope(ForwardContext context)
    : context_(context), previous_(current) { current = &context_; }
ForwardContextScope::~ForwardContextScope() { current = previous_; }
ForwardFlagScope::ForwardFlagScope(bool ForwardContext::* flag, bool value)
    : context_(get_forward_context()), flag_(flag), previous_(context_.*flag_) {
  context_.*flag_ = value;
}
ForwardFlagScope::~ForwardFlagScope() { context_.*flag_ = previous_; }

}  // namespace qvac_grid
