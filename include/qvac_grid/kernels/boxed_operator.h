#pragma once

#include <ATen/core/dispatch/Dispatcher.h>
#include <stdexcept>
#include <vector>

namespace qvac_grid {
// The C10 boxed interface requires all arguments, including Python defaults.
// Resolve defaults from the loaded library's schema, never from a wheel label.
inline void append_boxed_defaults(const c10::OperatorHandle& op,
                                  std::vector<c10::IValue>& stack) {
  const auto& arguments = op.schema().arguments();
  if (stack.size() > arguments.size())
    throw std::runtime_error(op.schema().name() + ": too many native arguments");
  for (std::size_t i = stack.size(); i < arguments.size(); ++i) {
    if (!arguments[i].default_value())
      throw std::runtime_error(op.schema().name() + ": unsupported required argument " + arguments[i].name());
    stack.push_back(*arguments[i].default_value());
  }
}
}  // namespace qvac_grid
