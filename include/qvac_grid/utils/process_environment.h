#pragma once

#include <cstdlib>
#include <stdexcept>
#include <string>
#include <string_view>

namespace qvac_grid {

// Sets a variable the coordinator hands to itself and its rank workers: a
// located file or a resolved flag (tests/runtime/environment_variables.json).
inline void set_environment_variable(const char *name, std::string_view value) {
  if (::setenv(name, std::string(value).c_str(), 1) != 0) {
    throw std::runtime_error(std::string("failed to set ") + name);
  }
}

}  // namespace qvac_grid
