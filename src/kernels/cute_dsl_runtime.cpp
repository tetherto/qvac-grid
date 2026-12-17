#include "qvac_grid/kernels/cute_dsl_runtime.h"

#include <dlfcn.h>

#include <cstdlib>
#include <mutex>
#include <stdexcept>
#include <string>

#include "qvac_grid/model_loader/kernel_manifest.h"

namespace qvac_grid {
namespace {

std::string install_instructions() {
  return std::string(
             "install NVIDIA's CuTe DSL runtime and set QVAC_GRID_CUTE_DSL_RUNTIME "
             "to it. It is libcute_dsl_runtime.so from ") +
         kCuteDslRuntimeRelease +
         " (nvidia_cutlass_dsl/cu13/lib/ inside the wheel; NVIDIA's license "
         "does not allow shipping it with qvac-grid). See README.md.";
}

}  // namespace

std::filesystem::path cute_dsl_runtime_path(const std::filesystem::path& fallback) {
  const char* variable = std::getenv("QVAC_GRID_CUTE_DSL_RUNTIME");
  const std::string fallback_text = fallback.string();
  const bool from_variable = variable != nullptr && *variable != '\0';
  const char* configured = from_variable ? variable : fallback_text.c_str();
  const std::string source = from_variable
                                 ? std::string("QVAC_GRID_CUTE_DSL_RUNTIME=")
                                 : std::string("the installed release's runtime ");
  if (*configured == '\0') {
    throw std::runtime_error("CuTe DSL kernel modules need NVIDIA's runtime: " +
                             install_instructions());
  }
  std::error_code error;
  const auto path = std::filesystem::canonical(configured, error);
  if (error || !std::filesystem::is_regular_file(path)) {
    throw std::runtime_error(source + configured + " is not a file; " +
                             install_instructions());
  }
  const std::string digest = sha256_file(path);
  if (digest != kCuteDslRuntimeSha256) {
    throw std::runtime_error(
        source + path.string() + " has SHA-256 " + digest +
        ", not the build the CuTe DSL modules were compiled against; " +
        install_instructions());
  }
  return path;
}

std::filesystem::path load_cute_dsl_runtime(const std::filesystem::path& fallback) {
  static std::once_flag once;
  static std::filesystem::path loaded;
  std::call_once(once, [&fallback] {
    const auto path = cute_dsl_runtime_path(fallback);
    // Kept for the process lifetime: modules loaded later depend on it.
    if (::dlopen(path.c_str(), RTLD_NOW | RTLD_GLOBAL) == nullptr) {
      const char* error = ::dlerror();
      throw std::runtime_error("failed to load " + path.string() + ": " +
                               (error == nullptr ? "unknown error" : error));
    }
    loaded = path;
  });
  return loaded;
}

}  // namespace qvac_grid
