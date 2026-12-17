#include "qvac_grid/utils/confidential_compute.h"

#include <dlfcn.h>
#include <nvml.h>

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>

namespace qvac_grid {
namespace {

// pynvml loads libnvidia-ml at run time; so does this.
bool detect_confidential_compute() {
  void* library = dlopen("libnvidia-ml.so.1", RTLD_NOW | RTLD_LOCAL);
  if (library == nullptr) {
    std::cerr << "NVML not available; assuming Confidential Computing is off\n";
    return false;
  }
  const auto init = reinterpret_cast<decltype(&nvmlInit_v2)>(dlsym(library, "nvmlInit_v2"));
  const auto shutdown = reinterpret_cast<decltype(&nvmlShutdown)>(dlsym(library, "nvmlShutdown"));
  const auto settings_query = reinterpret_cast<decltype(&nvmlSystemGetConfComputeSettings)>(
      dlsym(library, "nvmlSystemGetConfComputeSettings"));
  const auto state_query = reinterpret_cast<decltype(&nvmlSystemGetConfComputeState)>(
      dlsym(library, "nvmlSystemGetConfComputeState"));
  bool enabled = false;
  if (init != nullptr && shutdown != nullptr && init() == NVML_SUCCESS) {
    nvmlReturn_t status = NVML_ERROR_NOT_SUPPORTED;
    if (settings_query != nullptr) {
      // Hopper and newer: the system CC settings; PPCIE implies CC.
      nvmlSystemConfComputeSettings_v1_t settings{};
      settings.version = nvmlSystemConfComputeSettings_v1;
      status = settings_query(&settings);
      if (status == NVML_SUCCESS)
        enabled = settings.ccFeature == NVML_CC_SYSTEM_FEATURE_ENABLED ||
                  settings.multiGpuMode == NVML_CC_SYSTEM_MULTIGPU_PROTECTED_PCIE;
    }
    if (status == NVML_ERROR_NOT_SUPPORTED && state_query != nullptr) {
      // Older GPUs: the simple CC state query.
      nvmlConfComputeSystemState_t state{};
      status = state_query(&state);
      if (status == NVML_SUCCESS) enabled = state.ccFeature == NVML_CC_SYSTEM_FEATURE_ENABLED;
    }
    if (status != NVML_SUCCESS)
      std::cerr << "Error querying CC state: NVML status " << static_cast<int>(status) << '\n';
    shutdown();
  } else {
    std::cerr << "Error querying CC state: NVML initialization failed\n";
  }
  dlclose(library);
  return enabled;
}

}  // namespace

std::optional<bool> parse_confidential_compute_override(const char* value) {
  if (value == nullptr || *value == '\0') return std::nullopt;
  std::string lowered(value);
  std::transform(lowered.begin(), lowered.end(), lowered.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  if (lowered == "true" || lowered == "1" || lowered == "yes" || lowered == "y") return true;
  if (lowered == "false" || lowered == "0" || lowered == "no" || lowered == "n") return false;
  throw std::invalid_argument("SGLANG_FORCE_CONFIDENTIAL_COMPUTE: \"" + lowered +
                              "\" is not a valid boolean value");
}

bool is_confidential_compute() {
  static const bool enabled = [] {
    if (const auto forced =
            parse_confidential_compute_override(std::getenv("SGLANG_FORCE_CONFIDENTIAL_COMPUTE")))
      return *forced;
    return detect_confidential_compute();
  }();
  return enabled;
}

}  // namespace qvac_grid
