#pragma once

#include <cstdlib>
#include <stdexcept>
#include <string>
#include <string_view>

namespace qvac_grid {

// The process environment for the supported single-node modes.
// Run before CUDA/NCCL initialization; rank workers inherit these settings.
inline void configure_server_environment() {
  const auto set = [](const char* name, const char* value) {
    if (::setenv(name, value, 1) != 0)
      throw std::runtime_error(std::string("Could not set ") + name);
  };
  if (std::getenv("NCCL_CUMEM_ENABLE") == nullptr)
    set("NCCL_CUMEM_ENABLE", "0");
  if (std::getenv("NCCL_NVLS_ENABLE") == nullptr)
    set("NCCL_NVLS_ENABLE", "0");
  set("CUDA_DEVICE_MAX_CONNECTIONS", "8");
  if (const char* pdl = std::getenv("TRTLLM_ENABLE_PDL");
      pdl == nullptr || std::string_view(pdl) != "0")
    set("TRTLLM_ENABLE_PDL", "1");
}

}  // namespace qvac_grid
