#include "qvac_grid/entrypoints/server_environment.h"

#include <iostream>

int main() {
  try {
    for (const char* name : {"NCCL_CUMEM_ENABLE", "NCCL_NVLS_ENABLE",
                             "CUDA_DEVICE_MAX_CONNECTIONS", "TRTLLM_ENABLE_PDL"})
      ::unsetenv(name);
    const auto expect = [](const char* name, std::string_view value) {
      const char* actual = std::getenv(name);
      if (!actual || actual != value)
        throw std::runtime_error(std::string("unexpected startup setting: ") + name);
    };
    qvac_grid::configure_server_environment();
    expect("NCCL_CUMEM_ENABLE", "0");
    expect("NCCL_NVLS_ENABLE", "0");
    expect("CUDA_DEVICE_MAX_CONNECTIONS", "8");
    expect("TRTLLM_ENABLE_PDL", "1");
    // Explicit NCCL settings are preserved, including an empty value.
    for (const char* value : {"0", "1", ""}) {
      ::setenv("NCCL_CUMEM_ENABLE", value, 1);
      ::setenv("NCCL_NVLS_ENABLE", value, 1);
      ::setenv("TRTLLM_ENABLE_PDL", value, 1);
      ::setenv("CUDA_DEVICE_MAX_CONNECTIONS", "1", 1);
      qvac_grid::configure_server_environment();
      expect("NCCL_CUMEM_ENABLE", value);
      expect("NCCL_NVLS_ENABLE", value);
      expect("TRTLLM_ENABLE_PDL", std::string_view(value) == "0" ? "0" : "1");
      expect("CUDA_DEVICE_MAX_CONNECTIONS", "8");
    }
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
