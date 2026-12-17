#pragma once

#include <cuda.h>

#include <cstdint>
#include <string>
#include <vector>

namespace qvac_grid {

// Loads a native cubin (compiled by the runtime sidecar, or packaged) and
// launches it through the CUDA Driver API. Triton and DeepGEMM are never
// linked into the serving process.
class TritonCubin final {
 public:
  TritonCubin(
      std::string cubin_path,
      std::string kernel_name,
      std::uint32_t threads_per_block,
      std::uint32_t dynamic_shared_bytes,
      int device_index = -1,
      bool launch_pdl = false,
      bool append_triton_scratch = true,
      std::uint32_t cluster_size = 1);
  ~TritonCubin();

  TritonCubin(const TritonCubin&) = delete;
  TritonCubin& operator=(const TritonCubin&) = delete;

  void launch(
      std::uint32_t grid_x,
      std::uint32_t grid_y,
      std::uint32_t grid_z,
      std::vector<void*> arguments,
      CUstream stream) const;

  // launch() with `dynamic_shared_bytes` of dynamic shared memory for this
  // launch only; that much must have been reserved first.
  void launch(
      std::uint32_t grid_x,
      std::uint32_t grid_y,
      std::uint32_t grid_z,
      std::vector<void*> arguments,
      CUstream stream,
      std::uint32_t dynamic_shared_bytes) const;

  // DeepGEMM derives shared-memory size from the runtime matrix dimensions
  // and the exact compile-time instantiation. Configure it before graph
  // capture; launch() itself performs no discovery or compilation.
  void configure_dynamic_shared_bytes(std::uint32_t bytes);

  // Allows launches with up to `bytes` of dynamic shared memory, raising the
  // function's maximum when needed; what launch() passes by default is
  // unchanged. A kernel shared by callers whose shared memory differs (a
  // DeepGEMM instantiation serves every K) reserves the largest. Reserve
  // before graph capture.
  void reserve_dynamic_shared_bytes(std::uint32_t bytes);

 private:
  CUmodule module_{nullptr};
  CUfunction function_{nullptr};
  std::uint32_t threads_per_block_{};
  std::uint32_t dynamic_shared_bytes_{};
  std::uint32_t reserved_shared_bytes_{};
  int device_index_{};
  bool launch_pdl_{};
  bool append_triton_scratch_{true};
  std::uint32_t cluster_size_{1};
};

}  // namespace qvac_grid
