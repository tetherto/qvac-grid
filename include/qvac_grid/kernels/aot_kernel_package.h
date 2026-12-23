#pragma once

#include "qvac_grid/kernels/aot_library.h"
#include "qvac_grid/model_loader/kernel_manifest.h"
#include "qvac_grid/kernels/triton_cubin.h"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <vector>

namespace qvac_grid {

// Two-phase native loader for the release-generated AOT kernel package.
// preflight() performs all compatibility and integrity checks without touching
// CUDA; its caller supplies the device's kernel target, which device_target()
// queries through the CUDA runtime. Worker processes call the load methods only
// after device binding.
class AotKernelPackage final {
 public:
  AotKernelPackage(KernelManifest manifest,
                   std::filesystem::path artifact_directory);

  void preflight(std::string_view architecture,
                 std::string_view sm_target,
                 std::int64_t tensor_parallel_size) const;
  // The kernel target of CUDA device `device` (e.g. "sm90" for compute
  // capability 9.0). Packages are selected by the GPU they run on, so one
  // installation can carry the packages of several targets.
  [[nodiscard]] static std::string device_target(int device);
  // The kernel target of compute capability major.minor.
  [[nodiscard]] static std::string compute_capability_target(int major, int minor);

  [[nodiscard]] std::unique_ptr<AotLibrary> load_tvm_ffi(
      const KernelArtifactRecord& artifact) const;
  [[nodiscard]] std::unique_ptr<AotLibrary> load_c10_dispatcher(
      const KernelArtifactRecord& artifact) const;
  [[nodiscard]] std::unique_ptr<AotLibrary> load_runtime_dependency(
      const KernelArtifactRecord& artifact) const;
  [[nodiscard]] std::unique_ptr<TritonCubin> load_cuda_driver(
      const KernelArtifactRecord& artifact,
      int device_index) const;

  [[nodiscard]] const KernelManifest& manifest() const noexcept {
    return manifest_;
  }
  [[nodiscard]] std::filesystem::path artifact_path(
      const KernelArtifactRecord& artifact) const {
    return KernelManifest::kernel_path(artifact_directory_, artifact);
  }
  [[nodiscard]] std::filesystem::path artifact_path_for_data(
      const PackageDataFile& file) const {
    return artifact_directory_ / file.file;
  }
  [[nodiscard]] const std::filesystem::path& directory() const noexcept {
    return artifact_directory_;
  }
  [[nodiscard]] std::vector<std::string> loaded_artifact_ids() const;

 private:
  void record_loaded(const KernelArtifactRecord& artifact) const;
  KernelManifest manifest_;
  std::filesystem::path artifact_directory_;
  mutable std::mutex telemetry_mutex_;
  mutable std::set<std::string, std::less<>> loaded_artifact_ids_;
};

}  // namespace qvac_grid
