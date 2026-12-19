#include "qvac_grid/kernels/aot_kernel_package.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <unistd.h>

namespace qvac_grid {

AotKernelPackage::AotKernelPackage(
    KernelManifest manifest, std::filesystem::path artifact_directory)
    : manifest_(std::move(manifest)),
      artifact_directory_(std::move(artifact_directory)) {}

void AotKernelPackage::record_loaded(
    const KernelArtifactRecord& artifact) const {
  {
    std::lock_guard lock(telemetry_mutex_);
    loaded_artifact_ids_.insert(artifact.artifact_id);
  }
  if (const char* trace = std::getenv("QVAC_GRID_AOT_TRACE");
      trace != nullptr && trace[0] != '\0' && trace[0] != '0') {
    const std::string line =
        "QVAC_GRID_AOT_ARTIFACT id=" + artifact.artifact_id +
        " operation=" + artifact.operation + " abi=" + artifact.abi_kind +
        "\n";
    // Four rank processes share one inherited stderr file description. Keep
    // each record to one write so process output cannot splice artifact IDs.
    (void)::write(STDERR_FILENO, line.data(), line.size());
  }
}

std::vector<std::string>
AotKernelPackage::loaded_artifact_ids() const {
  std::lock_guard lock(telemetry_mutex_);
  return {loaded_artifact_ids_.begin(), loaded_artifact_ids_.end()};
}

std::string AotKernelPackage::device_target(int device) {
  cudaDeviceProp properties{};
  if (const cudaError_t status = cudaGetDeviceProperties(&properties, device);
      status != cudaSuccess)
    throw std::runtime_error("cannot query the kernel target of CUDA device " +
                             std::to_string(device) + ": " + cudaGetErrorString(status));
  return compute_capability_target(properties.major, properties.minor);
}

std::string AotKernelPackage::compute_capability_target(int major, int minor) {
  return "sm" + std::to_string(major * 10 + minor);
}

void AotKernelPackage::preflight(
    std::string_view architecture,
    std::string_view sm_target,
    std::int64_t tensor_parallel_size) const {
  manifest_.validate_production_abi();
  if (manifest_.target() != sm_target)
    throw std::runtime_error("AOT package " + manifest_.manifest_id() +
                             " is built for " + manifest_.target() +
                             ", but the GPU is " + std::string(sm_target) +
                             "; point --artifacts at the " + std::string(sm_target) +
                             " packages");
  if (!manifest_.supports_architecture(architecture) || tensor_parallel_size <= 0) {
    throw std::runtime_error(
        "AOT package does not match requested architecture/topology");
  }
  if (std::none_of(manifest_.artifacts().begin(), manifest_.artifacts().end(),
                   [&](const KernelArtifactRecord& artifact) {
                     return artifact.supports_tensor_parallel_size(tensor_parallel_size);
                   })) {
    std::string packaged;
    for (const auto& artifact : manifest_.artifacts()) {
      const std::string tp = std::to_string(artifact.tensor_parallel_size);
      if (packaged.find("TP" + tp) == std::string::npos)
        packaged += (packaged.empty() ? "TP" : ", TP") + tp;
    }
    throw std::runtime_error(
        "AOT package has no packaged artifacts for TP" +
        std::to_string(tensor_parallel_size) + " (packaged: " +
        (packaged.empty() ? std::string("none") : packaged) + ")");
  }
  for (const auto& artifact : manifest_.artifacts()) {
    // A package serves every architecture its manifest lists (for example a
    // ForCausalLM and a ForConditionalGeneration head over one text model, or
    // a target and its draft); each record names one of them.
    if (artifact.architecture != architecture &&
        !manifest_.supports_architecture(artifact.architecture)) {
      throw std::runtime_error(
          "AOT package contains an architecture-mismatched artifact: " +
          artifact.file);
    }
    if (artifact.sm_target != sm_target ||
        !artifact.supports_tensor_parallel_size(tensor_parallel_size)) {
      throw std::runtime_error(
          "AOT package contains a cross-topology artifact: " + artifact.file);
    }
    if (artifact.file.ends_with(".ptx")) {
      throw std::runtime_error(
          "PTX-only artifacts are forbidden in production: " + artifact.file);
    }
  }
  manifest_.verify_all(artifact_directory_);
}

std::unique_ptr<AotLibrary> AotKernelPackage::load_tvm_ffi(
    const KernelArtifactRecord& artifact) const {
  if (artifact.abi_kind != "tvm_ffi_safe_call") {
    throw std::runtime_error("AOT artifact is not a TVM-FFI safe-call library: " +
                             artifact.file);
  }
  auto library = std::make_unique<AotLibrary>(
      (artifact_directory_ / artifact.file).string());
  for (const auto& entrypoint : artifact.entrypoints) {
    (void)library->symbol(entrypoint);
  }
  record_loaded(artifact);
  return library;
}

std::unique_ptr<AotLibrary> AotKernelPackage::load_c10_dispatcher(
    const KernelArtifactRecord& artifact) const {
  if (artifact.abi_kind != "c10_dispatcher") {
    throw std::runtime_error("AOT artifact is not a C10 dispatcher library: " +
                             artifact.file);
  }
  auto library = std::make_unique<AotLibrary>(
      (artifact_directory_ / artifact.file).string());
  for (const auto& entrypoint : artifact.entrypoints) {
    if (!library->has_operator(entrypoint.c_str())) {
      throw std::runtime_error("AOT library did not register operator: " +
                               entrypoint);
    }
  }
  record_loaded(artifact);
  return library;
}

std::unique_ptr<AotLibrary> AotKernelPackage::load_runtime_dependency(
    const KernelArtifactRecord& artifact) const {
  if (artifact.abi_kind != "native_runtime_dependency") {
    throw std::runtime_error(
        "AOT artifact is not a native runtime dependency: " + artifact.file);
  }
  auto library = std::make_unique<AotLibrary>(
      (artifact_directory_ / artifact.file).string());
  for (const auto& entrypoint : artifact.entrypoints) {
    (void)library->symbol(entrypoint);
  }
  record_loaded(artifact);
  return library;
}

std::unique_ptr<TritonCubin> AotKernelPackage::load_cuda_driver(
    const KernelArtifactRecord& artifact,
    int device_index) const {
  const bool triton = artifact.abi_kind == "triton_cuda_driver";
  if (!triton && artifact.abi_kind != "native_cuda_driver") {
    throw std::runtime_error("AOT artifact is not a CUDA Driver cubin: " +
                             artifact.file);
  }
  if (artifact.threads_per_block <= 0 || artifact.cluster_size <= 0 ||
      artifact.entrypoints.size() != 1 ||
      artifact.dynamic_shared_bytes < 0 ||
      artifact.dynamic_shared_bytes >
          std::numeric_limits<std::uint32_t>::max()) {
    throw std::runtime_error("Invalid CUDA launch ABI metadata: " +
                             artifact.file);
  }
  auto kernel = std::make_unique<TritonCubin>(
      (artifact_directory_ / artifact.file).string(),
      artifact.entrypoints.front(),
      static_cast<std::uint32_t>(artifact.threads_per_block),
      static_cast<std::uint32_t>(artifact.dynamic_shared_bytes), device_index,
      artifact.launch_pdl, triton,
      static_cast<std::uint32_t>(artifact.cluster_size));
  record_loaded(artifact);
  return kernel;
}

}  // namespace qvac_grid
