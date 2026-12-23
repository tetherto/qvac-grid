#pragma once

#include <algorithm>
#include <cstdlib>
#include <dlfcn.h>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "qvac_grid/model_loader/kernel_manifest.h"
#include "qvac_grid/utils/process_environment.h"
#include "qvac_grid/models/qwen4_exp/qwen_decoder_layer.h"

namespace qvac_grid {

struct QwenArtifactPackage {
  QwenKernelArtifacts artifacts;
  std::filesystem::path target_directory;
  std::filesystem::path manifest;
  std::filesystem::path registry;
  std::filesystem::path hyperconnection_ops;
};

namespace artifact_package_detail {

inline std::filesystem::path
canonical_file(const std::filesystem::path &path,
               std::string_view description) {
  std::error_code error;
  const auto result = std::filesystem::canonical(path, error);
  if (error || !std::filesystem::is_regular_file(result)) {
    throw std::runtime_error(std::string(description) + " is missing: " +
                             path.string());
  }
  return result;
}

inline std::filesystem::path
find_manifest(const std::filesystem::path &artifact_directory) {
  const auto root = std::filesystem::absolute(artifact_directory);
  if (std::filesystem::is_regular_file(root / "manifest.json")) {
    return canonical_file(root / "manifest.json", "kernel manifest");
  }
  if (std::filesystem::is_regular_file(root / "qwen4_exp" / "manifest.json")) {
    return canonical_file(root / "qwen4_exp" / "manifest.json",
                          "kernel manifest");
  }
  if (std::filesystem::is_regular_file(
          root / "sm90" / "qwen4_exp" / "manifest.json")) {
    return canonical_file(root / "sm90" / "qwen4_exp" / "manifest.json",
                          "kernel manifest");
  }
  std::vector<std::filesystem::path> candidates;
  std::error_code error;
  for (std::filesystem::directory_iterator iterator(root, error), end;
       !error && iterator != end; ++iterator) {
    if (iterator->is_directory() &&
        std::filesystem::is_regular_file(iterator->path() / "manifest.json")) {
      candidates.push_back(iterator->path() / "manifest.json");
    }
  }
  if (error || candidates.empty()) {
    throw std::runtime_error(
        "artifact package does not contain a kernel manifest: " +
        root.string());
  }
  if (candidates.size() != 1) {
    throw std::runtime_error(
        "artifact package contains multiple target manifests; pass the "
        "target directory explicitly");
  }
  return canonical_file(candidates.front(), "kernel manifest");
}

inline std::filesystem::path
find_registry(const std::filesystem::path &artifact_root,
              const std::filesystem::path &target_directory) {
  const std::vector<std::filesystem::path> directories = {
      artifact_root / "registry", artifact_root.parent_path() / "registry",
      target_directory.parent_path() / "registry",
      target_directory.parent_path().parent_path() / "registry"};
  for (const auto &directory : directories) {
    const auto candidate = directory / "models.json";
    if (std::filesystem::is_regular_file(candidate)) {
      return canonical_file(candidate, "model registry");
    }
  }
  throw std::runtime_error(
      "model registry models.json was not found next to the artifact package");
}

inline std::string required_artifact(const KernelManifest &manifest,
                                     const std::filesystem::path &directory,
                                     std::string_view filename) {
  const auto &record = manifest.resolve(filename);
  const auto alias =
      std::filesystem::absolute(KernelManifest::kernel_path(directory, record)).lexically_normal();
  (void)canonical_file(alias, "AOT artifact");
  // Keep the manifest name when deployment binds it to a user-installed wheel.
  // Rank preflight verifies this alias against the manifest, including its hash.
  return alias.string();
}

inline std::string optional_artifact(const KernelManifest &manifest,
                                     const std::filesystem::path &directory,
                                     std::string_view filename) {
  const auto found = std::find_if(
      manifest.artifacts().begin(), manifest.artifacts().end(),
      [&](const auto &record) { return record.file == filename; });
  return found == manifest.artifacts().end()
             ? std::string{}
             : required_artifact(manifest, directory, found->file);
}

inline void set_optional_environment(const char *name,
                                     std::string_view value) {
  if (value.empty()) {
    if (::unsetenv(name) != 0) {
      throw std::runtime_error(std::string("failed to clear ") + name);
    }
    return;
  }
  set_environment_variable(name, value);
}

inline void
prepend_runtime_library_path(const std::filesystem::path &directory) {
  std::string value = directory.string();
  if (const char *existing = std::getenv("LD_LIBRARY_PATH");
      existing != nullptr && *existing != '\0') {
    value += ":";
    value += existing;
  }
  set_environment_variable("LD_LIBRARY_PATH", value);
}

inline void load_global_dependency(const std::filesystem::path &path) {
  if (::dlopen(path.c_str(), RTLD_NOW | RTLD_GLOBAL) == nullptr) {
    const char *error = ::dlerror();
    throw std::runtime_error("failed to load AOT package dependency " +
                             path.string() + ": " +
                             (error == nullptr ? "unknown error" : error));
  }
}

} // namespace artifact_package_detail

// Every packaged artifact must serve the TP size: a TP-independent record (no
// rank count in its ABI) serves any; any other only its recorded size. Shape
// coverage (rank-local Triton tuning keys) is checked when kernels are bound.
inline void require_qwen_package_tensor_parallel_size(const KernelManifest &manifest,
                                                      std::int64_t tensor_parallel_size) {
  for (const auto &artifact : manifest.artifacts())
    if (!artifact.supports_tensor_parallel_size(tensor_parallel_size))
      throw std::invalid_argument(
          "Qwen4Exp package " + manifest.manifest_id() + " has no --tp-size " +
          std::to_string(tensor_parallel_size) + " build of " + artifact.file +
          " (packaged for TP" + std::to_string(artifact.tensor_parallel_size) + ")");
}

// Resolve and hash-verify the complete Qwen SM90 AOT package before CUDA
// initialization. Callers pass a package root (artifacts/), SM root
// (artifacts/sm90/), or model directory (artifacts/sm90/qwen4_exp/);
// individual shared-object paths remain internal.
inline QwenArtifactPackage
resolve_qwen_artifact_package(const std::filesystem::path &artifact_root,
                              std::size_t tensor_parallel_size) {
  using namespace artifact_package_detail;
  require_qwen_tensor_parallel_size(tensor_parallel_size);

  QwenArtifactPackage result;
  result.manifest = find_manifest(artifact_root);
  result.target_directory = result.manifest.parent_path();
  const KernelManifest manifest = KernelManifest::from_file(result.manifest);
  if (!manifest.supports_architecture("Qwen4ExpForConditionalGeneration")) {
    throw std::runtime_error(
        "kernel manifest does not support Qwen4ExpForConditionalGeneration");
  }
  if (manifest.target() != "sm90") {
    throw std::runtime_error(
        "the packaged Qwen H100 runtime requires an sm90 artifact package");
  }
  require_qwen_package_tensor_parallel_size(
      manifest, static_cast<std::int64_t>(tensor_parallel_size));
  manifest.verify_all(result.target_directory);
  result.registry = find_registry(std::filesystem::absolute(artifact_root),
                                  result.target_directory);

  // Built from the sgl-kernel sources (kernels/build/common_ops).
  result.artifacts.common_ops = required_artifact(
      manifest, result.target_directory, "libsgl_kernel_common_ops_sm90a.so");
  result.artifacts.qsa_indexer_module = required_artifact(
      manifest, result.target_directory,
      "libqvac_grid_qsa_indexer_bf16_h128_neox_sm90a.so");
  // QSA discovers the packaged TVM-FFI FA4 object beside the indexer. This
  // field is only for the legacy Torch dispatcher extension sgl_kernel::fwd.
  result.artifacts.flash_attention_ops.clear();
  (void)manifest.flashinfer_module("trtllm_comm");
  result.artifacts.trtllm_communication_module = "runtime:trtllm_comm";
  result.hyperconnection_ops = required_artifact(
      manifest, result.target_directory,
      "libqvac_grid_hyperconnection_bf16_h2560_sm90a.so");
  // The CuTe DSL modules the package compiles at run time (FA4 decode,
  // FlashInfer GDN) link NVIDIA's CuTe DSL runtime. PackageKernels loads it
  // with the first module, as for every package: QVAC_GRID_CUTE_DSL_RUNTIME
  // when set, else the installed release's copy the compile sidecar reports,
  // SHA-256 checked either way (cute_dsl_runtime.h).
  return result;
}

// Install the already-verified package for coordinator and exec'ed rank
// workers. Environment variables are an internal process transport, not part
// of the public server CLI.
inline void install_qwen_artifact_package(const QwenArtifactPackage &package) {
  using namespace artifact_package_detail;
  prepend_runtime_library_path(package.target_directory);
  set_environment_variable("QVAC_GRID_MODEL_REGISTRY", package.registry.string());
  set_environment_variable("QVAC_GRID_KERNEL_MANIFEST", package.manifest.string());
  set_environment_variable("QVAC_GRID_HYPERCONNECTION_OPS",
                  package.hyperconnection_ops.string());
  set_environment_variable("QVAC_GRID_COMMON_OPS", package.artifacts.common_ops);
  set_environment_variable("QVAC_GRID_QSA_INDEXER_MODULE",
                  package.artifacts.qsa_indexer_module);
  set_optional_environment("QVAC_GRID_FLASH_ATTN_OPS",
                           package.artifacts.flash_attention_ops);
  set_optional_environment("QVAC_GRID_FLASHINFER_TRTLLM_COMM",
                           package.artifacts.trtllm_communication_module);
}

} // namespace qvac_grid
