#pragma once

#include "qvac_grid/common/sha256.h"

#include <cstdint>
#include <filesystem>
#include <map>
#include <string>
#include <string_view>
#include <vector>

namespace qvac_grid {

struct KernelArtifactRecord {
  // Stable runtime identity, derived as <manifest-id>/<packaged-file>.
  std::string artifact_id;
  std::string file;
  std::string sha256;
  std::uint64_t bytes{};
  // The file is stored once for every package of the target, in
  // <target>/_shared/<sha256>/<file>, instead of in the package directory
  // (kernel_path). Its identity, hash and size checks are unchanged.
  bool shared{};
  std::string symbol;
  // Manifest-v3 invocation contract. These fields are emitted from the isolated
  // JIT cache at release time and are sufficient to bind the artifact without
  // importing Python or rediscovering its ABI at serving startup.
  std::string abi_kind;
  std::vector<std::string> entrypoints;
  std::vector<std::string> argument_layout;
  std::string grid_rule;
  std::string block_rule;
  std::string workspace_rule;
  std::string source_sha256;
  std::string instantiation_sha256;
  // Manifest-v4 records the compile-time template arguments and the exact
  // CUDA parameter ABI extracted from the emitted kernel source. Serving uses
  // these values to construct launch metadata; it never reparses source or
  // guesses a specialization.
  std::vector<std::string> instantiation_arguments;
  std::int64_t threads_per_block{};
  std::int64_t cluster_size{1};
  // Manifest-v2 semantic identity. Empty fields identify a legacy-v1 record,
  // which remains addressable only by its exact packaged file name.
  std::string operation;
  std::string architecture;
  std::string sm_target;
  std::string dtype;
  std::int64_t tensor_parallel_size{};
  [[nodiscard]] bool supports_tensor_parallel_size(std::int64_t size) const {
    const auto independent = selectors.find("tp_independent");
    return size > 0 && (tensor_parallel_size == size ||
           (independent != selectors.end() && independent->second == "true"));
  }
  std::string forward_mode;
  std::map<std::string, std::string, std::less<>> selectors;
  std::int64_t num_warps{};
  std::int64_t num_ctas{};
  std::int64_t dynamic_shared_bytes{};
  bool launch_pdl{};
};

// A runtime recipe fixed by its SHA-256; no executable file is shipped in the
// package.
struct RuntimeModuleRecord {
  std::string operation;
  std::string recipe_sha256;
  std::string abi_kind;
  std::vector<std::string> entrypoints;
  std::map<std::string, std::string, std::less<>> selectors;
};

struct KernelSelection {
  std::string operation;
  std::string architecture;
  std::string sm_target;
  std::string dtype;
  std::int64_t tensor_parallel_size{};
  std::string forward_mode;
  std::map<std::string, std::string, std::less<>> selectors;
};

// A non-executable file shipped with a package (for example recorded autotuner
// choices), verified like an artifact.
struct PackageDataFile {
  std::string name;
  std::string file;
  std::string sha256;
  std::uint64_t bytes{};
};

// JIT cache packages name sgl-kernel JIT modules
// "sgl_kernel_jit_<id>"; kernels/specs packages use the bare <id>.
// True when both names refer to the same module.
[[nodiscard]] bool same_sgl_kernel_jit_module(std::string_view a, std::string_view b);

class KernelManifest final {
 public:
  // Exact dependency-profile identity of this build, never an allow-list.
  [[nodiscard]] static std::string_view runtime_sglang_commit() noexcept;
  [[nodiscard]] static KernelManifest from_json(std::string_view contents);
  [[nodiscard]] static KernelManifest from_file(
      const std::filesystem::path& path);

  [[nodiscard]] const std::string& manifest_id() const noexcept {
    return manifest_id_;
  }
  [[nodiscard]] std::int64_t format_version() const noexcept {
    return format_version_;
  }
  // Packaged SASS target, "sm<major><minor>": for example "sm90" (H100),
  // "sm120" (RTX 5090) or "sm121" (DGX Spark GB10).
  [[nodiscard]] const std::string& target() const noexcept { return target_; }
  // The package's Triton kernels are compiled at run time (no Triton cubins).
  [[nodiscard]] bool triton_runtime_compile() const noexcept { return triton_runtime_compile_; }
  [[nodiscard]] const std::vector<RuntimeModuleRecord>& flashinfer_modules() const noexcept { return flashinfer_modules_; }
  [[nodiscard]] const RuntimeModuleRecord* find_flashinfer_module(std::string_view operation) const;
  [[nodiscard]] const RuntimeModuleRecord& flashinfer_module(std::string_view operation) const;
  [[nodiscard]] const std::string& upstream_commit() const noexcept {
    return upstream_commit_;
  }
  [[nodiscard]] const std::vector<std::string>& architectures() const noexcept {
    return architectures_;
  }
  [[nodiscard]] const std::vector<KernelArtifactRecord>& artifacts() const noexcept {
    return artifacts_;
  }
  [[nodiscard]] const std::vector<PackageDataFile>& data_files() const noexcept {
    return data_files_;
  }
  // The data file registered under name; throws if the package has none.
  [[nodiscard]] const PackageDataFile& data_file(std::string_view name) const;
  [[nodiscard]] bool supports_architecture(
      std::string_view architecture) const;
  [[nodiscard]] const KernelArtifactRecord& resolve(
      std::string_view file) const;
  // Manifest-v2 lookup is deliberately exact. A missing TP, SM, dtype,
  // forward-mode, or shape/bucket specialization is a startup error; a kernel
  // from another topology is never substituted.
  [[nodiscard]] const KernelArtifactRecord& resolve_exact(
      const KernelSelection& selection) const;
  [[nodiscard]] const KernelArtifactRecord& resolve_cache_artifact(
      std::string_view architecture, std::string_view sm_target,
      std::int64_t tensor_parallel_size, std::string_view cache_family,
      std::string_view cache_key) const;
  // Checks the complete production invocation contract without loading a
  // shared object or initializing CUDA. This must run in the coordinator
  // before worker processes are spawned.
  void validate_production_abi() const;
  void verify_all(const std::filesystem::path& artifact_directory) const;
  // Directory, next to a target's package directories, that holds the kernel
  // files several packages of the target list.
  static constexpr std::string_view kSharedKernelDirectory = "_shared";
  // Where the kernel file of `artifact` is for the package in
  // `artifact_directory`: <package>/<file>, or for a shared record
  // <package>/../_shared/<sha256>/<file>.
  [[nodiscard]] static std::filesystem::path kernel_path(
      const std::filesystem::path& artifact_directory,
      const KernelArtifactRecord& artifact);

 private:
  std::vector<RuntimeModuleRecord> flashinfer_modules_;
  std::int64_t format_version_{};
  std::string manifest_id_;
  std::string target_;
  bool triton_runtime_compile_ = false;
  std::string upstream_commit_;
  std::vector<std::string> architectures_;
  std::vector<KernelArtifactRecord> artifacts_;
  std::vector<PackageDataFile> data_files_;
};

}  // namespace qvac_grid
