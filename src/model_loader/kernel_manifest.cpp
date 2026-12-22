#include "qvac_grid/model_loader/kernel_manifest.h"

#include "qvac_grid/utils/json.h"

#include <algorithm>
#include <cctype>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_set>

namespace qvac_grid {

bool same_sgl_kernel_jit_module(std::string_view a, std::string_view b) {
  constexpr std::string_view prefix = "sgl_kernel_jit_";
  if (a.starts_with(prefix)) a.remove_prefix(prefix.size());
  if (b.starts_with(prefix)) b.remove_prefix(prefix.size());
  return a == b;
}
namespace {

constexpr std::string_view kPinnedCommit = QVAC_GRID_KERNEL_UPSTREAM_COMMIT;
std::string read_file(const std::filesystem::path& path) {
  std::ifstream input(path, std::ios::binary | std::ios::ate);
  if (!input) throw std::runtime_error("Could not open " + path.string());
  const auto size = input.tellg();
  if (size < 0) throw std::runtime_error("Could not size " + path.string());
  std::string result(static_cast<std::size_t>(size), '\0');
  input.seekg(0);
  if (size != 0 && !input.read(result.data(), size)) {
    throw std::runtime_error("Could not read " + path.string());
  }
  return result;
}

std::vector<std::string> string_array(
    const json::Value::Object& object, std::string_view key) {
  std::vector<std::string> result;
  const auto found = object.find(key);
  if (found == object.end()) {
    throw std::runtime_error("Kernel manifest is missing field: " + std::string(key));
  }
  for (const auto& value : found->second.array()) {
    result.push_back(value.string());
  }
  return result;
}

std::string required_string(const json::Value::Object& object,
                            std::string_view key) {
  const auto found = object.find(key);
  if (found == object.end() || !found->second.is_string() ||
      found->second.string().empty()) {
    throw std::runtime_error("Kernel manifest is missing string field: " +
                             std::string(key));
  }
  return found->second.string();
}

std::string selector_value(const json::Value& value) {
  if (value.is_string()) return value.string();
  if (value.is_boolean()) return value.boolean() ? "true" : "false";
  if (value.is_number()) {
    try {
      return std::to_string(value.integer());
    } catch (const std::runtime_error&) {
      std::ostringstream output;
      output << std::setprecision(17) << value.number();
      return output.str();
    }
  }
  throw std::runtime_error(
      "Kernel selector values must be strings, numbers, or booleans");
}

}  // namespace

const RuntimeModuleRecord* KernelManifest::find_flashinfer_module(std::string_view operation) const {
  for (const auto& module : flashinfer_modules_)
    if (module.operation == operation) return &module;
  return nullptr;
}

const RuntimeModuleRecord& KernelManifest::flashinfer_module(std::string_view operation) const {
  const auto* module = find_flashinfer_module(operation);
  if (!module) throw std::runtime_error("package has no FlashInfer runtime recipe for " + std::string(operation));
  return *module;
}

std::string_view KernelManifest::runtime_sglang_commit() noexcept { return kPinnedCommit; }

KernelManifest KernelManifest::from_json(std::string_view contents) {
  const json::Value root_value = json::parse(contents);
  const auto& root = root_value.object();
  const std::int64_t format_version = root.at("format_version").integer();
  if (format_version != 1 && format_version != 2 && format_version != 3 &&
      format_version != 4) {
    throw std::runtime_error("Unsupported kernel manifest format");
  }
  KernelManifest result;
  result.format_version_ = format_version;
  result.manifest_id_ = root.at("manifest_id").string();
  result.target_ = root.at("target").string();
  result.upstream_commit_ = root.at("upstream_sglang_commit").string();
  result.architectures_ = string_array(root, "architectures");
  // A package whose Triton kernels are compiled at run time ships no Triton
  // cubins (docs/ARCHITECTURE.md, Triton kernels).
  if (const auto runtime = root.find("triton_runtime_compile"); runtime != root.end())
    result.triton_runtime_compile_ = runtime->second.boolean();
  // One package per SASS target ("sm<major><minor>"); whether it matches the
  // GPU is checked when the package's kernels are opened on a device.
  const bool supported_target =
      result.target_.size() > 2 && result.target_.compare(0, 2, "sm") == 0 &&
      std::all_of(result.target_.begin() + 2, result.target_.end(),
                  [](unsigned char c) { return std::isdigit(c) != 0; });
  if (result.manifest_id_.empty() || !supported_target ||
      result.upstream_commit_ != kPinnedCommit ||
      result.architectures_.empty()) {
    throw std::runtime_error("Kernel manifest is not compatible with the pinned runtime");
  }
  if (const auto modules = root.find("flashinfer_modules"); modules != root.end()) {
    if (!result.triton_runtime_compile_)
      throw std::runtime_error("FlashInfer runtime recipes require the compile sidecar (triton_runtime_compile)");
    std::unordered_set<std::string> operations;
    for (const auto& value : modules->second.array()) {
      const auto& item = value.object();
      RuntimeModuleRecord module;
      module.operation = required_string(item, "operation");
      module.recipe_sha256 = required_string(item, "recipe_sha256");
      module.abi_kind = required_string(item, "abi_kind");
      module.entrypoints = string_array(item, "entrypoints");
      if (!operations.insert(module.operation).second || module.entrypoints.empty() ||
          module.recipe_sha256.size() != 64 ||
          !std::all_of(module.recipe_sha256.begin(), module.recipe_sha256.end(),
                       [](unsigned char c) { return std::isxdigit(c); }) ||
          (module.abi_kind != "tvm_ffi_safe_call" && module.abi_kind != "cuda_driver"))
        throw std::runtime_error("invalid or duplicate FlashInfer runtime recipe: " + module.operation);
      if (const auto selectors = item.find("selectors"); selectors != item.end())
        for (const auto& [key, value] : selectors->second.object())
          module.selectors.emplace(key, selector_value(value));
      result.flashinfer_modules_.push_back(std::move(module));
    }
  }
  std::unordered_set<std::string> files;
  for (const auto& value : root.at("kernels").array()) {
    const auto& item = value.object();
    KernelArtifactRecord artifact;
    artifact.file = item.at("file").string();
    if (artifact.file.find("flashinfer") != std::string::npos)
      throw std::runtime_error("FlashInfer binaries must not be packaged: " + artifact.file +
                               "; migrate this manifest to runtime recipes");
    artifact.sha256 = item.at("sha256").string();
    artifact.bytes = static_cast<std::uint64_t>(item.at("bytes").integer());
    if (const auto shared = item.find("shared"); shared != item.end())
      artifact.shared = shared->second.boolean();
    const auto symbol = item.find("symbol");
    if (symbol != item.end() && !symbol->second.is_null()) {
      artifact.symbol = symbol->second.string();
    }
    if (format_version >= 2) {
      artifact.operation = required_string(item, "semantic_operation");
      if (result.find_flashinfer_module(artifact.operation))
        throw std::runtime_error("FlashInfer operation also has a packaged binary: " + artifact.operation);
      artifact.architecture = required_string(item, "architecture");
      artifact.sm_target = required_string(item, "sm_target");
      artifact.dtype = required_string(item, "dtype");
      artifact.tensor_parallel_size =
          item.at("tensor_parallel_size").integer();
      artifact.forward_mode = required_string(item, "forward_mode");
      const auto selector = item.find("selectors");
      if (selector != item.end()) {
        for (const auto& [key, value] : selector->second.object()) {
          if (key.empty())
            throw std::runtime_error("Kernel selector name is empty");
          artifact.selectors.emplace(key, selector_value(value));
        }
      }
      const auto optional_integer = [&](std::string_view key) {
        const auto found = item.find(key);
        return found == item.end() ? std::int64_t{} : found->second.integer();
      };
      artifact.num_warps = optional_integer("num_warps");
      artifact.num_ctas = optional_integer("num_ctas");
      artifact.dynamic_shared_bytes = optional_integer("dynamic_shared_bytes");
      const auto launch_pdl = item.find("launch_pdl");
      artifact.launch_pdl =
          launch_pdl != item.end() && launch_pdl->second.boolean();
      if (format_version >= 3) {
        artifact.abi_kind = required_string(item, "abi_kind");
        artifact.entrypoints = string_array(item, "entrypoints");
        artifact.argument_layout = string_array(item, "argument_layout");
        artifact.grid_rule = required_string(item, "grid_rule");
        artifact.block_rule = required_string(item, "block_rule");
        artifact.workspace_rule = required_string(item, "workspace_rule");
        artifact.source_sha256 = required_string(item, "source_sha256");
        artifact.instantiation_sha256 =
            required_string(item, "instantiation_sha256");
        if (format_version >= 4) {
          artifact.instantiation_arguments =
              string_array(item, "instantiation_arguments");
          artifact.threads_per_block =
              item.at("threads_per_block").integer();
          artifact.cluster_size = item.at("cluster_size").integer();
        }
      }
      if (artifact.tensor_parallel_size <= 0 ||
          artifact.sm_target != result.target_ ||
          !result.supports_architecture(artifact.architecture)) {
        throw std::runtime_error(
            "Kernel v2 record is inconsistent with its manifest");
      }
    }
    const std::filesystem::path relative(artifact.file);
    if (artifact.file.empty() || relative.has_parent_path() ||
        artifact.sha256.size() != 64 || artifact.bytes == 0 ||
        // A shared record's hash is a path component: lowercase hex only.
        (artifact.shared &&
         !std::all_of(artifact.sha256.begin(), artifact.sha256.end(), [](char c) {
           return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
         })) ||
        !files.insert(artifact.file).second) {
      throw std::runtime_error("Invalid or duplicate kernel artifact record");
    }
    artifact.artifact_id = result.manifest_id_ + "/" + artifact.file;
    result.artifacts_.push_back(std::move(artifact));
  }
  if (result.artifacts_.empty()) throw std::runtime_error("Kernel manifest is empty");
  if (const auto data = root.find("data_files"); data != root.end()) {
    for (const auto& value : data->second.array()) {
      const auto& item = value.object();
      PackageDataFile file{required_string(item, "name"),
                           required_string(item, "file"),
                           required_string(item, "sha256"),
                           static_cast<std::uint64_t>(item.at("bytes").integer())};
      const std::filesystem::path relative(file.file);
      if (relative.has_parent_path() || file.sha256.size() != 64 ||
          file.bytes == 0 || !files.insert(file.file).second) {
        throw std::runtime_error("Invalid or duplicate package data file record");
      }
      result.data_files_.push_back(std::move(file));
    }
  }
  return result;
}

KernelManifest KernelManifest::from_file(const std::filesystem::path& path) {
  return from_json(read_file(path));
}

bool KernelManifest::supports_architecture(std::string_view architecture) const {
  return std::find(architectures_.begin(), architectures_.end(), architecture) !=
         architectures_.end();
}

const KernelArtifactRecord& KernelManifest::resolve(std::string_view file) const {
  const auto found = std::find_if(
      artifacts_.begin(), artifacts_.end(), [&](const auto& artifact) {
        return artifact.file == file;
      });
  if (found == artifacts_.end()) {
    throw std::runtime_error("AOT artifact is absent from manifest: " + std::string(file));
  }
  return *found;
}

const KernelArtifactRecord&
KernelManifest::resolve_exact(const KernelSelection& selection) const {
  if (format_version_ < 2) {
    throw std::runtime_error(
        "Semantic AOT resolution requires a format-version-2-or-newer manifest");
  }
  if (selection.operation.empty() || selection.architecture.empty() ||
      selection.sm_target.empty() || selection.dtype.empty() ||
      selection.tensor_parallel_size <= 0 || selection.forward_mode.empty()) {
    throw std::invalid_argument("AOT selection key is incomplete");
  }
  const KernelArtifactRecord* match = nullptr;
  for (const auto& artifact : artifacts_) {
    auto selectors = artifact.selectors;
    selectors.erase("tp_independent");
    auto requested = selection.selectors;
    requested.erase("tp_independent");
    if (artifact.operation != selection.operation ||
        artifact.architecture != selection.architecture ||
        artifact.sm_target != selection.sm_target ||
        artifact.dtype != selection.dtype ||
        !artifact.supports_tensor_parallel_size(selection.tensor_parallel_size) ||
        artifact.forward_mode != selection.forward_mode ||
        selectors != requested) {
      continue;
    }
    if (match != nullptr) {
      throw std::runtime_error("Ambiguous exact AOT specialization: " +
                               selection.operation);
    }
    match = &artifact;
  }
  if (match == nullptr) {
    std::string selectors;
    for (const auto& [name, value] : selection.selectors)
      selectors += ", " + name + "=" + value;
    throw std::runtime_error(
        "No exact AOT specialization for operation=" + selection.operation +
        ", architecture=" + selection.architecture +
        ", target=" + selection.sm_target +
        ", dtype=" + selection.dtype +
        ", tp=" + std::to_string(selection.tensor_parallel_size) +
        ", mode=" + selection.forward_mode + selectors);
  }
  return *match;
}

const KernelArtifactRecord& KernelManifest::resolve_cache_artifact(
    std::string_view architecture, std::string_view sm_target,
    std::int64_t tensor_parallel_size, std::string_view cache_family,
    std::string_view cache_key) const {
  if (format_version_ < 2) {
    throw std::runtime_error(
        "AOT cache resolution requires a format-version-2-or-newer manifest");
  }
  if (architecture.empty() || sm_target.empty() ||
      tensor_parallel_size <= 0 || cache_family.empty() || cache_key.empty()) {
    throw std::invalid_argument("AOT cache selection key is incomplete");
  }
  const KernelArtifactRecord* match = nullptr;
  for (const auto& artifact : artifacts_) {
    const auto family = artifact.selectors.find("cache_family");
    const auto key = artifact.selectors.find("cache_key");
    if (artifact.architecture != architecture ||
        artifact.sm_target != sm_target ||
        !artifact.supports_tensor_parallel_size(tensor_parallel_size) ||
        family == artifact.selectors.end() || family->second != cache_family ||
        key == artifact.selectors.end() || key->second != cache_key) {
      continue;
    }
    if (match != nullptr) {
      throw std::runtime_error("Ambiguous AOT cache identity: " +
                               std::string(cache_key));
    }
    match = &artifact;
  }
  if (match == nullptr) {
    throw std::runtime_error(
        "No exact AOT artifact for family=" +
        std::string(cache_family) + ", cache_key=" + std::string(cache_key) +
        ", architecture=" + std::string(architecture) + ", target=" +
        std::string(sm_target) + ", tp=" +
        std::to_string(tensor_parallel_size));
  }
  return *match;
}

void KernelManifest::validate_production_abi() const {
  if (format_version_ < 3) {
    throw std::runtime_error(
        "Production AOT ABI validation requires manifest format-version-3");
  }
  constexpr std::array<std::string_view, 6> supported_abis = {
      "tvm_ffi_safe_call", "triton_cuda_driver", "deep_gemm_cuda_driver",
      "c10_dispatcher", "native_runtime_dependency", "native_cuda_driver"};
  for (const auto& artifact : artifacts_) {
    const bool supported = std::find(supported_abis.begin(),
                                     supported_abis.end(),
                                     artifact.abi_kind) != supported_abis.end();
    if (!supported || artifact.entrypoints.empty() ||
        artifact.argument_layout.empty() || artifact.grid_rule.empty() ||
        artifact.block_rule.empty() || artifact.workspace_rule.empty() ||
        artifact.source_sha256.size() != 64 ||
        artifact.instantiation_sha256.size() != 64) {
      throw std::runtime_error(
          "Incomplete or unsupported production AOT ABI record: " +
          artifact.file);
    }
    if (artifact.symbol != artifact.entrypoints.front()) {
      throw std::runtime_error(
          "AOT primary symbol does not match its first entrypoint: " +
          artifact.file);
    }
    if (artifact.abi_kind == "tvm_ffi_safe_call") {
      if (artifact.file.ends_with(".cubin")) {
        throw std::runtime_error(
            "TVM-FFI record points to a cubin: " + artifact.file);
      }
      for (const auto& entrypoint : artifact.entrypoints) {
        if (!entrypoint.starts_with("__tvm_ffi_")) {
          throw std::runtime_error(
              "TVM-FFI record contains a non-safe-call symbol: " +
              artifact.file);
        }
      }
    } else if (artifact.abi_kind == "c10_dispatcher") {
      if (!artifact.file.ends_with(".so")) {
        throw std::runtime_error(
            "C10 dispatcher record is not a shared object: " + artifact.file);
      }
      for (const auto& entrypoint : artifact.entrypoints) {
        // The operator namespaces packaged as C10 libraries: sgl-kernel, the
        // separate FA3 wheel, and FlashMLA's `_C_legacy`.
        if (!entrypoint.starts_with("sgl_kernel::") &&
            !entrypoint.starts_with("sgl_fa3::") &&
            !entrypoint.starts_with("flash_mla_legacy::")) {
          throw std::runtime_error(
              "C10 dispatcher record contains an unqualified operator: " +
              artifact.file);
        }
      }
    } else if (artifact.abi_kind == "native_runtime_dependency") {
      if (!artifact.file.ends_with(".so")) {
        throw std::runtime_error(
            "Native runtime dependency is not a shared object: " +
            artifact.file);
      }
    } else if (!artifact.file.ends_with(".cubin")) {
      throw std::runtime_error(
          "CUDA Driver ABI record does not point to a cubin: " +
          artifact.file);
    }
    if (format_version_ >= 4) {
      if (artifact.threads_per_block < 0 || artifact.cluster_size <= 0 ||
          (artifact.abi_kind != "tvm_ffi_safe_call" &&
           artifact.abi_kind != "c10_dispatcher" &&
           artifact.abi_kind != "native_runtime_dependency" &&
           (artifact.threads_per_block == 0 ||
            artifact.instantiation_arguments.empty()))) {
        throw std::runtime_error(
            "Incomplete executable AOT launch metadata: " + artifact.file);
      }
    }
  }
}

namespace {

void verify_file(const std::filesystem::path& path, std::uint64_t expected_bytes,
                 const std::string& expected_sha256) {
  std::error_code error;
  const auto bytes = std::filesystem::file_size(path, error);
  if (error || bytes != expected_bytes) {
    throw std::runtime_error("AOT artifact size mismatch: " + path.string());
  }
  if (sha256_file(path) != expected_sha256) {
    throw std::runtime_error("AOT artifact SHA-256 mismatch: " + path.string());
  }
}

}  // namespace

const PackageDataFile& KernelManifest::data_file(std::string_view name) const {
  for (const auto& file : data_files_) {
    if (file.name == name) return file;
  }
  throw std::runtime_error("AOT package has no data file named " +
                           std::string(name));
}

std::filesystem::path KernelManifest::kernel_path(
    const std::filesystem::path& artifact_directory,
    const KernelArtifactRecord& artifact) {
  if (!artifact.shared) return artifact_directory / artifact.file;
  return artifact_directory / ".." / kSharedKernelDirectory / artifact.sha256 /
         artifact.file;
}

void KernelManifest::verify_all(
    const std::filesystem::path& artifact_directory) const {
  for (const auto& artifact : artifacts_) {
    verify_file(kernel_path(artifact_directory, artifact), artifact.bytes,
                artifact.sha256);
  }
  for (const auto& file : data_files_) {
    verify_file(artifact_directory / file.file, file.bytes, file.sha256);
  }
}

}  // namespace qvac_grid
