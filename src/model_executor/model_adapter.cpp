#include "qvac_grid/model_executor/model_adapter.h"

#include "qvac_grid/utils/process_environment.h"

#include <algorithm>
#include <cstdlib>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace qvac_grid {
namespace {

std::filesystem::path find_model_registry_impl(
    const std::filesystem::path& artifact_root) {
  const auto root = std::filesystem::absolute(artifact_root);
  const std::vector<std::filesystem::path> candidates = {
      root / "registry" / "models.json",
      root.parent_path() / "registry" / "models.json",
      root.parent_path().parent_path() / "registry" / "models.json",
      root.parent_path().parent_path().parent_path() / "registry" / "models.json"};
  for (const auto& candidate : candidates) {
    if (std::filesystem::is_regular_file(candidate))
      return std::filesystem::canonical(candidate);
  }
  throw std::runtime_error(
      "bundled model registry was not found next to the artifact package");
}

bool entry_lists_manifest(const ModelRegistryEntry& entry,
                          std::string_view manifest_id) {
  return entry.aot_manifest_id == manifest_id ||
         std::find(entry.aot_manifest_ids.begin(),
                   entry.aot_manifest_ids.end(), manifest_id) !=
             entry.aot_manifest_ids.end();
}

// Several packages of one architecture (for example a TP4 and a TP8 package
// of one target) may share an artifact root; a positive tensor_parallel_size
// then keeps the one whose every record serves that TP size.
std::filesystem::path find_registry_manifest_impl(
    const std::filesystem::path& artifact_root,
    const ModelRegistryEntry& entry, std::int64_t tensor_parallel_size) {
  if (entry.native_status != NativeModelStatus::Complete ||
      entry.aot_manifest_id.empty()) {
    throw std::runtime_error(
        "Model architecture is recognized but has no complete AOT manifest: " +
        entry.architecture);
  }
  const auto root = std::filesystem::absolute(artifact_root);
  std::vector<std::filesystem::path> candidates;
  if (std::filesystem::is_regular_file(root / "manifest.json"))
    candidates.push_back(root / "manifest.json");
  std::error_code error;
  for (std::filesystem::recursive_directory_iterator iterator(root, error), end;
       !error && iterator != end; ++iterator) {
    if (iterator.depth() > 3) {
      iterator.disable_recursion_pending();
      continue;
    }
    if (iterator->is_regular_file() &&
        iterator->path().filename() == "manifest.json")
      candidates.push_back(iterator->path());
  }
  if (error)
    throw std::runtime_error("could not inspect artifact package: " +
                             error.message());

  std::vector<std::filesystem::path> selected, serving;
  for (const auto& candidate : candidates) {
    const auto canonical_candidate = std::filesystem::canonical(candidate);
    if (std::find(selected.begin(), selected.end(), canonical_candidate) != selected.end())
      continue;
    const KernelManifest manifest = KernelManifest::from_file(candidate);
    if (!entry_lists_manifest(entry, manifest.manifest_id()) ||
        !manifest.supports_architecture(entry.architecture))
      continue;
    selected.push_back(canonical_candidate);
    const auto& records = manifest.artifacts();
    if (tensor_parallel_size > 0 &&
        std::all_of(records.begin(), records.end(), [&](const auto& record) {
          return record.supports_tensor_parallel_size(tensor_parallel_size);
        }))
      serving.push_back(canonical_candidate);
  }
  if (selected.empty())
    throw std::runtime_error(
        "artifact package has no registry-declared manifest for " +
        entry.architecture);
  if (selected.size() > 1 && tensor_parallel_size > 0) {
    if (serving.empty())
      throw std::runtime_error("artifact package has no manifest for " + entry.architecture +
                               " at TP" + std::to_string(tensor_parallel_size));
    selected = serving;
  }
  if (selected.size() > 1)
    throw std::runtime_error(
        "artifact package contains multiple compatible manifests for " +
        entry.architecture);
  return selected.front();
}

void reject_backend_arg(std::string_view flag, std::string_view value, std::string_view architecture) {
  throw std::invalid_argument(std::string(flag) + " " + std::string(value) +
                              " is not supported by the native " + std::string(architecture) +
                              " runtime");
}

std::string number_text(double value) {
  std::ostringstream text;
  text << value;
  return text.str();
}

}  // namespace

void ModelAdapter::validate_backend_args(const RuntimeBackendArgs& args) const {
  const auto check = [&](std::string_view flag, const std::string& value) {
    if (!value.empty() && value != "auto") reject_backend_arg(flag, value, architecture());
  };
  check("--kv-cache-dtype", args.kv_cache_dtype);
  check("--attention-backend", args.attention_backend);
  check("--linear-attn-backend", args.linear_attn_backend);
  check("--linear-attn-prefill-backend", args.linear_attn_prefill_backend);
  check("--linear-attn-decode-backend", args.linear_attn_decode_backend);
  check("--linear-attn-verify-backend", args.linear_attn_verify_backend);
  check("--mamba-ssm-dtype", args.mamba_ssm_dtype);
  check("--mamba-scheduler-strategy", args.mamba_scheduler_strategy);
  check("--mamba-radix-cache-strategy", args.mamba_radix_cache_strategy);
  check("--fp4-gemm-backend", args.fp4_gemm_backend);
  check("--fp8-gemm-backend", args.fp8_gemm_backend);
  check("--moe-runner-backend", args.moe_runner_backend);
  check("--speculative-moe-runner-backend", args.speculative_moe_runner_backend);
  check("--quantization", args.quantization);
  if (args.page_size != 0) reject_backend_arg("--page-size", std::to_string(args.page_size), architecture());
  if (args.mamba_full_memory_ratio != 0.0)
    reject_backend_arg("--mamba-full-memory-ratio", number_text(args.mamba_full_memory_ratio),
                       architecture());
  if (args.mamba_track_interval != 0)
    reject_backend_arg("--mamba-track-interval", std::to_string(args.mamba_track_interval),
                       architecture());
  if (args.max_mamba_cache_size != 0)
    reject_backend_arg("--max-mamba-cache-size", std::to_string(args.max_mamba_cache_size),
                       architecture());
  if (args.random_seed) reject_backend_arg("--random-seed", std::to_string(*args.random_seed), architecture());
  if (!args.sampling_backend.empty())
    reject_backend_arg("--sampling-backend", args.sampling_backend, architecture());
  if (args.enable_deterministic_inference)
    reject_backend_arg("--enable-deterministic-inference", "true", architecture());
  if (args.enforce_disable_flashinfer_allreduce_fusion)
    reject_backend_arg("--enforce-disable-flashinfer-allreduce-fusion", "true", architecture());
}

void ModelAdapter::validate_dflash_target() const {
  if (!supports_dflash_target()) throw std::invalid_argument(dflash_target_refusal());
}

std::string ModelAdapter::dflash_target_refusal() const {
  return "Model " + std::string(model_class_name()) +
         " implements neither set_dspark_layers_to_capture nor "
         "set_dflash_layers_to_capture, one of which is required for DFLASH/DSPARK.";
}

std::filesystem::path ModelAdapter::resolve_manifest(
    const std::filesystem::path& artifact_directory,
    const ModelRegistryEntry& entry, const ParallelConfig& parallel) const {
  return find_registry_manifest_impl(artifact_directory, entry, parallel.tp_size);
}

void ModelAdapter::install_package(const std::filesystem::path&,
                                   const std::filesystem::path& registry_path,
                                   const std::filesystem::path& manifest_path,
                                   const ParallelConfig&) const {
  set_environment_variable("QVAC_GRID_MODEL_REGISTRY",
                                           registry_path.string());
  set_environment_variable("QVAC_GRID_KERNEL_MANIFEST",
                                           manifest_path.string());
}

std::unique_ptr<ModelAdapter> find_model_adapter(
    const std::vector<std::string>& architectures) {
  for (const auto& architecture : architectures) {
    for (const auto& entry : model_adapter_entries()) {
      if (entry.architecture == architecture) return entry.construct();
    }
  }
  return nullptr;
}

std::unique_ptr<ModelAdapter>
find_model_adapter_by_factory_id(std::string_view runtime_factory_id) {
  for (const auto& entry : model_adapter_entries()) {
    auto adapter = entry.construct();
    if (adapter->runtime_factory_id() == runtime_factory_id) return adapter;
  }
  return nullptr;
}

std::unique_ptr<ModelAdapter> make_model_adapter(std::string_view architecture) {
  if (auto adapter = find_model_adapter({std::string(architecture)}))
    return adapter;
  throw std::runtime_error(
      "No native model adapter is implemented for registry architecture: " +
      std::string(architecture));
}

std::unique_ptr<ModelAdapter>
make_model_adapter(const ModelRegistryEntry& entry) {
  return make_model_adapter(entry.architecture);
}

std::filesystem::path
find_model_registry(const std::filesystem::path& artifact_root) {
  return find_model_registry_impl(artifact_root);
}

std::filesystem::path
find_registry_manifest(const std::filesystem::path& artifact_root,
                       const ModelRegistryEntry& entry,
                       std::int64_t tensor_parallel_size) {
  return find_registry_manifest_impl(artifact_root, entry, tensor_parallel_size);
}

}  // namespace qvac_grid
