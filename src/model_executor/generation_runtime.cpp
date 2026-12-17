#include "qvac_grid/kernels/kernel_bundle.h"
#include "qvac_grid/model_executor/generation_runtime.h"

#include "qvac_grid/model_loader/kernel_manifest.h"
#include "qvac_grid/model_loader/model_config.h"
#include "qvac_grid/model_loader/model_registry.h"
#include "qvac_grid/model_executor/model_adapter.h"
#include "qvac_grid/utils/process_environment.h"

#include <cstdlib>
#include <algorithm>
#include <filesystem>
#include <stdexcept>
#include <utility>
#include <string>
#include <vector>

namespace qvac_grid {
namespace {

void set_runtime_number(const char* name, std::int64_t value) {
  const std::string text = std::to_string(value);
  if (::setenv(name, text.c_str(), 1) != 0)
    throw std::runtime_error(std::string("failed to set ") + name);
}

}  // namespace

std::string resolve_architecture(const std::filesystem::path& model_directory,
                                 const std::filesystem::path& artifact_directory) {
  const ModelConfig config = ModelConfig::from_model_directory(model_directory);
  if (config.architectures.empty())
    throw std::runtime_error("checkpoint does not declare an architecture");
  const ModelRegistry registry =
      ModelRegistry::from_file(find_model_registry(artifact_directory));
  return registry.resolve(config.architectures).architecture;
}

GenerationRuntimeInstance
make_generation_runtime(const ModelRuntimeContext& context) {
  context.parallel.validate_coordinator();
  if (context.model_directory.empty() || context.artifact_directory.empty())
    throw std::invalid_argument(
        "model and artifact directories are required");
  const ModelConfig config =
      ModelConfig::from_model_directory(context.model_directory);
  if (config.architectures.empty())
    throw std::runtime_error("checkpoint does not declare an architecture");

  const std::filesystem::path registry_path =
      find_model_registry(context.artifact_directory);
  const ModelRegistry registry = ModelRegistry::from_file(registry_path);
  const ModelRegistryEntry& entry = registry.resolve(config.architectures);
  auto adapter = find_model_adapter({entry.architecture});
  if (!adapter) {
    // Report an incomplete registry entry before a missing adapter.
    (void)find_registry_manifest(context.artifact_directory, entry);
    adapter = make_model_adapter(entry);
  }
  // A zero budget asks a memory-sizing runtime to derive it.
  const bool sizes_kv_from_memory = adapter->sizes_kv_cache_from_memory();
  const bool derived_budget =
      context.max_total_tokens == 0 && sizes_kv_from_memory;
  if (context.max_sequence_length <= 0 ||
      (!derived_budget && (context.max_total_tokens <= 0 ||
                           (!sizes_kv_from_memory &&
                            context.max_total_tokens <= context.max_sequence_length))))
    throw std::invalid_argument(
        "runtime token capacities are invalid");
  configure_kernel_bundle({context.backend.kernel_bundle, context.backend.kernel_bundle_record_dir,
                           context.backend.kernel_bundle_install_root});
  adapter->validate_backend_args(context.backend);
  if ((!context.backend.prefill_attention_backend.empty() ||
       !context.backend.decode_attention_backend.empty()) &&
      !adapter->supports_attention_backend_split())
    throw std::invalid_argument(
        "--prefill-attention-backend / --decode-attention-backend require "
        "this model's attention backend migration");
  const std::filesystem::path manifest_path = adapter->resolve_manifest(
      context.artifact_directory, entry, context.parallel);
  const KernelManifest manifest = KernelManifest::from_file(manifest_path);
  registry.require_startable(entry, manifest);
  adapter->validate_checkpoint(context.model_directory, context.parallel,
                               context.max_sequence_length, 0);
  adapter->validate_aot_package(manifest, context.parallel);
  manifest.verify_all(manifest_path.parent_path());
  adapter->install_package(context.artifact_directory, registry_path,
                           manifest_path, context.parallel);
  // Every package compiles its Triton, TileLang and CuTe DSL kernels at run
  // time. Each sidecar (TritonCompileOptions::defaults, in this process and
  // in rank workers) resolves its settings as flag > environment > build
  // default: a flag given here overwrites the variable; without the flag an
  // inherited variable stays in effect.
  const std::pair<const char*, const std::string*> compile_locations[] = {
      {"QVAC_GRID_TRITON_COMPILE_PYTHON", &context.backend.triton_compile_python},
      {"QVAC_GRID_TRITON_COMPILE_SGLANG_SOURCE",
       &context.backend.triton_compile_sglang_source},
      {"QVAC_GRID_TRITON_COMPILE_CACHE_DIR", &context.backend.triton_compile_cache_dir}};
  for (const auto& [name, value] : compile_locations)
    if (!value->empty()) set_environment_variable(name, *value);
  if (context.enable_torch_symm_mem && !adapter->supports_torch_symm_mem())
    throw std::invalid_argument("--enable-torch-symm-mem is not supported by the native " +
                                entry.architecture + " runtime");
  if (context.speculative_algorithm == "dspark") {
    if (context.speculative_adaptive && !adapter->supports_adaptive_speculation())
      throw std::invalid_argument("--speculative-adaptive cost states are not implemented by the native " +
                                  entry.architecture + " DSpark runtime");
    if (context.speculative_num_draft_tokens == 0)
      throw std::invalid_argument(
          "--speculative-algorithm dspark requires "
          "--speculative-num-draft-tokens");
  } else if (context.speculative_algorithm == "EAGLE") {
    if (!adapter->supports_eagle_draft())
      throw std::invalid_argument("--speculative-algorithm EAGLE is not supported by the native " +
                                  entry.architecture + " runtime");
    if (context.speculative_adaptive && !adapter->supports_adaptive_speculation())
      throw std::invalid_argument("--speculative-adaptive is not implemented by the native " +
                                  entry.architecture + " EAGLE runtime");
  } else if (context.speculative_algorithm == "DFLASH") {
    adapter->validate_dflash_target();
    if (context.speculative_adaptive)
      throw std::invalid_argument("--speculative-adaptive is not supported with DFLASH");
  } else if (context.speculative_algorithm != "NGRAM") {
    if (!context.speculative_algorithm.empty() &&
        context.speculative_algorithm != "none")
      throw std::invalid_argument(
          "--speculative-algorithm must be EAGLE, NEXTN, NGRAM, dspark, DFLASH or none");
    if (context.speculative_num_draft_tokens != 0 || context.speculative_num_steps != 0 ||
        context.speculative_eagle_topk != 0)
      throw std::invalid_argument(
          "--speculative-num-draft-tokens, --speculative-num-steps and "
          "--speculative-eagle-topk require --speculative-algorithm");
  }

  auto runtime = adapter->create_generation_runtime(context);
  if (!runtime)
    throw std::runtime_error("model adapter returned an empty runtime");
  return {entry.architecture, std::move(runtime)};
}

}  // namespace qvac_grid
