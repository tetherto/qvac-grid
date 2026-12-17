// GlmMoeDsaForCausalLM adapter, registry and package contract (CPU).
// Runs from the source tree (WORKING_DIRECTORY) for the committed registry.
// Usage: [MANIFEST], the built sm103/glm_moe_dsa package.

#include "qvac_grid/model_loader/kernel_manifest.h"
#include "qvac_grid/model_executor/model_adapter.h"
#include "qvac_grid/model_loader/model_registry.h"
#include "qvac_grid/models/glm_moe_dsa/glm_moe_dsa_config.h"
#include "qvac_grid/model_executor/serving_model_adapter.h"
#include "qvac_grid/entrypoints/server_args.h"

#include <iostream>
#include <stdexcept>

using namespace qvac_grid;

namespace {
void require(bool ok, const std::string& what) {
  if (!ok) throw std::runtime_error(what);
}
template <class F> bool rejects(F&& f) {
  try { f(); } catch (const std::invalid_argument&) { return true; }
  return false;
}
}  // namespace

int main(int argc, char** argv) {
  try {
    auto adapter = make_model_adapter("GlmMoeDsaForCausalLM");
    require(adapter && adapter->architecture() == "GlmMoeDsaForCausalLM", "adapter is not registered");
    require(adapter->runtime_factory_id() == "glm_moe_dsa", "runtime factory id");
    require(adapter->rank_worker_factory() != nullptr, "rank worker factory");
    require(adapter->sizes_kv_cache_from_memory() && adapter->derives_context_length(),
            "memory and context defaults");
    require(find_model_adapter_by_factory_id("glm_moe_dsa") != nullptr, "factory id lookup");
    require(make_serving_model_adapter("GlmMoeDsaForCausalLM", {})->architecture() ==
                "GlmMoeDsaForCausalLM", "serving adapter");

    // Attention DP (--attn-dp-size) with NEXTN; HiCache and DFLASH refused.
    require(adapter->supports_attention_data_parallel(), "attention DP");
    ServerArgs dp_args;
    dp_args.speculative_algorithm = "EAGLE";
    require(adapter->supports_attention_data_parallel_speculation(dp_args), "DP NEXTN");
    dp_args.enable_hierarchical_cache = true;
    require(!adapter->supports_attention_data_parallel_speculation(dp_args), "DP NEXTN with HiCache accepted");
    dp_args.enable_hierarchical_cache = false;
    dp_args.speculative_algorithm = "DFLASH";
    require(!adapter->supports_attention_data_parallel_speculation(dp_args), "DP DFLASH accepted");

    // Backend flags: the DSA/FP8 resolution accepted, others refused.
    RuntimeBackendArgs args;
    adapter->validate_backend_args(args);
    args.kv_cache_dtype = "fp8_e4m3"; args.attention_backend = "dsa";
    args.moe_runner_backend = "flashinfer_trtllm";
    adapter->validate_backend_args(args);
    auto bad = args; bad.moe_runner_backend = "marlin";
    require(rejects([&] { adapter->validate_backend_args(bad); }), "marlin MoE accepted");
    bad = args; bad.attention_backend = "fa3";
    require(rejects([&] { adapter->validate_backend_args(bad); }), "fa3 attention accepted");
    bad = args; bad.enable_deterministic_inference = true;
    require(rejects([&] { adapter->validate_backend_args(bad); }), "deterministic DSA accepted");

    // Device resolution on SM103 and SM90.
    GlmMoeDsaRuntimeConfig sm103;
    resolve_glm_moe_dsa_device_config(sm103, GlmMoeDsaConfig{}, RuntimeBackendArgs{}, 10, 3);
    require(sm103.kv_cache_dtype == "fp8_e4m3" && sm103.dsa_prefill_backend == "trtllm" &&
            sm103.dsa_decode_backend == "trtllm" && sm103.moe_runner_backend == "flashinfer_trtllm",
            "SM103 DSA/MoE defaults");
    GlmMoeDsaRuntimeConfig sm90;
    require(rejects([&] { resolve_glm_moe_dsa_device_config(sm90, GlmMoeDsaConfig{}, RuntimeBackendArgs{}, 9, 0); }),
            "SM90 FP8 MoE (no flashinfer_trtllm) must be refused by name");

    if (argc < 2) {
      std::cout << "GlmMoeDsa adapter passes (no package given)\n";
      return 0;
    }
    // The built package: registry-discoverable and accepted for TP4 and TP8
    // without any GPU-architecture branch.
    const auto manifest = KernelManifest::from_file(argv[1]);
    const auto registry = ModelRegistry::from_file("registry/models.json");
    registry.require_startable(registry.resolve({"GlmMoeDsaForCausalLM"}), manifest);
    adapter->validate_aot_package(manifest, ParallelConfig::local_tensor_parallel({0, 1, 2, 3}));
    adapter->validate_aot_package(manifest, ParallelConfig::local_tensor_parallel({0, 1, 2, 3, 4, 5, 6, 7}));
    std::cout << "GlmMoeDsa adapter, registry and package pass\n";
  } catch (const std::exception& e) {
    std::cerr << "FAIL: " << e.what() << '\n';
    return 1;
  }
  return 0;
}
