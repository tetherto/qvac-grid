#include "qvac_grid/model_executor/model_adapter.h"
#include "qvac_grid/model_loader/model_config.h"
#include "qvac_grid/model_loader/model_registry.h"

#include <iostream>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>

int main(int argc, char** argv) {
  try {
    if (argc == 4 && std::string_view(argv[1]) == "--package-only") {
      const auto registry = qvac_grid::ModelRegistry::from_file(argv[3]);
      auto adapter = qvac_grid::make_model_adapter(
          registry.resolve({"DeepseekV4ForCausalLM"}));
      const auto manifest = qvac_grid::KernelManifest::from_file(argv[2]);
      const auto parallel =
          qvac_grid::ParallelConfig::local_tensor_parallel({0, 1, 2, 3});
      adapter->validate_aot_package(manifest, parallel);
      bool rejected = false;
      try {
        adapter->validate_aot_package(manifest,
            qvac_grid::ParallelConfig::local_tensor_parallel({0, 1}));
      } catch (const std::runtime_error&) { rejected = true; }
      if (!rejected) throw std::runtime_error("cross-topology package accepted");
      std::ifstream file(argv[2]);
      std::ostringstream text;
      text << file.rdbuf();
      auto invalid = text.str();
      const auto at = invalid.find("tvm_ffi_safe_call");
      if (at == std::string::npos) throw std::runtime_error("TVM-FFI fixture missing");
      invalid.replace(at, std::string("tvm_ffi_safe_call").size(), "python_module");
      rejected = false;
      try {
        adapter->validate_aot_package(
            qvac_grid::KernelManifest::from_json(invalid), parallel);
      } catch (const std::runtime_error&) { rejected = true; }
      if (!rejected) throw std::runtime_error("unsupported package ABI accepted");
      std::cout << "spec-built package accepted; topology and ABI rejection retained\n";
      return 0;
    }
    if (argc != 3 && argc != 4) {
      std::cerr << "usage: " << argv[0]
                << " MODEL_DIRECTORY REGISTRY [AOT_MANIFEST]\n";
      return 2;
    }
    const auto generic = qvac_grid::ModelConfig::from_model_directory(argv[1]);
    const auto registry = qvac_grid::ModelRegistry::from_file(argv[2]);
    const auto& entry = registry.resolve(generic.architectures);
    auto adapter = qvac_grid::make_model_adapter(entry);
    const auto parallel =
        qvac_grid::ParallelConfig::local_tensor_parallel({0, 1, 2, 3});
    adapter->validate_checkpoint(argv[1], parallel, 131072, 0);
    if (argc == 4) {
      const auto manifest = qvac_grid::KernelManifest::from_file(argv[3]);
      manifest.verify_all(std::filesystem::path(argv[3]).parent_path());
      adapter->validate_aot_package(manifest, parallel);
    }
    std::cout << "component=model_adapter\n"
              << "architecture=" << adapter->architecture() << "\n"
              << "runtime_factory=" << adapter->runtime_factory_id() << "\n"
              << "has_draft_model="
              << (adapter->has_draft_model() ? "true" : "false") << "\n"
              << "tp_size=" << parallel.tp_size << "\n"
              << "aot_package_validated=" << (argc == 4 ? "true" : "false")
              << "\n";
    return adapter->architecture() == "DeepseekV4ForCausalLM" &&
                   adapter->runtime_factory_id() == "deepseek_v4" &&
                   adapter->has_draft_model()
               ? 0
               : 3;
  } catch (const std::exception& error) {
    std::cerr << "model_adapter_smoke: FAIL: " << error.what() << '\n';
    return 1;
  }
}
