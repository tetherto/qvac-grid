#include "qvac_grid/model_executor/model_adapter.h"

#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>
#include <unistd.h>

namespace {

namespace fs = std::filesystem;

void write_manifest(const fs::path& directory, const std::string& id, int tp) {
  fs::create_directories(directory);
  std::ofstream(directory / "manifest.json") << R"({
    "format_version": 2, "manifest_id": ")" << id << R"(", "target": "sm103",
    "architectures": ["TestForCausalLM"],
    "upstream_sglang_commit": ")" << qvac_grid::KernelManifest::runtime_sglang_commit() << R"(",
    "kernels": [{
      "file": "test_tp)" << tp << R"(.so", "sha256": ")" << std::string(64, 'a') << R"(",
      "bytes": 1, "symbol": "test", "semantic_operation": "test",
      "architecture": "TestForCausalLM", "sm_target": "sm103", "dtype": "any",
      "tensor_parallel_size": )" << tp << R"(, "forward_mode": "any", "selectors": {},
      "num_warps": 4, "num_ctas": 1, "dynamic_shared_bytes": 0, "launch_pdl": false}]})";
}

void expect_error(const std::function<void()>& run, const std::string& expected) {
  try {
    run();
  } catch (const std::runtime_error& error) {
    if (std::string(error.what()).find(expected) == std::string::npos) throw;
    return;
  }
  throw std::runtime_error("expected: " + expected);
}

}  // namespace

// Two packages of one architecture under one artifact root: the TP size picks
// the package whose records serve it.
int main() {
  try {
    const auto root = fs::temp_directory_path() / ("qvac_grid_manifest_selection_" +
                                                   std::to_string(::getpid()));
    fs::remove_all(root);
    write_manifest(root / "sm103/test_tp4", "test-tp4", 4);
    write_manifest(root / "sm103/test_tp8", "test-tp8", 8);
    qvac_grid::ModelRegistryEntry entry;
    entry.architecture = "TestForCausalLM";
    entry.native_status = qvac_grid::NativeModelStatus::Complete;
    entry.aot_manifest_id = "test-tp4";
    entry.aot_manifest_ids = {"test-tp8"};
    if (qvac_grid::find_registry_manifest(root, entry, 8) !=
        fs::canonical(root / "sm103/test_tp8/manifest.json"))
      throw std::runtime_error("TP8 did not select the TP8 package");
    if (qvac_grid::find_registry_manifest(root, entry, 4) !=
        fs::canonical(root / "sm103/test_tp4/manifest.json"))
      throw std::runtime_error("TP4 did not select the TP4 package");
    expect_error([&] { (void)qvac_grid::find_registry_manifest(root, entry, 2); },
                 "no manifest for TestForCausalLM at TP2");
    expect_error([&] { (void)qvac_grid::find_registry_manifest(root, entry); },
                 "multiple compatible manifests");
    // A single package is selected whatever the TP size; the adapter rejects
    // a mismatched topology itself.
    entry.aot_manifest_ids.clear();
    if (qvac_grid::find_registry_manifest(root, entry, 8) !=
        fs::canonical(root / "sm103/test_tp4/manifest.json"))
      throw std::runtime_error("single package not selected");
    fs::remove_all(root);
    std::cout << "registry manifest selection by TP size passes\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
