#include "qvac_grid/kernels/aot_kernel_package.h"
#include "qvac_grid/models/deepseek_v41/deepseek_v41_model_adapter.h"
#include <cstdlib>
#include "qvac_grid/model_loader/model_registry.h"
#include "qvac_grid/model_loader/model_config.h"
#include <iostream>
using namespace qvac_grid;
int main() {
 const char* directory=std::getenv("QVAC_GRID_TEST_DEEPSEEK_V41_PACKAGE");
 if(!directory || !std::filesystem::is_regular_file(std::filesystem::path(directory)/"manifest.json"))return 77;
 try {
  auto manifest=KernelManifest::from_file(std::filesystem::path(directory)/"manifest.json");
  const char* registry_path=std::getenv("QVAC_GRID_TEST_MODEL_REGISTRY");
  const auto registry=ModelRegistry::from_file(registry_path?registry_path:"registry/models.json");
  registry.require_startable(registry.resolve({"DeepseekV41ForCausalLM"}),manifest);
  AotKernelPackage package(manifest,directory);
  package.preflight("DeepseekV41ForCausalLM","sm90",8);
  auto parallel=ParallelConfig::local_tensor_parallel({0,1,2,3,4,5,6,7});
  deepseek_v41_model_adapter_entries()[0].construct()->validate_aot_package(manifest,parallel);
  if(const char* checkpoint=std::getenv("QVAC_GRID_TEST_DEEPSEEK_V41_CHECKPOINT")) {
    const auto config=ModelConfig::from_model_directory(checkpoint);
    registry.require_startable(registry.resolve(config.architectures),manifest);
    auto adapter=deepseek_v41_model_adapter_entries()[0].construct();
    adapter->validate_checkpoint(checkpoint,parallel,4096,0);
    const auto selected=adapter->resolve_manifest(directory,registry.resolve(config.architectures),parallel);
    if(KernelManifest::from_file(selected).manifest_id()!=manifest.manifest_id())
      throw std::runtime_error("V4.1 startup selected a different package");
  }
  const auto& metadata=manifest.data_file("engram_metadata");
  if(sha256_file(package.artifact_path_for_data(metadata))!=metadata.sha256)
    throw std::runtime_error("Engram metadata integrity");
  std::cout<<"V4.1 TP8 package ABI, topology and all artifact/data hashes pass\n";
 }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
