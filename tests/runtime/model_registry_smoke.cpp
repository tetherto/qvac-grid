#include "qvac_grid/model_loader/kernel_manifest.h"
#include "qvac_grid/model_loader/model_config.h"
#include "qvac_grid/model_loader/model_registry.h"

#include <iostream>
#include <stdexcept>
#include <string>

int main(int argc, char** argv) {
  try {
    if (argc != 5) {
      std::cerr << "usage: " << argv[0]
                << " MODEL REGISTRY MANIFEST ARTIFACT_DIRECTORY\n";
      return 2;
    }
    const qvac_grid::ModelConfig config =
        qvac_grid::ModelConfig::from_model_directory(argv[1]);
    const qvac_grid::ModelRegistry registry = qvac_grid::ModelRegistry::from_file(argv[2]);
    const qvac_grid::KernelManifest manifest = qvac_grid::KernelManifest::from_file(argv[3]);
    const auto& entry = registry.resolve(config.architectures);
    registry.require_startable(entry, manifest);
    manifest.verify_all(argv[4]);

    const bool target = config.model_type == "qwen4_exp" &&
                        config.has_image_tokens &&
                        entry.architecture ==
                            "Qwen4ExpForConditionalGeneration" &&
                        !manifest.artifacts().empty() &&
                        registry.resolve({"DeepseekV41ForCausalLM"}).native_status ==
                            qvac_grid::NativeModelStatus::Complete;
    bool missing_aot_rejected = false;
    try {
      const auto& missing = registry.resolve({"LlamaForCausalLM"});
      registry.require_startable(missing, manifest);
    } catch (const std::runtime_error& error) {
      missing_aot_rejected =
          std::string(error.what()).find("no complete AOT manifest") !=
          std::string::npos;
    }
    bool excluded_rejected = false;
    try {
      const auto& excluded = registry.resolve({"BertModel"});
      registry.require_startable(excluded, manifest);
    } catch (const std::runtime_error& error) {
      excluded_rejected =
          std::string(error.what()).find("explicitly excluded") !=
          std::string::npos;
    }
    bool absent_artifact_rejected = false;
    try {
      (void)manifest.resolve("not-packaged.cubin");
    } catch (const std::runtime_error&) {
      absent_artifact_rejected = true;
    }

    std::cout << "component=model_registry\n"
              << "upstream_commit=" << registry.upstream_commit() << "\n"
              << "entries=" << registry.entries().size() << "\n"
              << "manifest_artifacts=" << manifest.artifacts().size() << "\n"
              << "target_resolved=" << (target ? "true" : "false") << "\n"
              << "missing_aot_rejected="
              << (missing_aot_rejected ? "true" : "false") << "\n"
              << "excluded_rejected="
              << (excluded_rejected ? "true" : "false") << "\n"
              << "absent_artifact_rejected="
              << (absent_artifact_rejected ? "true" : "false") << "\n";
    return target && missing_aot_rejected && excluded_rejected &&
                   absent_artifact_rejected
               ? 0
               : 3;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 4;
  }
}
