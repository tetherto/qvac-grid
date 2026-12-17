#pragma once

#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace qvac_grid {

class KernelManifest;

enum class ModelCapability {
  TextGeneration,
  StillImageOrOcr,
  Draft,
  Excluded,
};

enum class NativeModelStatus {
  Complete,
  MissingAotManifest,
  Excluded,
};

struct ModelRegistryEntry {
  std::string architecture;
  std::string upstream_module;
  ModelCapability capability{};
  NativeModelStatus native_status{};
  std::string aot_manifest_id;
  // Additional complete AOT manifests for the same architecture (for example
  // the NVFP4/SM121 package next to the FP8/SM90 one).
  std::vector<std::string> aot_manifest_ids;
  std::string source_sha256;
};

class ModelRegistry final {
 public:
  [[nodiscard]] static ModelRegistry from_json(std::string_view contents);
  [[nodiscard]] static ModelRegistry from_file(
      const std::filesystem::path& path);

  [[nodiscard]] const std::string& upstream_commit() const noexcept {
    return upstream_commit_;
  }
  [[nodiscard]] const std::vector<ModelRegistryEntry>& entries() const noexcept {
    return entries_;
  }
  [[nodiscard]] const ModelRegistryEntry& resolve(
      const std::vector<std::string>& architectures) const;
  void require_startable(
      const ModelRegistryEntry& entry,
      const KernelManifest& manifest) const;

 private:
  std::string upstream_commit_;
  std::vector<ModelRegistryEntry> entries_;
};

}  // namespace qvac_grid
