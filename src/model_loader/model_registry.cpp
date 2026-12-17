#include "qvac_grid/model_loader/model_registry.h"

#include "qvac_grid/utils/json.h"
#include "qvac_grid/model_loader/kernel_manifest.h"

#include <algorithm>
#include <fstream>
#include <stdexcept>
#include <string>
#include <unordered_set>

namespace qvac_grid {
namespace {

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

ModelCapability parse_capability(std::string_view value) {
  if (value == "text_generation") return ModelCapability::TextGeneration;
  if (value == "still_image_or_ocr") return ModelCapability::StillImageOrOcr;
  if (value == "draft") return ModelCapability::Draft;
  if (value == "excluded") return ModelCapability::Excluded;
  throw std::runtime_error("Unknown model registry capability: " + std::string(value));
}

NativeModelStatus parse_status(std::string_view value) {
  if (value == "complete") return NativeModelStatus::Complete;
  if (value == "missing_aot_manifest") return NativeModelStatus::MissingAotManifest;
  if (value == "excluded") return NativeModelStatus::Excluded;
  throw std::runtime_error("Unknown native model status: " + std::string(value));
}

}  // namespace

ModelRegistry ModelRegistry::from_json(std::string_view contents) {
  const json::Value root_value = json::parse(contents);
  const auto& root = root_value.object();
  if (root.at("format_version").integer() != 1) {
    throw std::runtime_error("Unsupported model registry format");
  }
  ModelRegistry result;
  result.upstream_commit_ = root.at("upstream_commit").string();
  if (result.upstream_commit_ != KernelManifest::runtime_sglang_commit()) {
    throw std::runtime_error("Model registry was generated for another kernel source commit");
  }
  std::unordered_set<std::string> architectures;
  for (const auto& value : root.at("entries").array()) {
    const auto& item = value.object();
    ModelRegistryEntry entry;
    entry.architecture = item.at("architecture").string();
    entry.upstream_module = item.at("upstream_module").string();
    entry.capability = parse_capability(item.at("capability").string());
    entry.native_status = parse_status(item.at("native_status").string());
    entry.aot_manifest_id = item.at("aot_manifest_id").string();
    if (const auto ids = item.find("aot_manifest_ids");
        ids != item.end() && !ids->second.is_null()) {
      for (const auto& value : ids->second.array()) {
        entry.aot_manifest_ids.push_back(value.string());
      }
    }
    entry.source_sha256 = item.at("source_sha256").string();
    if (entry.architecture.empty() || entry.upstream_module.empty() ||
        entry.source_sha256.size() != 64 ||
        !architectures.insert(entry.architecture).second) {
      throw std::runtime_error("Invalid or duplicate model registry entry");
    }
    result.entries_.push_back(std::move(entry));
  }
  if (result.entries_.empty()) throw std::runtime_error("Model registry is empty");
  return result;
}

ModelRegistry ModelRegistry::from_file(const std::filesystem::path& path) {
  return from_json(read_file(path));
}

const ModelRegistryEntry& ModelRegistry::resolve(
    const std::vector<std::string>& architectures) const {
  for (const auto& requested : architectures) {
    const auto found = std::find_if(entries_.begin(), entries_.end(),
                                    [&](const auto& entry) {
                                      return entry.architecture == requested;
                                    });
    if (found != entries_.end()) return *found;
  }
  throw std::runtime_error("Checkpoint architecture is not in the bundled model registry");
}

void ModelRegistry::require_startable(
    const ModelRegistryEntry& entry,
    const KernelManifest& manifest) const {
  if (manifest.upstream_commit() != upstream_commit_) {
    throw std::runtime_error("Model registry and AOT manifest revisions differ");
  }
  if (entry.native_status == NativeModelStatus::Excluded) {
    throw std::runtime_error(
        "Model architecture is explicitly excluded from this native runtime: " +
        entry.architecture);
  }
  if (entry.native_status != NativeModelStatus::Complete ||
      entry.aot_manifest_id.empty()) {
    throw std::runtime_error(
        "Model architecture is recognized but has no complete AOT manifest: " +
        entry.architecture);
  }
  const bool manifest_listed =
      entry.aot_manifest_id == manifest.manifest_id() ||
      std::find(entry.aot_manifest_ids.begin(), entry.aot_manifest_ids.end(),
                manifest.manifest_id()) != entry.aot_manifest_ids.end();
  if (!manifest_listed ||
      !manifest.supports_architecture(entry.architecture)) {
    throw std::runtime_error(
        "Model architecture and selected AOT manifest are incompatible: " +
        entry.architecture);
  }
}

}  // namespace qvac_grid
