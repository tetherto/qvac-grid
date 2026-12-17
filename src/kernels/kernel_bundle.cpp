#include "qvac_grid/kernels/kernel_bundle.h"
#include "qvac_grid/entrypoints/http_json.h"
#include "qvac_grid/model_loader/kernel_manifest.h"
#include <fstream>
#include <mutex>
#include <sstream>
#include <stdexcept>

namespace qvac_grid {
namespace {
std::mutex settings_mutex;
KernelBundleSettings settings;
json::Value read_json(const std::filesystem::path& path) {
  std::ifstream input(path);
  if (!input) throw std::runtime_error("cannot read kernel bundle " + path.string());
  std::ostringstream text; text << input.rdbuf();
  return json::parse(text.str());
}
bool allowed_family(const std::string& family) {
  return family == "triton" || family == "flashinfer" || family == "flashinfer_cubin" ||
         family == "deep_gemm" || family == "tilelang";
}
std::filesystem::path checked_path(const std::filesystem::path& root, const std::string& name) {
  const std::filesystem::path relative(name);
  if (relative.empty() || relative.is_absolute())
    throw std::runtime_error("invalid kernel bundle path " + name);
  for (const auto& part : relative)
    if (part == "..") throw std::runtime_error("invalid kernel bundle path " + name);
  const auto path = std::filesystem::canonical(root / relative);
  const auto local = path.lexically_relative(root);
  if (local.empty() || *local.begin() == ".." || !std::filesystem::is_regular_file(path))
    throw std::runtime_error("kernel bundle path escapes directory: " + name);
  if (path.filename() == "libcute_dsl_runtime.so")
    throw std::runtime_error("CuTe DSL runtime is forbidden in kernel bundles");
  return path;
}
}
void configure_kernel_bundle(KernelBundleSettings value) {
  if (!value.directory.empty() && !value.record_directory.empty())
    throw std::invalid_argument("--kernel-bundle and --kernel-bundle-record-dir are mutually exclusive");
  std::lock_guard lock(settings_mutex); settings = std::move(value);
}
KernelBundleSettings kernel_bundle_settings() {
  std::lock_guard lock(settings_mutex); return settings;
}
std::string kernel_bundle_identity(const json::Value& request) {
  auto fields = request.object();
  // Device ordinal is placement, not specialization. SM count stays in the key.
  fields.erase("id"); fields.erase("device");
  return http_json::serialize_json(json::Value(std::move(fields)));
}
KernelBundle::KernelBundle(const std::filesystem::path& root,
                           const std::string& package_sha256, int arch,
                           const std::filesystem::path& install_root) {
  std::istringstream roots(install_root.string());
  std::string installed;
  while (std::getline(roots, installed, ':'))
    if (!installed.empty()) install_roots_.push_back(std::filesystem::canonical(installed));
  directory_ = std::filesystem::canonical(root / package_sha256 / ("sm" + std::to_string(arch)));
  manifest_ = read_json(directory_ / "bundle.json");
  if (sha256_file(directory_ / "package-manifest.json") != package_sha256)
    throw std::runtime_error("kernel bundle package manifest SHA-256 mismatch");
  if (manifest_.at("format").integer() != 2 ||
      manifest_.at("package_sha256").string() != package_sha256 ||
      manifest_.at("arch").integer() != arch)
    throw std::runtime_error("kernel bundle format/package/architecture mismatch");
  for (const auto& entry : manifest_.at("entries").array()) {
    const auto key = entry.at("key").string();
    const auto identity = entry.at("identity").string();
    const auto request = json::parse(identity);
    const auto& fields = request.object();
    const auto family = fields.contains("type") ? fields.at("type").string() : "triton";
    if (!allowed_family(family) || sha256_hex(identity) != key ||
        request.at("arch").integer() != arch || entry.at("family").string() != family ||
        entry.at("provenance").is_null() || entry.at("licenses").array().empty() ||
        !entries_.emplace(key, entry).second)
      throw std::runtime_error("invalid or forbidden kernel bundle entry " + key);
  }
}
json::Value KernelBundle::lookup(const std::string& identity) const {
  const auto key = sha256_hex(identity);
  const auto found = entries_.find(key);
  if (found == entries_.end() || found->second.at("identity").string() != identity)
    throw std::runtime_error("kernel bundle miss: key=" + key + " request=" + identity +
                             "; non-CuTe runtime compilation is disabled");
  auto reply = found->second.at("reply").object();
  if (found->second.at("files").object().empty() || reply.contains("cute_dsl_runtime"))
    throw std::runtime_error("invalid/CuTe kernel bundle reply for key=" + key);
  for (const auto& license : found->second.at("licenses").array()) {
    const auto path = checked_path(directory_, license.at("path").string());
    if (sha256_file(path) != license.at("sha256").string())
      throw std::runtime_error("kernel bundle license SHA-256 mismatch for key=" + key);
  }
  for (const auto& [field, file] : found->second.at("files").object()) {
    if (field != "path" && field != "cubin" && field != "library" && field != "tvm_runtime")
      throw std::runtime_error("unknown kernel bundle artifact field " + field);
    const auto external = file.object().find("distribution");
    auto artifact_root = directory_;
    if (external != file.object().end()) {
      if (install_roots_.empty())
        throw std::runtime_error("kernel bundle requires --kernel-bundle-install-root for " +
                                 external->second.string() + "==" + file.at("version").string());
      artifact_root.clear();
      for (const auto& root : install_roots_) {
        if (!std::filesystem::exists(root / file.at("metadata").string())) continue;
        const auto metadata = checked_path(root, file.at("metadata").string());
        if (sha256_file(metadata) == file.at("metadata_sha256").string()) {
          artifact_root = root;
          break;
        }
      }
      if (artifact_root.empty())
        throw std::runtime_error("kernel bundle installed package identity mismatch: " + external->second.string());
    }
    const auto path = checked_path(artifact_root, file.at("path").string());
    if (sha256_file(path) != file.at("sha256").string())
      throw std::runtime_error("kernel bundle SHA-256 mismatch for key=" + key + " file=" + path.string());
    reply.insert_or_assign(field, json::Value(path.string()));
  }
  for (const char* field : {"path", "cubin", "library", "tvm_runtime"})
    if (reply.contains(field) && !reply.at(field).string().empty() &&
        !found->second.at("files").object().contains(field))
      throw std::runtime_error("unverified kernel bundle artifact for key=" + key + " field=" + field);
  reply.insert_or_assign("cached", json::Value(true));
  reply.insert_or_assign("seconds", json::Value(0.0));
  return json::Value(std::move(reply));
}
}  // namespace qvac_grid
