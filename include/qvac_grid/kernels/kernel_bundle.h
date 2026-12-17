#pragma once

#include "qvac_grid/utils/json.h"
#include <filesystem>
#include <map>
#include <string>
#include <vector>

namespace qvac_grid {
// Set from ServerArgs before constructing models, in the frontend and ranks.
// No environment variable enables this opt-in policy.
struct KernelBundleSettings { std::string directory, record_directory, install_root; };
void configure_kernel_bundle(KernelBundleSettings settings);
KernelBundleSettings kernel_bundle_settings();
std::string kernel_bundle_identity(const json::Value& request);

class KernelBundle final {
 public:
  KernelBundle(const std::filesystem::path& root, const std::string& package_sha256, int arch,
               const std::filesystem::path& install_root = {});
  json::Value lookup(const std::string& identity) const;
 private:
  std::filesystem::path directory_;
  std::vector<std::filesystem::path> install_roots_;
  json::Value manifest_;
  std::map<std::string, json::Value, std::less<>> entries_;
};
}  // namespace qvac_grid
