#pragma once

// Locates the SGLang reference that applies to the package's autotune table
// on this device. A reference is only valid for the autotuner choices it was
// recorded with: one recorded with a GPU-stamped table lives in a directory
// named for that GPU, next to the target's references
// (tools/upstream_reference/<package>/<target>/<GPU>/<file>); one recorded
// with an unstamped (Triton-only) table lives in the target directory.
// kernels/BUILD.md, "Per-GPU autotune tables".

#include "qvac_grid/kernels/autotune_table.h"
#include "qvac_grid/utils/json.h"

#include <algorithm>
#include <filesystem>
#include <stdexcept>
#include <string>

namespace qvac_grid::test {

// FlashInfer's naming of per-GPU tuning configs: the device name with spaces
// replaced by underscores.
inline std::string gpu_directory(std::string gpu) {
  std::replace(gpu.begin(), gpu.end(), ' ', '_');
  return gpu;
}

struct UpstreamReference {
  std::filesystem::path path;  // empty when none applies
  std::string missing;         // why, for the test's skip message
};

// `reference` is a reference file, used as given, or a target directory, in
// which `file` is looked up for the table `tuning` selected.
inline UpstreamReference upstream_reference(const std::filesystem::path& reference,
                                            const std::string& file,
                                            const AutotuneTable& tuning) {
  if (!std::filesystem::is_directory(reference)) return {reference, {}};
  std::filesystem::path path = reference / file;
  if (!tuning.metadata().is_null()) {
    const std::string& gpu = tuning.metadata().at("gpu").string();
    path = reference / gpu_directory(gpu) / file;
    if (!std::filesystem::exists(path))
      return {{}, "no upstream reference recorded on " + gpu + " (" + path.string() + ")"};
  }
  return {path, {}};
}

// A reference that records the autotune cache it ran with ("autotune_source",
// probe_upstream.py --autotune-cache) must come from the same cache as the
// package's table ("_source", normalize_autotune.py).
inline void require_autotune_source(const json::Value& reference, const AutotuneTable& tuning) {
  const auto& object = reference.object();
  const auto recorded = object.find("autotune_source");
  if (recorded == object.end() || tuning.source().is_null()) return;
  const auto& expected = recorded->second.at("flashinfer_cache_sha256").string();
  const auto& packaged = tuning.source().at("flashinfer_cache_sha256").string();
  if (expected != packaged)
    throw std::runtime_error("upstream reference was recorded with autotune cache " + expected +
                             " but the package's table comes from " + packaged +
                             "; re-record the reference with the packaged table");
}

}  // namespace qvac_grid::test
