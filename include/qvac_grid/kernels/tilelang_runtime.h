#pragma once

#include "qvac_grid/model_loader/kernel_manifest.h"

#include <dlfcn.h>

#include <filesystem>
#include <iostream>
#include <mutex>
#include <stdexcept>
#include <string>

namespace qvac_grid {

// The Apache TVM runtime of the build's tilelang release, libtvm_runtime.so
// from the tilelang 0.1.12 wheel. TileLang modules exported as shared
// libraries (DeepSeek V4's MHC kernels; not the "kind": "cubin" entries)
// resolve its backend symbols (TVMBackendGetFuncFromEnv, ...) globally, so it
// is loaded once per process with RTLD_GLOBAL. The runtime-compile sidecar
// reports the copy inside the installed tilelang package; the server loads it
// only if it is exactly the expected build (kTilelangTvmRuntimeSha256), like
// the CuTe DSL runtime (cute_dsl_runtime.h).
inline constexpr const char* kTilelangTvmRuntimeRelease = "tilelang 0.1.12";
// The wheel's runtime differs per CPU architecture. An architecture without a
// known digest is refused.
#if defined(__x86_64__)
// The libtvm_runtime.so of the tilelang 0.1.12 manylinux x86_64 wheel (the
// file the DeepSeek V4 SM90 package shipped before its TileLang kernels moved
// to run-time compilation).
inline constexpr const char* kTilelangTvmRuntimeSha256 =
    "1fb2b078a2b14b0563e1fe83ba73abbb757cce9cc03f2d1644e941c284be634f";
#else
inline constexpr const char* kTilelangTvmRuntimeSha256 = "";
#endif

// `path` after checking it is the expected TVM runtime. Throws, naming what
// to install, if it is missing, a different build, or this CPU architecture
// has no known digest.
inline std::filesystem::path tilelang_tvm_runtime_path(const std::filesystem::path& path) {
  const std::string install =
      std::string("install ") + kTilelangTvmRuntimeRelease +
      " (the release kernels/specs/compiler_releases.json pins) in the Python "
      "environment of the compile sidecar";
  if (*kTilelangTvmRuntimeSha256 == '\0')
    throw std::runtime_error(std::string("no pinned ") + kTilelangTvmRuntimeRelease +
                             " libtvm_runtime.so for this CPU architecture; TileLang "
                             "shared-library modules are not supported here");
  if (path.empty())
    throw std::runtime_error("the compile sidecar reported no TileLang TVM runtime; " +
                             install);
  std::error_code error;
  const auto canonical = std::filesystem::canonical(path, error);
  if (error || !std::filesystem::is_regular_file(canonical))
    throw std::runtime_error("TileLang TVM runtime " + path.string() + " is not a file; " +
                             install);
  const std::string digest = sha256_file(canonical);
  if (digest != kTilelangTvmRuntimeSha256)
    throw std::runtime_error("TileLang TVM runtime " + canonical.string() + " has SHA-256 " +
                             digest + ", not the " + kTilelangTvmRuntimeRelease +
                             " build (" + kTilelangTvmRuntimeSha256 + "); " + install);
  return canonical;
}

// Verifies and loads the TVM runtime once per process with RTLD_GLOBAL, kept
// for the process lifetime (modules opened later depend on it). Later calls
// return the loaded path; a call naming a different file is verified too.
inline std::filesystem::path load_tilelang_tvm_runtime(const std::filesystem::path& path) {
  static std::mutex mutex;
  static std::filesystem::path loaded;
  std::lock_guard lock(mutex);
  if (!loaded.empty()) {
    std::error_code error;
    if (std::filesystem::canonical(path, error) == loaded && !error) return loaded;
  }
  const auto verified = tilelang_tvm_runtime_path(path);
  if (!loaded.empty()) return loaded;
  if (::dlopen(verified.c_str(), RTLD_NOW | RTLD_GLOBAL) == nullptr) {
    const char* error = ::dlerror();
    throw std::runtime_error("failed to load " + verified.string() + ": " +
                             (error == nullptr ? "unknown error" : error));
  }
  std::cerr << "TileLang TVM runtime: " << verified.string() << " ("
            << kTilelangTvmRuntimeRelease << ", sha256 " << kTilelangTvmRuntimeSha256
            << ")\n";
  loaded = verified;
  return loaded;
}

}  // namespace qvac_grid
