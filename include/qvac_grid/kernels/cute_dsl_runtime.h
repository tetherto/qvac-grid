#pragma once

#include <filesystem>

namespace qvac_grid {

// NVIDIA's CuTe DSL runtime, libcute_dsl_runtime.so from the
// nvidia-cutlass-dsl-libs-cu13 4.8.0 wheel. The CuTe DSL kernel modules the
// compile sidecar builds at run time (FA4 decode, FlashInfer GDN, FlashInfer
// RMSNorm, KDA GEMM) link it dynamically. NVIDIA's license does not permit
// redistributing it, so it is not part of any package: a deployment names its
// copy in QVAC_GRID_CUTE_DSL_RUNTIME, or leaves it unset and the copy of the
// installed nvidia-cutlass-dsl release the sidecar reports is used. The
// modules are built against exactly this file, and any other build is
// rejected.
inline constexpr const char* kCuteDslRuntimeRelease =
    "nvidia-cutlass-dsl-libs-cu13 4.8.0";
// The wheel's runtime differs per CPU architecture: the SHA-256 of
// nvidia_cutlass_dsl/cu13/lib/libcute_dsl_runtime.so in the manylinux_2_28
// x86_64 and aarch64 wheels (matching each wheel's RECORD entry).
#if defined(__aarch64__)
inline constexpr const char* kCuteDslRuntimeSha256 =
    "2f6c8d91e03166aecf6bcb778be78469671ba55a22c8edce69017788a75d1eab";
#else
inline constexpr const char* kCuteDslRuntimeSha256 =
    "e1fd67130827e49253c43c0a9997712eff78c82f1a066d80d583c439424fefd5";
#endif

// The verified runtime named by QVAC_GRID_CUTE_DSL_RUNTIME, else `fallback`
// (the copy the compile sidecar found in the installed nvidia-cutlass-dsl
// release), verified the same way. Throws, with installation instructions,
// if neither is given or the file is missing or a different build.
std::filesystem::path cute_dsl_runtime_path(const std::filesystem::path& fallback = {});

// Loads the verified runtime once per process with RTLD_GLOBAL, so CuTe DSL
// modules opened afterwards resolve their libcute_dsl_runtime.so dependency
// (matched by SONAME) against it. Returns its path.
std::filesystem::path load_cute_dsl_runtime(const std::filesystem::path& fallback = {});

}  // namespace qvac_grid
