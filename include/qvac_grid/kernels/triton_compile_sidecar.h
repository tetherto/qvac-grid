#pragma once

#include <sys/types.h>

#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

#include "qvac_grid/utils/json.h"
#include "qvac_grid/kernels/kernel_bundle.h"
#include <memory>

namespace qvac_grid {

// Where the Triton compile sidecar runs from (every package compiles its
// FlashInfer, Triton, CuTe DSL and TileLang kernels at run time).
//
// Precedence, per setting: the server's --triton-compile-* flag, else the
// environment variable, else the build default. The server exports each flag
// it was given as that variable (generation_runtime.cpp) before any runtime
// or rank worker starts, so defaults() resolves all three levels in every
// process. The variables only locate files:
//   QVAC_GRID_TRITON_COMPILE_PYTHON         interpreter (--triton-compile-python)
//   QVAC_GRID_TRITON_COMPILE_SGLANG_SOURCE  SGLang tree (--triton-compile-sglang-source)
//   QVAC_GRID_TRITON_COMPILE_CACHE_DIR      cache (--triton-compile-cache-dir;
//                                           default $XDG_CACHE_HOME or ~/.cache)
//   QVAC_GRID_TRITON_COMPILE_SCRIPT         tools/aot/triton_compile_sidecar.py
//                                           (an installed copy)
//   QVAC_GRID_TRITON_COMPILE_TIMEOUT_SECONDS  longest wait for one sidecar reply
//                                           (default 1800)
struct TritonCompileOptions {
  std::string python;          // interpreter with the build's Triton release
  std::string script;          // tools/aot/triton_compile_sidecar.py
  std::string sglang_source;   // SGLang source tree the kernel package is extracted from
  std::string cache_dir;       // compiled cubins and the extracted kernel package
  std::string ptxas;           // TRITON_PTXAS_BLACKWELL_PATH, as the package build sets it
  KernelBundleSettings bundle;
  std::string package_sha256;
  int arch = 0;                // SM of the device, e.g. 121
  int timeout_seconds = 1800;  // per reply (start-up included); the child is killed after

  // Build defaults overridden by the environment, as described above.
  [[nodiscard]] static TritonCompileOptions defaults();
};

// The device a CuTe DSL or TileLang compile is for: its index among this
// process's visible CUDA devices (the sidecar runs the compile on that GPU)
// and its multiprocessor count (part of the CuTe DSL cache key, since some
// recipes size their kernels by it; TileLang kernels do not depend on it).
struct CompileDevice {
  int index = 0;
  int multiprocessors = 0;
};

// A Triton specialization compiled by the sidecar: the cubin and the launch
// metadata TritonCubin needs.
struct CompiledTritonKernel {
  std::string cubin_path;
  std::string symbol;
  std::uint32_t threads_per_block = 0;
  std::uint32_t dynamic_shared_bytes = 0;
  bool launch_pdl = false;
  std::uint32_t cluster_size = 1;
  bool cached = false;
  double seconds = 0.0;
};

struct CompiledFlashinferModule {
  std::string path;
  std::string sha256;
  std::string abi_kind;
  std::vector<std::string> symbols;
  bool cached = false;
  double seconds = 0.0;
};

// A CuTe DSL module built by the sidecar: the TVM-FFI library, its exported
// symbols and the NVIDIA runtime it links (from the installed release).
struct CompiledCuteModule {
  std::string library;
  std::vector<std::string> symbols;
  std::string cute_dsl_runtime;
  // Host launch choices returned by the recipe (e.g. swapped GEMM operands).
  // Keep selection in the kernel compiler, not in C++ guesses.
  json::Value metadata;
  bool cached = false;
  double seconds = 0.0;
};

// A TileLang module built by the sidecar: the TVM-FFI library (opened with
// tvm::ffi::Module::LoadFromFile) and the TVM runtime of the installed
// tilelang release it needs loaded first.
struct CompiledTileLangModule {
  std::string library;
  std::string tvm_runtime;
  // "kind": "cubin" entries: the device kernel compiled by nvcc and its
  // launch configuration (threads per block, dynamic shared memory).
  std::string cubin;
  std::string symbol;
  std::uint32_t threads = 0;
  std::uint32_t shared = 0;
  bool cached = false;
  double seconds = 0.0;
};

// A DeepGEMM kernel built by the sidecar: the cubin and the symbol of its
// only kernel (as DeepJIT's Kernel::load takes it).
struct CompiledDeepGemmKernel {
  std::string cubin;
  std::string symbol;
  bool cached = false;
  double seconds = 0.0;
};

// Client of tools/aot/triton_compile_sidecar.py: a child process, started on
// the first request, that compiles a kernel's Triton specialization the way
// Triton's JIT would on that cache miss (same Triton, ptxas and options),
// and CuTe DSL, TileLang and DeepGEMM kernels with the build lock's releases.
// Requests are serialized; the launch path never runs Python. A sidecar that
// dies is restarted once per request; one that does not reply within
// options.timeout_seconds is killed and the request fails.
class TritonCompileSidecar final {
 public:
  explicit TritonCompileSidecar(TritonCompileOptions options);
  ~TritonCompileSidecar();

  TritonCompileSidecar(const TritonCompileSidecar&) = delete;
  TritonCompileSidecar& operator=(const TritonCompileSidecar&) = delete;

  // `kernel` is the Triton function's qualified name when known
  // (sglang.kernels....name), else its bare name; `key` its specialization
  // key (TritonLaunchArgs::key). Throws with the sidecar's error.
  [[nodiscard]] CompiledTritonKernel compile(const std::string& kernel, const std::string& key);

  // `entry_json`: {"recipe": ..., "parameters": {...}[, "source": ...]}, a
  // tools/aot/cute_dsl_kernels.py recipe with the parameters the caller
  // derived from the model and the device. Throws with the sidecar's error.
  [[nodiscard]] CompiledCuteModule compile_cute_dsl(const std::string& entry_json,
                                                    const CompileDevice& device);
  // Builds the modules of several entries before they are requested one by
  // one: the missing ones compile side by side, and one another rank's
  // sidecar is building is read when that build is done. Returns once every
  // module is in the cache.
  void prepare_cute_dsl(const std::vector<std::string>& entries_json, const CompileDevice& device);

  // `entry_json`: {"module": ..., "function": ..., "tensor_args": n,
  // "args": [...], "kwargs": {...}}, a TileLang kernel factory of the
  // extracted kernel package and the scalar arguments the caller derived.
  [[nodiscard]] CompiledTileLangModule compile_tilelang(const std::string& entry_json,
                                                        const CompileDevice& device);

  // Original torch.compile kernels and storage/launch plan, compiled externally.
  [[nodiscard]] json::Value compile_inductor(const std::string& entry_json,
                                             const CompileDevice& device);

  // `entry_json`: {"header": ..., "function": ..., "template_arguments":
  // [...]}, the instantiation the build's sgl-deep-gemm JIT would generate for
  // the caller's configuration (tools/aot/deep_gemm_kernels.py).
  [[nodiscard]] CompiledDeepGemmKernel compile_deep_gemm(const std::string& entry_json);

  // `entry_json`: one humming expert GEMM (tools/aot/humming_kernels.py:
  // {"quant_method", "sublayer", "shape_n", "shape_k", "num_experts",
  // "param_dtype", "gemm_type", "device_name"}), compiled by the build's
  // humming-kernels release on `device`. Returns the plan: resolved
  // configuration strings, the tuning intervals with their cubins and the
  // weight repack kernel.
  [[nodiscard]] json::Value compile_humming(const std::string& entry_json,
                                            const CompileDevice& device);

  [[nodiscard]] CompiledFlashinferModule compile_flashinfer(const std::string& operation,
                                                            const std::string& recipe_sha256);
  [[nodiscard]] std::string fetch_flashinfer_cubin(const std::string& name,
                                                  const std::string& sha256);

  [[nodiscard]] const TritonCompileOptions& options() const noexcept { return options_; }

 private:
  void start();
  // Closes the pipes and reaps the child (killing it if it still runs);
  // returns how it ended, for messages.
  std::string stop();
  // One line from the child; throws SidecarLost on EOF and kills the child
  // on timeout.
  [[nodiscard]] std::string read_line(const std::string& what);
  // Writes one request line and returns the parsed reply with this id.
  [[nodiscard]] json::Value request(const std::string& body, const std::string& what);
  [[nodiscard]] json::Value exchange(const std::string& line, std::int64_t id,
                                     const std::string& what);

  TritonCompileOptions options_;
  std::unique_ptr<KernelBundle> bundle_;
  std::mutex mutex_;
  pid_t pid_ = -1;
  int to_child_ = -1;
  int from_child_ = -1;
  std::string pending_;  // bytes read past the last line
  std::int64_t next_id_ = 1;
};

}  // namespace qvac_grid
