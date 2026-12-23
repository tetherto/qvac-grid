#pragma once

#include "qvac_grid/kernels/aot_kernel_package.h"
#include "qvac_grid/utils/json.h"
#include "qvac_grid/kernels/triton_compile_sidecar.h"
#include "qvac_grid/kernels/triton_specialization.h"

#include <cuda.h>
#include <cuda_runtime.h>
#include <tvm/ffi/c_api.h>

#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace qvac_grid {

class DeepGemmAot;

// Runtime view of one verified AOT package on one CUDA device. Model layers
// resolve everything they launch through it:
//
// * Packaged TVM-FFI modules by semantic operation and entrypoint;
// * FlashInfer, Triton, CuTe DSL, TileLang and DeepGEMM kernels, which no package ships: every
//   package declares triton_runtime_compile, and the TritonCompileSidecar
//   compiles each on first use (never during CUDA graph capture) and keeps it
//   for the process. Triton kernels are identified by kernel name plus the
//   Triton specialization key the launch arguments produce
//   (TritonLaunchArgs), the same key Triton's JIT cache is indexed by;
// * package data files (parsed JSON), e.g. the autotuner table.
//
// Libraries and cubins load on first use and stay resident. A missing module
// or entrypoint throws with the exact identity requested; a package without
// triton_runtime_compile cannot serve FlashInfer or Python-DSL kernels and says so.
class PackageKernels final {
 public:
  PackageKernels(std::shared_ptr<const AotKernelPackage> package,
                 int device_index);

  PackageKernels(const PackageKernels&) = delete;
  PackageKernels& operator=(const PackageKernels&) = delete;
  ~PackageKernels();

  [[nodiscard]] bool has_module(std::string_view operation) const;
  // The module for sgl-kernel JIT `id`, bare or "sgl_kernel_jit_"-prefixed
  // (see same_sgl_kernel_jit_module); empty when the package has neither.
  [[nodiscard]] std::string find_jit_module(const std::string& id) const;
  // Load the manifest-declared C10 library before resolving its schema.
  // Kept resident by this package, independently of other model operators.
  void require_c10_operator(std::string_view entrypoint) const;
  // Resolve the manifest's FlashInfer recipe through the sidecar, outside
  // capture.
  [[nodiscard]] CompiledFlashinferModule flashinfer_module(std::string_view operation) const;
  // Address of `__tvm_ffi_<entrypoint>` in the module for `operation`.
  [[nodiscard]] TVMFFISafeCallType tvm_function(std::string_view operation,
                                                std::string_view entrypoint) const;

  // Entry point `__tvm_ffi_<entrypoint>` of the CuTe DSL module the sidecar
  // builds from `entry_json` ({"recipe": ..., "parameters": {...}},
  // tools/aot/cute_dsl_kernels.py) on this device, cached for the process.
  // `operation` names it in messages. Call it outside CUDA graph capture.
  // An empty entrypoint requests only metadata, returning nullptr; recipes
  // may use this to select ATen explicitly for a shape.
  [[nodiscard]] TVMFFISafeCallType cute_dsl_function(std::string_view operation,
                                                     const std::string& entry_json,
                                                     std::string_view entrypoint,
                                                     json::Value* metadata = nullptr) const;
  // Has the sidecar build the modules of `entries_json` that this process
  // has not requested yet, side by side, so the cute_dsl_function calls
  // that follow find them built. A layer that resolves several entries
  // before serving calls this first. Call it outside CUDA graph capture.
  void prepare_cute_dsl(std::string_view operation,
                        const std::vector<std::string>& entries_json) const;

  // A TileLang module the sidecar builds from `entry_json`, memoized for the
  // process; the caller loads the returned TVM runtime before opening the
  // library. Call it outside CUDA graph capture.
  [[nodiscard]] CompiledTileLangModule tilelang_module(const std::string& entry_json) const;
  // A TileLang device kernel ("kind": "cubin" entry) compiled at run time
  // and loaded for this device with the launch configuration the compile
  // reports, memoized for the process. Call it outside CUDA graph capture.
  [[nodiscard]] const TritonCubin& tilelang_cubin(const std::string& entry_json) const;

  // Execute an original Inductor tensor program using its recorded CUDA
  // launches. Compilation/loading occur only on an uncaptured shape miss.
  [[nodiscard]] at::Tensor inductor_operation(std::string_view operation,
                                              const std::vector<at::Tensor>& inputs) const;

  // The DeepGEMM kernel the sidecar compiles from `entry_json` ({"header":
  // ..., "function": ..., "template_arguments": [...]}, the instantiation
  // the build's sgl-deep-gemm JIT generates for the caller's configuration,
  // tools/aot/deep_gemm_kernels.py), loaded for this device with the launch
  // shape the instantiation implies, memoized for the process. The caller
  // sets its dynamic shared memory. Call it outside CUDA graph capture.
  [[nodiscard]] TritonCubin& deep_gemm_cubin(const std::string& entry_json,
                                             std::uint32_t threads_per_block,
                                             std::uint32_t cluster_size) const;

  // The plan of one humming expert GEMM (tools/aot/humming_kernels.py) the
  // sidecar compiles with the build's humming-kernels release on this device:
  // resolved configuration, tuning intervals with verified cubin paths and
  // the weight repack kernel. Memoized for the process; call it outside CUDA
  // graph capture.
  [[nodiscard]] const json::Value& humming_plan(const std::string& entry_json) const;

  // The compile device (index among the visible devices, SM count).
  [[nodiscard]] const CompileDevice& compile_device() const noexcept { return compile_device_; }

  // Launches the cubin of `kernel` compiled for the specialization key
  // args.key(options_repr) (compiled on its first launch). `kernel` is the
  // Triton function name, e.g. "fused_gdn_gating_kernel".
  void launch_triton(std::string_view kernel, TritonLaunchArgs& args,
                     std::string_view options_repr,
                     std::array<std::uint32_t, 3> grid,
                     CUstream stream) const;

  // Resolve a Triton specialization during startup without executing it.
  // Uses the same cache, provenance checks and capture boundary as a launch.
  void prepare_triton(std::string_view kernel, const std::string& key) const;

  [[nodiscard]] bool runtime_compile_enabled() const noexcept { return compiler_ != nullptr; }

  // DeepGEMM's runtime on this device (kernels compiled by the sidecar on
  // first use); created on first use. Requires a format-4 manifest.
  [[nodiscard]] DeepGemmAot& deep_gemm() const;

  // Parsed JSON of the package data file registered under `name`.
  [[nodiscard]] const json::Value& data(std::string_view name) const;

  [[nodiscard]] int device_index() const noexcept { return device_index_; }
  [[nodiscard]] std::shared_ptr<const AotKernelPackage> package() const noexcept {
    return package_;
  }
  [[nodiscard]] const KernelManifest& manifest() const noexcept {
    return package_->manifest();
  }

 private:
  const KernelArtifactRecord& module_record(std::string_view operation) const;
  const TritonCubin& compiled_cubin(std::string_view kernel, const std::string& key,
                                    CUstream stream) const;
  // The sidecar, or a clear error naming `what` when the package does not
  // compile its Python-DSL kernels at run time.
  TritonCompileSidecar& compiler(const std::string& what) const;
  // Throws unless `stream` is provably not capturing (a failed query counts
  // as capturing): compiles and module loads cannot run inside a capture.
  static void require_not_capturing(cudaStream_t stream, const std::string& what);
  // The stream this device's callers launch on (c10's current stream).
  [[nodiscard]] cudaStream_t current_stream() const;

  std::shared_ptr<const AotKernelPackage> package_;
  int device_index_;
  CompileDevice compile_device_;
  mutable std::mutex mutex_;
  mutable std::map<std::string, std::unique_ptr<AotLibrary>, std::less<>>
      libraries_;
  mutable std::map<std::string, json::Value, std::less<>> data_;
  mutable std::unique_ptr<DeepGemmAot> deep_gemm_;
  // Runtime compile: the sidecar and what it compiled so far.
  std::shared_ptr<TritonCompileSidecar> compiler_;
  mutable std::mutex compile_mutex_;
  mutable std::map<std::pair<std::string, std::string>, std::unique_ptr<TritonCubin>>
      compiled_;
  mutable std::map<std::string, std::unique_ptr<AotLibrary>, std::less<>> compiled_modules_;
  mutable std::map<std::string, CompiledFlashinferModule, std::less<>> compiled_flashinfer_;
  mutable std::map<std::string, CompiledCuteModule, std::less<>> compiled_cute_;
  mutable std::map<std::string, CompiledTileLangModule, std::less<>> compiled_tilelang_;
  mutable std::map<std::string, std::unique_ptr<TritonCubin>, std::less<>> tilelang_cubins_;
  mutable std::map<std::string, std::unique_ptr<TritonCubin>, std::less<>> deep_gemm_cubins_;
  mutable std::map<std::string, json::Value, std::less<>> humming_plans_;
  struct InductorPlan;
  mutable std::map<std::string, std::unique_ptr<InductorPlan>, std::less<>> inductor_plans_;
  mutable std::map<std::string, std::vector<std::string>, std::less<>> inductor_history_;
};

// Legacy path-based consumers (communication and CUDA-driver diagnostics)
// resolve through the same recipe/cache contract after binding their device.
[[nodiscard]] CompiledFlashinferModule compile_flashinfer_module(
    const AotKernelPackage& package, int device, std::string_view operation);

}  // namespace qvac_grid
