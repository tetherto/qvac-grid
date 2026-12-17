#pragma once

#include <string>
#include <string_view>

namespace qvac_grid {

// Process-wide runtime options set once from command-line flags before any
// model is built, and read by the layers they change.

// --enable-deterministic-inference: batch-invariant execution mode.
void set_deterministic_inference(bool enabled) noexcept;
[[nodiscard]] bool deterministic_inference() noexcept;

// --enable-fused-hc-up-mix: hyperconnection mixes above 16 rows run the up
// projection, gate and stream mean as one kernel.
void set_fused_hc_up_mix(bool enabled) noexcept;
[[nodiscard]] bool fused_hc_up_mix() noexcept;

// --enable-fused-hc-combine-gate: hyperconnection combines above 32 rows
// normalize the next mix's input in the same kernel, and above 512 rows
// reduce the next combine's gate there too.
void set_fused_hc_combine_gate(bool enabled) noexcept;
[[nodiscard]] bool fused_hc_combine_gate() noexcept;

// --enable-split-k-qsa-decode: QSA decode and verify attention reads the
// selected K/V in place with the package's split-K kernel pair.
void set_split_k_qsa_decode(bool enabled) noexcept;
[[nodiscard]] bool split_k_qsa_decode() noexcept;

// --bf16-gemm-backend, transported to each worker before model construction.
void set_bf16_gemm_backend(std::string_view backend);
[[nodiscard]] std::string_view bf16_gemm_backend() noexcept;

// Return --fp8-gemm-backend unchanged, or auto when unset. Models resolve auto.
void set_fp8_gemm_backend(std::string_view backend);
[[nodiscard]] std::string fp8_gemm_backend();

// Temporarily enable PyTorch's expandable CUDA segments. ModelRunner's
// weight load holds one, so parameters pack into 2 MiB pages instead of
// leaving ordinary-segment remainders. The process's previous allocator
// settings are restored at scope exit, including during exception
// unwinding. Settings that name expandable_segments in
// PYTORCH_CUDA_ALLOC_CONF are left as set.
class ScopedExpandableCudaSegments final {
public:
  ScopedExpandableCudaSegments();
  ~ScopedExpandableCudaSegments() noexcept;

  ScopedExpandableCudaSegments(const ScopedExpandableCudaSegments &) = delete;
  ScopedExpandableCudaSegments &
  operator=(const ScopedExpandableCudaSegments &) = delete;

private:
  std::string previous_settings_;
  bool previous_expandable_ = false;
  bool changed_ = false;
};

// Called once startup is complete (weights, cache pools, CUDA graphs and
// their IPC-registered inputs). Releases the cached blocks startup left
// free, then makes later caching-allocator segments expandable, so serving
// activations of varying size grow one mapping instead of caching a new
// segment per size. Settings that name expandable_segments in
// PYTORCH_CUDA_ALLOC_CONF are left as set. Returns whether this call
// changed the allocator settings.
bool enable_serving_expandable_cuda_segments();

// Ordinary (cudaMalloc) segments for the scope's new allocations. CUDA graph
// capture holds one: collectives export captured inputs with
// cudaIpcGetMemHandle, which does not accept expandable (VMM) segments, and
// a capture can follow enable_serving_expandable_cuda_segments. Settings
// that name expandable_segments in PYTORCH_CUDA_ALLOC_CONF are left as set.
class ScopedOrdinaryCudaSegments final {
public:
  ScopedOrdinaryCudaSegments();
  ~ScopedOrdinaryCudaSegments() noexcept;

  ScopedOrdinaryCudaSegments(const ScopedOrdinaryCudaSegments &) = delete;
  ScopedOrdinaryCudaSegments &
  operator=(const ScopedOrdinaryCudaSegments &) = delete;

private:
  std::string previous_settings_;
  bool previous_expandable_ = false;
  bool changed_ = false;
};

}  // namespace qvac_grid
