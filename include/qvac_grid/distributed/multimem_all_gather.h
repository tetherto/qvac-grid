#pragma once

// Guarded multimem all-gather: each rank stores its [T, H/TP] shard into a
// multicast symmetric buffer with one multimem.st pass (the
// _all_gather_kernel_inner Triton kernel, compiled at run time like every
// Triton kernel), instead of an NCCL ring. LogitsProcessor gathers the
// vocab-parallel logits through it.

#include <ATen/ATen.h>
#include <c10/util/intrusive_ptr.h>

#include <cstdint>
#include <memory>
#include <string>

namespace c10d::symmetric_memory {
class SymmetricMemory;
}  // namespace c10d::symmetric_memory

namespace qvac_grid {

class NcclGroup;
class PackageKernels;
class SymmetricMemoryGroup;

// The kernel's launch constants.
inline constexpr std::int64_t kMultimemAllGatherBlockThreads = 1024;
inline constexpr std::int64_t kMultimemAllGatherNumelPerThread = 8;
inline constexpr std::int64_t kMultimemAllGatherMinBlocks = 4;
inline constexpr std::int64_t kMultimemAllGatherMaxBlocks = 32;

// MultimemAllGatherState: the rendezvoused [max_tokens, hidden] bf16 buffer.
struct MultimemAllGatherState {
  int rank_in_group = 0;
  int world_size = 0;
  std::int64_t max_token_num = 0;
  std::int64_t hidden_dim = 0;
  at::Tensor comm_buff;
  c10::intrusive_ptr<c10d::symmetric_memory::SymmetricMemory> symm_mem_hdl;
};

// create_state: collective, outside CUDA-graph capture. Raises the
// process-wide signal pad to _MAX_BLOCKS * world_size uint32 slots first.
[[nodiscard]] MultimemAllGatherState multimem_all_gather_create_state(
    SymmetricMemoryGroup& group, std::int64_t max_tokens, std::int64_t hidden_size);

// all_gather_inner(state, hidden_states, tp_hidden_dim, skip_entry_sync,
// safe=False): launches the kernel on the current stream and returns the
// [T, tp_hidden_dim] view of the buffer (valid until the next collective).
[[nodiscard]] at::Tensor multimem_all_gather_inner(const PackageKernels& kernels,
                                                   const MultimemAllGatherState& state,
                                                   const at::Tensor& hidden_states,
                                                   std::int64_t tp_hidden_dim,
                                                   bool skip_entry_sync);

// recommended_max_tokens(include_prefill, floor): the spec-decode batch
// (max_running_requests * max(speculative_num_draft_tokens,
// speculative_eagle_topk, 1)), plus a prefill chunk when include_prefill,
// and at least `floor`.
[[nodiscard]] std::int64_t multimem_all_gather_recommended_max_tokens(
    std::int64_t max_running_requests, std::int64_t speculative_num_draft_tokens,
    std::int64_t speculative_eagle_topk, std::int64_t chunked_prefill_size,
    std::int64_t max_prefill_tokens, bool include_prefill, std::int64_t floor);

// MultimemAllGatherer: the guarded entry point. The buffer is built on the
// first eager call (a call under capture before that keeps NCCL and retries
// later); inputs outside the kernel's dtype/shape/alignment contract, and
// groups without multicast (with a warning), use the group's NCCL
// all-gather. Guards use TP-replicated quantities so every rank picks the
// same path. skip_entry_sync drops the entry barrier; only safe when a
// cross-rank sync sits between consecutive calls.
class MultimemAllGatherer final {
 public:
  // `kernels` compiles and launches the Triton kernel on the group's device
  // and must outlive the gatherer.
  MultimemAllGatherer(std::shared_ptr<NcclGroup> group, const PackageKernels& kernels,
                      std::int64_t max_tokens, bool enabled = true,
                      bool skip_entry_sync = false);
  ~MultimemAllGatherer();
  MultimemAllGatherer(const MultimemAllGatherer&) = delete;
  MultimemAllGatherer& operator=(const MultimemAllGatherer&) = delete;

  // [T, H/TP] -> [T, H] along the last dimension.
  [[nodiscard]] at::Tensor operator()(const at::Tensor& x);

  // True once the symmetric buffer exists (later calls may use the kernel).
  [[nodiscard]] bool built() const noexcept { return status_ == Status::kReady; }
  // True when this gatherer will only ever use NCCL.
  [[nodiscard]] bool disabled() const noexcept { return status_ == Status::kDisabled; }
  [[nodiscard]] std::int64_t max_tokens() const noexcept { return max_tokens_; }
  [[nodiscard]] std::uint64_t multimem_calls() const noexcept { return multimem_calls_; }
  [[nodiscard]] std::uint64_t nccl_calls() const noexcept { return nccl_calls_; }

 private:
  enum class Status { kUninit, kDisabled, kReady };
  // Status::kReady, kDisabled (with a warning), or kUninit under capture.
  Status build(const at::Tensor& x);

  std::shared_ptr<NcclGroup> group_;
  const PackageKernels* kernels_ = nullptr;
  std::int64_t max_tokens_ = 0;
  bool skip_entry_sync_ = false;
  Status status_ = Status::kUninit;
  std::shared_ptr<SymmetricMemoryGroup> symmetric_group_;
  MultimemAllGatherState state_;
  std::uint64_t multimem_calls_ = 0;
  std::uint64_t nccl_calls_ = 0;
};

}  // namespace qvac_grid
