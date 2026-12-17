#include "qvac_grid/distributed/multimem_all_gather.h"

#include "qvac_grid/distributed/nccl_group.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/distributed/symmetric_memory.h"
#include "qvac_grid/kernels/triton_specialization.h"

#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime_api.h>
#include <torch/csrc/distributed/c10d/symm_mem/SymmetricMemory.hpp>

#include <algorithm>
#include <cstdio>
#include <exception>
#include <stdexcept>
#include <string>
#include <utility>

namespace qvac_grid {
namespace {

// The JITFunction launch options (num_warps = block threads / 32), as its
// specialization key records them.
constexpr const char* kLaunchOptions =
    "{'num_warps': 32, 'debug': False, 'instrumentation_mode': ''}";

bool stream_capturing(int device) {
  cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
  const cudaError_t result = cudaStreamIsCapturing(
      c10::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(device)).stream(), &status);
  // A failed query counts as capturing: nothing is allocated.
  return result != cudaSuccess || status != cudaStreamCaptureStatusNone;
}

void require(bool condition, const std::string& message) {
  if (!condition) throw std::invalid_argument("multimem all-gather: " + message);
}

// _all_gather_kernel_inner's launch arguments, for kMultimemAllGatherMinBlocks
// blocks of kMultimemAllGatherBlockThreads threads (num_warps = threads / 32)
// that store kMultimemAllGatherNumelPerThread elements per thread.
TritonLaunchArgs multimem_all_gather_args(const MultimemAllGatherState& state,
                                          const at::Tensor& hidden_states,
                                          std::int64_t tp_hidden_dim, bool skip_entry_sync) {
  const std::int64_t local_hidden = tp_hidden_dim / state.world_size;
  TritonLaunchArgs args;
  args.pointer(hidden_states)
      .integer(reinterpret_cast<std::int64_t>(state.symm_mem_hdl->get_multicast_ptr()))
      .integer(reinterpret_cast<std::int64_t>(state.symm_mem_hdl->get_signal_pad_ptrs_dev()))
      .integer(hidden_states.size(0))
      .integer(local_hidden * state.rank_in_group)
      .constexpr_int(local_hidden)
      .constexpr_int(state.hidden_dim)
      .constexpr_int(kMultimemAllGatherBlockThreads)
      .constexpr_int(kMultimemAllGatherNumelPerThread)
      .constexpr_int(state.symm_mem_hdl->get_rank())
      .constexpr_int(state.symm_mem_hdl->get_world_size())
      .constexpr_int(skip_entry_sync ? 1 : 0);
  return args;
}

}  // namespace

MultimemAllGatherState multimem_all_gather_create_state(SymmetricMemoryGroup& group,
                                                        std::int64_t max_tokens,
                                                        std::int64_t hidden_size) {
  require(hidden_size % kMultimemAllGatherNumelPerThread == 0,
          "hidden_size=" + std::to_string(hidden_size) + " must be a multiple of " +
              std::to_string(kMultimemAllGatherNumelPerThread) +
              " bf16 for 16-byte multimem.st row alignment");
  // Pad holds _MAX_BLOCKS * world_size uint32 slots; max() never shrinks it.
  const std::size_t pad_bytes =
      static_cast<std::size_t>(kMultimemAllGatherMaxBlocks * group.world_size() * 4);
  SymmetricMemoryGroup::set_signal_pad_size(
      std::max(SymmetricMemoryGroup::signal_pad_size(), pad_bytes));
  auto allocation = group.empty({max_tokens, hidden_size}, at::kBFloat16);
  if (allocation.handle->get_rank() != group.rank())
    throw std::runtime_error("symm_mem handle rank " +
                             std::to_string(allocation.handle->get_rank()) +
                             " != rank_in_group " + std::to_string(group.rank()) +
                             "; the hidden-shard offset would be wrong");
  MultimemAllGatherState state;
  state.rank_in_group = group.rank();
  state.world_size = group.world_size();
  state.max_token_num = max_tokens;
  state.hidden_dim = hidden_size;
  state.comm_buff = std::move(allocation.tensor);
  state.symm_mem_hdl = std::move(allocation.handle);
  return state;
}

at::Tensor multimem_all_gather_inner(const PackageKernels& kernels,
                                     const MultimemAllGatherState& state,
                                     const at::Tensor& hidden_states, std::int64_t tp_hidden_dim,
                                     bool skip_entry_sync) {
  const std::int64_t world_size = state.world_size;
  require(hidden_states.scalar_type() == at::kBFloat16, "Only bfloat16 is supported");
  require(hidden_states.dim() == 2 && hidden_states.is_contiguous(),
          "hidden_states must be a contiguous matrix");
  require(reinterpret_cast<std::uintptr_t>(hidden_states.data_ptr()) % 16 == 0,
          "hidden_states must be 16-byte aligned for 128-bit multimem.st");
  require(tp_hidden_dim % world_size == 0,
          "tp_hidden_dim=" + std::to_string(tp_hidden_dim) +
              " must be divisible by world_size=" + std::to_string(world_size));
  const std::int64_t local_hidden = tp_hidden_dim / world_size;
  require(local_hidden % kMultimemAllGatherNumelPerThread == 0,
          "per-rank hidden shard (" + std::to_string(local_hidden) + ") must be a multiple of " +
              std::to_string(kMultimemAllGatherNumelPerThread) + " bf16");
  require(tp_hidden_dim <= state.hidden_dim, "comm buffer too narrow");
  const std::int64_t total_tokens = hidden_states.size(0);
  require(hidden_states.size(1) == local_hidden, "input hidden != this rank's shard");
  require(total_tokens <= state.max_token_num, "total_tokens exceeds max_token_num");

  TritonLaunchArgs args =
      multimem_all_gather_args(state, hidden_states, tp_hidden_dim, skip_entry_sync);
  kernels.launch_triton(
      "_all_gather_kernel_inner", args, kLaunchOptions,
      {static_cast<std::uint32_t>(kMultimemAllGatherMinBlocks), 1, 1},
      reinterpret_cast<CUstream>(
          c10::cuda::getCurrentCUDAStream(hidden_states.device().index()).stream()));
  return state.comm_buff.narrow(0, 0, total_tokens).narrow(1, 0, tp_hidden_dim);
}

std::int64_t multimem_all_gather_recommended_max_tokens(
    std::int64_t max_running_requests, std::int64_t speculative_num_draft_tokens,
    std::int64_t speculative_eagle_topk, std::int64_t chunked_prefill_size,
    std::int64_t max_prefill_tokens, bool include_prefill, std::int64_t floor) {
  const auto positive = [](std::int64_t value) { return value > 0 ? value : 0; };
  std::int64_t tokens =
      positive(max_running_requests) *
      std::max({positive(speculative_num_draft_tokens), positive(speculative_eagle_topk),
                std::int64_t{1}});
  if (include_prefill)
    tokens = std::max({tokens, positive(chunked_prefill_size), positive(max_prefill_tokens)});
  return std::max(tokens, floor);
}

MultimemAllGatherer::MultimemAllGatherer(std::shared_ptr<NcclGroup> group,
                                         const PackageKernels& kernels,
                                         std::int64_t max_tokens, bool enabled,
                                         bool skip_entry_sync)
    : group_(std::move(group)),
      kernels_(&kernels),
      max_tokens_(max_tokens),
      skip_entry_sync_(skip_entry_sync),
      status_(enabled ? Status::kUninit : Status::kDisabled) {
  if (!group_) throw std::invalid_argument("MultimemAllGatherer needs a group");
  // A TP group spanning nodes would disable the gatherer; process-rank groups
  // are always within one node.
}

MultimemAllGatherer::~MultimemAllGatherer() = default;

MultimemAllGatherer::Status MultimemAllGatherer::build(const at::Tensor& x) {
  if (x.dim() != 2 || x.scalar_type() != at::kBFloat16) return Status::kDisabled;
  // Can't allocate under capture; retry later.
  if (stream_capturing(group_->devices().front())) return Status::kUninit;
  if (x.size(-1) % kMultimemAllGatherNumelPerThread != 0) return Status::kDisabled;
  // World size 1 and the single-process layouts gather without symmetric
  // memory.
  if (group_->world_size() <= 1 || !group_->process_rank_mode()) return Status::kDisabled;
  try {
    symmetric_group_ = group_->symmetric_memory();
    state_ = multimem_all_gather_create_state(*symmetric_group_, max_tokens_,
                                              x.size(-1) * group_->world_size());
    if (state_.symm_mem_hdl->get_multicast_ptr() == nullptr) {
      // No multicast for this world size / arch; multimem.st would write
      // nowhere. Fall back to NCCL.
      std::fprintf(stderr, "multimem all-gather disabled (no multicast for world_size=%lld)\n",
                   static_cast<long long>(group_->world_size()));
      state_ = MultimemAllGatherState{};
      return Status::kDisabled;
    }
  } catch (const std::exception& error) {
    std::fprintf(stderr, "multimem all-gather disabled (%s)\n", error.what());
    state_ = MultimemAllGatherState{};
    return Status::kDisabled;
  }
  // The token count is the only launch value that changes the key: compile
  // its classes (1, a multiple of 16, other) now rather than on the first
  // served batch of each.
  for (const std::int64_t tokens : {1, 16, 17})
    if (tokens <= state_.max_token_num)
      kernels_->prepare_triton("_all_gather_kernel_inner",
          multimem_all_gather_args(state_, triton_key_tensor(at::kBFloat16, {tokens, x.size(-1)}),
                                   x.size(-1) * group_->world_size(), skip_entry_sync_)
              .key(kLaunchOptions));
  return Status::kReady;
}

at::Tensor MultimemAllGatherer::operator()(const at::Tensor& x) {
  if (status_ == Status::kUninit) status_ = build(x);
  if (status_ == Status::kReady && x.scalar_type() == at::kBFloat16 && x.dim() == 2 &&
      x.is_contiguous() && x.size(0) > 0 && x.size(0) <= state_.max_token_num &&
      reinterpret_cast<std::uintptr_t>(x.data_ptr()) % 16 == 0 &&
      x.size(-1) * state_.world_size <= state_.hidden_dim) {
    ++multimem_calls_;
    return multimem_all_gather_inner(*kernels_, state_, x, x.size(-1) * state_.world_size,
                                     skip_entry_sync_);
  }
  ++nccl_calls_;
  return group_->all_gather(x);
}

}  // namespace qvac_grid
