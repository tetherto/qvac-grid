#pragma once

// CustomAllReduceV2 for the coordinating-process layout: one process drives
// every rank's device. The kernels are the sglang JIT kernel package's
// distributed kernels, built ahead of time (the communicator and
// custom_all_reduce_<dtype>_<world>_true package modules). The dispatch table
// is shipped as the package data file custom_all_reduce_v2
// (tools/aot/custom_all_reduce_v2_config.py).

#include "qvac_grid/utils/json.h"

#include <array>
#include <ATen/ATen.h>

#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string_view>
#include <vector>

namespace qvac_grid {

class SymmetricMemoryGroup;
class SymmetricWorkspaceRegistry;
struct WorkspaceLease;

// envs.SGLANG_CUSTOM_ALL_REDUCE_V2_MAX_SIZE_KB default (16 MiB).
inline constexpr std::int64_t kCustomAllReduceV2DefaultMaxSize = 16 * 1024 * 1024;
// _MAX_GRAPH_INPUTS: rows of the CUDA-graph input pointer table.
inline constexpr std::int64_t kCustomAllReduceV2MaxGraphInputs = 131072;

// The algorithm size ranges of one dispatch context (CUDA-graph capture or
// eager).
struct CustomAllReduceV2Heuristic {
  std::int64_t one_shot_push_threshold = 0;
  std::int64_t one_shot_pull_threshold = 0;
  std::int64_t two_shot_pull_threshold = 0;
  std::int64_t mc_min_bytes = 0;  // Range(0, 0): multicast disabled
  std::int64_t mc_max_bytes = 0;
  std::int64_t two_shot_push_threshold = 0;  // 0: 2shot_push disabled

  [[nodiscard]] bool mc_contains(std::int64_t nbytes) const noexcept {
    return mc_min_bytes <= nbytes && nbytes <= mc_max_bytes;
  }
  // Per-slot push plane bytes this heuristic needs.
  [[nodiscard]] std::int64_t max_push_bytes(std::int64_t world_size) const noexcept;
  [[nodiscard]] std::int64_t max_pull_bytes() const noexcept;
  [[nodiscard]] CustomAllReduceV2Heuristic clip(std::int64_t max_push_bytes,
                                                std::int64_t max_pull_bytes,
                                                std::int64_t world_size) const noexcept;
};

// A 2shot_push slot holds a partial and a gathered half of one
// ceil(nbytes / world_size) chunk, in 16-byte vectors.
[[nodiscard]] std::int64_t custom_all_reduce_v2_two_shot_push_slot_bytes(
    std::int64_t nbytes, std::int64_t world_size) noexcept;
// two_shot_push_max_bytes: the largest tensor a slot of slot_bytes fits.
[[nodiscard]] std::int64_t custom_all_reduce_v2_two_shot_push_max_bytes(
    std::int64_t slot_bytes, std::int64_t world_size) noexcept;

// The all-reduce config for one world size, with the SM-count-derived block
// counts resolved for the device.
struct CustomAllReduceV2Config {
  CustomAllReduceV2Heuristic graph;
  CustomAllReduceV2Heuristic eager;
  std::int64_t num_push_blocks = 0;
  std::int64_t num_pull_blocks = 0;
  std::optional<std::int64_t> num_mc_blocks;  // nullopt: no multicast
  // The SM count that sizes the shared-epoch semaphores
  // (one rank-local epoch counter word per communicator).
  std::int64_t workspace_sm_count = 0;

  [[nodiscard]] std::int64_t max_push_bytes(std::int64_t world_size) const noexcept;
  [[nodiscard]] std::int64_t max_pull_bytes() const noexcept;
};

// get_all_reduce_config for every supported world size (the map's keys are
// get_supported_world_sizes()), from the package table and the SM count.
[[nodiscard]] std::map<std::int64_t, CustomAllReduceV2Config> custom_all_reduce_v2_configs(
    const json::Value& table, std::int64_t sm_count);

// The workspace sizes and clipped config a CustomAllReduceV2 derives: per rank
// one symmetric allocation laid out as
// [2 * world_size push slots | pull buffer | pull semaphores].
struct CustomAllReduceV2Layout {
  CustomAllReduceV2Config config;
  std::int64_t max_push_size = 0;
  std::int64_t max_pull_size = 0;
  std::int64_t max_size = 0;
  std::int64_t push_bytes = 0;
  std::int64_t pull_offset = 0;
  std::int64_t semaphore_offset = 0;
  std::int64_t total_bytes = 0;
};
[[nodiscard]] CustomAllReduceV2Layout custom_all_reduce_v2_layout(
    const CustomAllReduceV2Config& base, std::int64_t world_size,
    std::int64_t max_size = kCustomAllReduceV2DefaultMaxSize);

// The all-reduce algorithms the kernels implement.
enum class CustomAllReduceV2Algo { OneShotPush, OneShotPull, TwoShotPull, TwoShotPush };
[[nodiscard]] std::string_view custom_all_reduce_v2_algo_name(CustomAllReduceV2Algo algo) noexcept;
struct CustomAllReduceV2Choice {
  CustomAllReduceV2Algo algo = CustomAllReduceV2Algo::OneShotPush;
  bool use_graph = false;
  bool use_multicast = false;
};

// Picks the algorithm and config of a reduction; nullopt means NCCL takes it.
[[nodiscard]] std::optional<CustomAllReduceV2Choice> custom_all_reduce_v2_pick(
    const CustomAllReduceV2Config& config, std::int64_t nbytes, bool can_use_graph) noexcept;
// The largest byte count up to which custom_all_reduce_v2_pick takes every
// size (multiples of 16) in both dispatch contexts. Every algorithm sums the
// ranks in rank order in fp32 (NVLS: .acc::f32) and rounds once, so a row's
// result does not depend on the reduction's size there; above it NCCL
// partitions the buffer by its total size.
[[nodiscard]] std::int64_t custom_all_reduce_v2_size_invariant_bytes(
    const CustomAllReduceV2Config& config) noexcept;

// The kernels a CustomAllReduceV2 launches, as TVM-FFI safe-call
// entrypoints (TVMFFISafeCallType): the communicator module's
// register_communicator and the world size's all_reduce.
struct CustomAllReduceV2Kernels {
  void* register_communicator = nullptr;
  void* all_reduce = nullptr;
};

// The process-rank layout: this process runs one rank of a world_size group on
// `device`, and `all_gather` returns every rank's copy of a byte string over
// the TP group, in rank order. Every rank must pass strings of the same length.
// `symmetric_memory`, the group's c10d registration, holds the workspace, with
// its multicast address when the devices have one; without it the workspace is
// ordinary device memory mapped through cudaIpc handles, and a configuration
// that would use multicast is refused.
struct CustomAllReduceV2ProcessRank {
  int device = -1;
  std::int64_t rank = 0;
  std::int64_t world_size = 0;
  std::function<std::vector<std::vector<std::uint8_t>>(const std::vector<std::uint8_t>&)>
      all_gather;
  std::shared_ptr<SymmetricMemoryGroup> symmetric_memory;
  std::shared_ptr<SymmetricWorkspaceRegistry> workspaces;
};

// One communicator per rank this process runs. A process-rank worker with the
// group's symmetric memory allocates its workspace there and enables multicast
// (NVLS) where the allocation has a multicast address. Otherwise each rank's
// allocation is ordinary device memory: one process driving every rank's device
// reads its peers' through CUDA peer access, and a process-rank worker maps its
// peers' through cudaIpc handles exchanged over the group; neither has
// multicast, so the constructor then refuses a world size whose config uses it
// on devices that support it. CUDA-graph inputs are registered by exchanging
// cudaIpc handles over the group (peer pointers within one process).
class CustomAllReduceV2 final {
 public:
  CustomAllReduceV2(std::vector<int> devices, const CustomAllReduceV2Config& config,
                    CustomAllReduceV2Kernels kernels);
  CustomAllReduceV2(CustomAllReduceV2ProcessRank process, const CustomAllReduceV2Config& config,
                    CustomAllReduceV2Kernels kernels);
  ~CustomAllReduceV2();

  // close(): every rank waits for the others before the peer mappings go. A
  // no-op for one process driving every rank.
  void close();

  CustomAllReduceV2(const CustomAllReduceV2&) = delete;
  CustomAllReduceV2& operator=(const CustomAllReduceV2&) = delete;

  // should_custom_ar for the tensors of one reduction, one per rank this
  // process runs.
  [[nodiscard]] bool should_custom_ar(const std::vector<at::Tensor>& inputs) const;
  // custom_all_reduce on every rank this process runs; returns the reduced
  // tensors.
  [[nodiscard]] std::vector<at::Tensor> all_reduce(const std::vector<at::Tensor>& inputs);

  // A capture scope: graph-mode algorithms are allowed while one is alive and
  // the rank streams are capturing. Hold it across a whole CUDA-graph capture,
  // warm-up included, then call finish() to register the captured inputs in the
  // device pointer tables. A capture destroyed unfinished, for example by a
  // failed graph capture, discards its inputs.
  class Capture final {
   public:
    explicit Capture(CustomAllReduceV2* owner) noexcept;
    ~Capture();
    Capture(Capture&& other) noexcept;
    Capture(const Capture&) = delete;
    Capture& operator=(const Capture&) = delete;
    Capture& operator=(Capture&&) = delete;

    void finish();

   private:
    CustomAllReduceV2* owner_;
  };
  [[nodiscard]] Capture capture();

  [[nodiscard]] const CustomAllReduceV2Layout& layout() const noexcept;
  [[nodiscard]] std::uint64_t call_count() const noexcept;
  // The same multicast plane used by NVLinkVocabGather. No model or second
  // communicator owns these workspaces/counters.
  [[nodiscard]] bool has_multicast() const noexcept;
  [[nodiscard]] bool has_pull_plane() const noexcept;
  [[nodiscard]] std::int64_t max_push_size() const noexcept;
  [[nodiscard]] std::int64_t max_pull_size() const noexcept;
  [[nodiscard]] bool uses_shared_workspace() const noexcept;
  // Grows the pull plane to `bytes` for reduce_scatter_two_shot(exact=false);
  // the all-reduce's own size ranges do not change. Every rank calls it with
  // the same size, before the first collective. False (unchanged) without a
  // shared multicast workspace or once it is in use.
  bool reserve_pull_bytes(std::int64_t bytes);
  // Consumer lease over the group's registered custom-AR push slot.
  [[nodiscard]] WorkspaceLease request_workspace(std::string owner, bool pull_semaphores);
  void all_gather_push(void* kernel,const at::Tensor& input,at::Tensor& output);
  // Runs a packaged kernel that does MoE finalize, shared add, all-reduce and
  // HC post in one launch over this group's push plane.
  void moe_finalize_all_reduce_mhc_post(void* kernel, const at::Tensor& out,
      const at::Tensor& gemm2_out, const at::Tensor& permuted_idx,
      const at::Tensor& expert_weights, const at::Tensor& shared_output,
      const at::Tensor& mhc_out, const at::Tensor& residual, const at::Tensor& post,
      const at::Tensor& comb);
  // The same kernel family without a shared expert output (attention post); it
  // also writes the next sublayer's combined and RMS-normalized input.
  void all_reduce_mhc_post_combine_norm(void* kernel, const at::Tensor& out,
      const at::Tensor& partial, const at::Tensor& permuted_idx,
      const at::Tensor& weights, const at::Tensor& mhc_out, const at::Tensor& residual,
      const at::Tensor& post, const at::Tensor& comb, const at::Tensor& pre,
      const at::Tensor& norm_weight, double eps, const at::Tensor& normalized);
  // moe_finalize_all_reduce_mhc_post plus the next sublayer's combine, RMSNorm
  // and MXFP8 quantization of the normalized rows.
  void moe_finalize_all_reduce_mhc_post_combine_norm_quant(void* kernel, const at::Tensor& out,
      const at::Tensor& gemm2_out, const at::Tensor& permuted_idx, const at::Tensor& expert_weights,
      const at::Tensor& shared_output, const at::Tensor& mhc_out, const at::Tensor& residual,
      const at::Tensor& post, const at::Tensor& comb, const at::Tensor& pre,
      const at::Tensor& norm_weight, double eps, const at::Tensor& normalized,
      const at::Tensor& quantized, const at::Tensor& scales);
  // The push plane's default launch width. Kernels may launch any grid: the
  // plane's single phase counter is committed once per launch.
  [[nodiscard]] std::int64_t push_blocks() const noexcept;
  // Whether moe_finalize_all_reduce_mhc_post can run here: one local rank and
  // a build with TVM FFI support.
  [[nodiscard]] bool supports_moe_finalize_mhc_post() const noexcept;
  void all_gather_pull(void* kernel,const at::Tensor& input,at::Tensor& output,std::int64_t multicast_output);
  // The same exchange for rows held as four columns (dp_column_gather): every
  // rank's part of each column goes to its place in the multicast output.
  void all_gather_columns(void* kernel,const std::array<at::Tensor,4>& columns,std::int64_t multicast_output,
                          std::int64_t output_bytes,std::int64_t by_group);
  // For a reduction of `nbytes` issued now (eagerly or under capture): whether
  // all_reduce would run 2shot_pull with multicast (true) or without (false);
  // nullopt for any other algorithm or size.
  [[nodiscard]] std::optional<bool> two_shot_pull_multicast(std::int64_t nbytes) const;
  // The reduce-scatter half of that 2shot_pull (a packaged
  // DpReduceScatter kernel): `output` receives this rank's equal slot of the
  // sum of every rank's `input`, bit-identical to all_reduce's result there.
  // `multicast` is two_shot_pull_multicast(input bytes). With `exact`
  // false the size may lie outside that range (any size the pull plane
  // holds, multicast): the sum is the same set of rows in another order.
  void reduce_scatter_two_shot(void* kernel, const at::Tensor& input, at::Tensor& output,
                               bool multicast, bool exact = true);
  // A packaged DpSparseReduceScatter kernel: this rank's equal slot of the
  // sum of every rank's [rows, width] `input`, reading only rows a peer
  // contributed to. The plane holds the input and 8 flag bytes per own row.
  void reduce_scatter_sparse(void* kernel, const at::Tensor& input, at::Tensor& output);
  // Its by-ids form, for an `input` in this rank's ring_stage memory: `ids`
  // are the experts of this rank's own rows ([rows, topk] int32).
  void reduce_scatter_sparse_by_ids(void* kernel, const at::Tensor& input, at::Tensor& output,
                                    const at::Tensor& ids, std::int64_t experts_per_rank);
  // A packaged DpRingReduceScatter kernel over the pull plane: `output`
  // (which may be this rank's slot of `input`) receives this rank's equal
  // slot of the sum of every rank's `input`, added in ring order after this
  // rank with one element-type rounding per add. `input` must fit the plane.
  void reduce_scatter_ring(void* kernel, const at::Tensor& input, at::Tensor& output);
  // This rank's pull staging memory for an `nbytes` ring reduce-scatter
  // input (the ring module's ring_stage entry). Partials written there and
  // passed as `input` skip the staging copy; `output` must then be other
  // memory. Valid until this rank's next pull collective.
  [[nodiscard]] void* ring_stage(void* kernel, const at::Device& device, std::int64_t nbytes);


 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace qvac_grid
