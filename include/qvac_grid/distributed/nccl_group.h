#pragma once

#include "qvac_grid/distributed/custom_all_reduce_v2.h"

#include <ATen/ATen.h>
#include <nccl.h>

#include <cstdint>
#include <initializer_list>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace qvac_grid {

class FlashinferAllreduce;
struct FlashinferAllreduceRendezvous;
class SymmetricMemoryGroup;
class TorchSymmMemCommunicator;
class SymmetricWorkspaceRegistry;

// One rank's TP/EP collective group, initialized by ModelRunner. Startup
// transports the rank, world size and shared NCCL unique ID to each worker.
class NcclGroup final {
 public:
  explicit NcclGroup(
      std::vector<int> devices,
      std::string flashinfer_module = {},
      std::shared_ptr<FlashinferAllreduceRendezvous> rendezvous = nullptr,
      std::int64_t flashinfer_max_tokens = 128,
      std::int64_t flashinfer_hidden_size = 0,
      bool disable_custom_all_reduce = false);
  ~NcclGroup();

  // When an explicit group's NCCL communicator connects: at creation, or
  // lazily at its first collective or warmup_nccl.
  enum class Connect { kNow, kFirstUse };
  // Explicit subgroup bootstrap. Does not read or overwrite the process's
  // TP environment; several independent groups can coexist on one device.
  // As with GroupCoordinator, callers configure optional communicators after
  // creation and before graph capture. A singleton creates no CUDA context.
  [[nodiscard]] static std::shared_ptr<NcclGroup> create_process_group(
      int device, std::int64_t rank, std::int64_t world_size,
      const ncclUniqueId& unique_id, Connect connect = Connect::kNow);

  NcclGroup(const NcclGroup&) = delete;
  NcclGroup& operator=(const NcclGroup&) = delete;

  // All-reduce order: the FlashInfer all-reduce when its workspace covers the
  // tensors, else the custom all-reduce when it takes the size
  // (should_custom_ar), else the torch symmetric-memory all-reduce when
  // enabled and it takes the tensor (should_torch_symm_mem_allreduce), else
  // NCCL in place.
  void all_reduce_sum(std::vector<at::Tensor>& tensors);
  // The largest all_reduce_sum byte count up to which a row's result does
  // not depend on the reduction's size, eagerly and under CUDA-graph capture
  // alike: the custom all-reduce's range
  // (custom_all_reduce_v2_size_invariant_bytes), unbounded for one rank,
  // zero when NCCL takes every size. Above it NCCL (or the torch
  // symmetric-memory all-reduce) partitions the buffer by its total size.
  [[nodiscard]] std::int64_t size_invariant_all_reduce_bytes() const noexcept;
  // The FlashInfer fused all-reduce + residual add + RMSNorm on this group. On
  // success every device's hidden becomes the normed output and residual the
  // new residual (fresh tensors), and it returns true; it returns false,
  // touching nothing, when the group has no FlashInfer workspace covering the
  // shape. gamma is the norm's effective weight per device.
  [[nodiscard]] bool all_reduce_residual_rmsnorm(std::vector<at::Tensor>& hidden,
                                                 std::vector<at::Tensor>& residual,
                                                 const std::vector<at::Tensor>& gamma,
                                                 double eps);
  // For a one-tensor all_reduce_sum of `tensor` issued now: true or false when
  // it would run the custom all-reduce's 2shot_pull with or without
  // multicast (same dispatch order as all_reduce_sum: a custom-first range,
  // FlashInfer, the custom all-reduce, torch symmetric memory, NCCL); nullopt
  // when anything else would reduce it. DpRowTransport's reduce-scatter runs
  // only then, so its rows equal this all-reduce's.
  [[nodiscard]] std::optional<bool> custom_two_shot_pull_multicast(const at::Tensor& tensor) const;
  // ReduceOp.MIN in place, on NCCL (the token-id sync across TP ranks).
  void all_reduce_min(std::vector<at::Tensor>& tensors);
  // Returns once every rank of the group has reached it (a one-element NCCL
  // all-reduce the host waits on).
  void barrier();
  // Broadcast from rank `source`, one local tensor per rank.
  void broadcast(at::Tensor &tensor, std::int64_t source);
  // Output-buffered, rank-major collectives. Unlike all_gather below, these
  // do not concatenate the last (feature) dimension.
  void all_gather_into_tensor(at::Tensor& output, const at::Tensor& input);
  // All-gather into one output tensor per rank: per-rank shapes may differ
  // and destinations may be strided (e.g. vocabulary slices).
  void all_gather_into_tensors(std::vector<at::Tensor>& output, const at::Tensor& input);
  void reduce_scatter_tensor(at::Tensor& output, const at::Tensor& input);
  // all_gatherv / reduce_scatterv (one NCCL broadcast / reduce per root) and
  // all_to_all_single with splits (grouped send/recv).
  // Sizes count dim-0 rows per rank; buffers are contiguous on this device.
  // Equal sizes take the fixed-size collective.
  void all_gatherv(at::Tensor& output, const at::Tensor& input,
                   std::span<const std::int64_t> sizes);
  void reduce_scatterv(at::Tensor& output, const at::Tensor& input,
                       std::span<const std::int64_t> sizes);
  void all_to_all_single(at::Tensor& output, const at::Tensor& input,
                         std::span<const std::int64_t> output_splits,
                         std::span<const std::int64_t> input_splits);
  // Bypass floating-point custom collectives for IDs.
  void inplace_all_reduce(at::Tensor& tensor);
  [[nodiscard]] at::Tensor all_gather(const at::Tensor& tensor);
  [[nodiscard]] at::Tensor all_gather(const std::vector<at::Tensor>& tensors);
  // Every rank's copy of a byte string, in rank order; every rank passes one
  // of the same length. Process-rank groups only.
  [[nodiscard]] std::vector<std::vector<std::uint8_t>> all_gather_bytes(
      const std::vector<std::uint8_t>& bytes);
  [[nodiscard]] const std::vector<int>& devices() const;
  // GroupCoordinator's fixed-topology membership, before model profiling.
  // Deferred so constructing a TP1 identity group remains CPU-only.
  void initialize_active_ranks();
  // Warms the communicator on a separate stream before bootstrap measures
  // pre-model memory. Identity groups need no warmup. A derived attention-TP
  // group connects at first use; ModelRunner connects and warms it after the
  // pools are sized.
  void warmup_nccl();
  [[nodiscard]] bool nccl_warmed_up() const noexcept { return nccl_warmed_up_; }
  // A Connect::kFirstUse group whose communicator does not exist yet.
  [[nodiscard]] bool nccl_connect_pending() const noexcept { return pending_unique_id_.has_value(); }
  // A derived subgroup's handle exchanges (custom all-reduce, symmetric
  // memory) must not create an NCCL communicator before bootstrap measures
  // pre-model memory. Until this kFirstUse group connects, all_gather_bytes
  // rides parent (already connected) and keeps parent_ranks (this group's
  // members, in subgroup rank order). Every parent rank runs the same startup
  // exchanges in step.
  void gather_bytes_through_parent(std::shared_ptr<NcclGroup> parent,
                                   std::vector<std::int64_t> parent_ranks);
  [[nodiscard]] const at::Tensor& active_ranks() const { return active_ranks_; }
  [[nodiscard]] const at::Tensor& active_ranks_cpu() const { return active_ranks_cpu_; }
  [[nodiscard]] std::int64_t rank() const noexcept { return rank_; }
  [[nodiscard]] std::int64_t world_size() const noexcept { return world_size_; }
  [[nodiscard]] bool process_rank_mode() const noexcept {
    return world_size_ > 1;
  }
  // True for a one-device, one-rank group: collectives are identities and
  // no NCCL communicator exists.
  [[nodiscard]] bool single_rank_mode() const noexcept {
    return single_rank_mode_;
  }
  [[nodiscard]] bool flashinfer_allreduce_enabled() const;
  // The FlashInfer all-reduce fusion for a process-rank group built without
  // it: every rank decides after its peers' workspace preflights pass, and
  // the workspace is exchanged through the worker's rendezvous.
  void set_flashinfer_allreduce(std::string module,
                                std::shared_ptr<FlashinferAllreduceRendezvous> rendezvous,
                                std::int64_t max_tokens, std::int64_t hidden_size);
  [[nodiscard]] std::uint64_t flashinfer_allreduce_calls() const;
  // FlashinferAllreduce::set_oneshot_max_comm_mib on this group's FlashInfer
  // all-reduce (apply_flashinfer_allreduce_tuning); requires one.
  void set_flashinfer_allreduce_oneshot_max_comm_mib(double limit);
  // Plain all-reduce inputs of min_bytes..max_bytes go to the custom
  // all-reduce before FlashInfer's, where should_custom_ar takes them
  // (a package's flashinfer_allreduce table, apply_flashinfer_allreduce_tuning).
  void set_custom_all_reduce_first_bytes(std::int64_t min_bytes, std::int64_t max_bytes);
  // The custom all-reduce (CustomAllReduceV2) for this rank's group.
  void set_custom_all_reduce(std::unique_ptr<CustomAllReduceV2> custom_all_reduce);
  [[nodiscard]] bool custom_all_reduce_enabled() const noexcept {
    return custom_all_reduce_ != nullptr;
  }
  [[nodiscard]] CustomAllReduceV2* custom_all_reduce() noexcept {return custom_all_reduce_.get();}
  [[nodiscard]] const CustomAllReduceV2* custom_all_reduce() const noexcept {
    return custom_all_reduce_.get();
  }
  [[nodiscard]] std::uint64_t custom_all_reduce_calls() const;
  // This group's c10d symmetric-memory registration, created on first use.
  // Collective: every rank calls it at the same point. Process-rank groups
  // of at least two ranks only.
  [[nodiscard]] std::shared_ptr<SymmetricMemoryGroup> symmetric_memory();
  [[nodiscard]] std::shared_ptr<SymmetricWorkspaceRegistry> symmetric_workspaces();
  // --enable-torch-symm-mem: GroupCoordinator's torch_symm_mem_comm
  // (TorchSymmMemCommunicator), built now (collective). It stays disabled,
  // with a warning, for an unsupported compute capability or world size or
  // without multicast. A world size of one has none; group always owns one
  // local device.
  void enable_torch_symm_mem();
  [[nodiscard]] bool torch_symm_mem_enabled() const noexcept;
  [[nodiscard]] std::uint64_t torch_symm_mem_calls() const;
  // finalize_symm_workspaces for this group: allocate the shared symmetric
  // workspace its consumers have requested (collective on the group).
  void finalize_symmetric_workspaces();
  // The custom all-reduce's capture: hold the result across a whole
  // CUDA-graph capture of this group's collectives.
  [[nodiscard]] CustomAllReduceV2::Capture graph_capture();
  void shutdown();

 private:
  NcclGroup(int device, std::int64_t rank, std::int64_t world_size,
            const ncclUniqueId& unique_id, Connect connect);
  // This rank's communicator, connecting a kFirstUse group now (collective
  // on the group, outside any NCCL group call).
  ncclComm_t communicator();
  void connect_subgroup(const ncclUniqueId& unique_id);
  std::vector<int> devices_;
  std::vector<ncclComm_t> communicators_;
  std::optional<ncclUniqueId> pending_unique_id_;
  at::Tensor active_ranks_;
  at::Tensor active_ranks_cpu_;
  std::unique_ptr<FlashinferAllreduce> flashinfer_allreduce_;
  std::unique_ptr<CustomAllReduceV2> custom_all_reduce_;
  std::shared_ptr<SymmetricMemoryGroup> symmetric_memory_;
  std::shared_ptr<SymmetricWorkspaceRegistry> symmetric_workspaces_;
  std::unique_ptr<TorchSymmMemCommunicator> torch_symm_mem_;
  std::shared_ptr<NcclGroup> bytes_parent_;
  std::vector<std::int64_t> bytes_parent_ranks_;
  std::int64_t rank_ = 0;
  std::int64_t world_size_ = 0;
  // Empty unless set_custom_all_reduce_first_bytes.
  std::int64_t custom_first_min_bytes_ = 1;
  std::int64_t custom_first_max_bytes_ = 0;
  bool single_rank_mode_ = false;
  bool nccl_warmed_up_ = false;
  bool shutdown_complete_ = false;
};

// parallel_state.graph_capture: the capture context of TP and of every
// distinct model-parallel subgroup (attention TP under attention DP), held
// across one CUDA-graph capture and finished together. Null and repeated
// groups are skipped.
class ParallelGraphCapture final {
 public:
  explicit ParallelGraphCapture(std::initializer_list<NcclGroup*> groups);
  void finish();

 private:
  std::vector<CustomAllReduceV2::Capture> captures_;
};

}  // namespace qvac_grid
