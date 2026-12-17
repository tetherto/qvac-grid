#pragma once

#include "qvac_grid/managers/cache_controller_storage.h"
#include "qvac_grid/mem_cache/l2_transfer.h"
#include <deque>
#include <span>

namespace qvac_grid {

// A host pool entry's device pool and allocator bindings.
// The assembler binds these to existing device pools, never a second ledger.
struct HiCacheDevicePool {
  std::shared_ptr<const L2PoolBinding> transfer;
  std::function<HostIndices(std::int64_t)> alloc;
  std::function<void(HostIndices)> free;
  std::function<void(std::int64_t)> evict;
  std::function<std::optional<int>(int)> layer_mapper;
  std::function<at::Tensor(const at::Tensor&)> device_translate;
  std::vector<std::shared_ptr<const L2PoolBinding>> packed_draft_pools;
  std::int64_t size_per_token = 0;  // host payload bytes, includes packed drafts
};

// CPU-tier dispatch. Scheduler-thread owned. The tree consumes ack queues and
// releases its locks/slots only after finish. A failed submission is fatal to
// the rank; it is never acknowledged or retried.
class HiCacheController : public HiCacheControllerInterface {
 public:
  // make_storage_sync_group creates the storage workers' dedicated groups
  // at attach; empty for a single rank.
  HiCacheController(std::shared_ptr<HostPoolGroup> host_group, int num_layers,
                    std::string io_backend, c10::DeviceIndex device,
                    StorageSyncGroupFactory make_storage_sync_group = {});
  ~HiCacheController() override;
  HiCacheController(const HiCacheController&) = delete;
  HiCacheController& operator=(const HiCacheController&) = delete;

  // Side-pool fields are resolved on the caller's objects in place. The queue
  // retains its own snapshot; returned slots remain tree-owned until ack.
  virtual HostIndices write(HostIndices device_indices,
      std::optional<std::int64_t> priority = {}, std::int64_t node_id = -1,
      std::span<PoolTransfer> extra_pools = {}, bool flush = true) override;
  virtual HostIndices load(HostIndices host_indices,
      std::optional<std::int64_t> priority = {}, std::int64_t node_id = -1,
      std::span<PoolTransfer> extra_pools = {}, HostIndices device_indices = {},
      HostIndices anchor_indices = {}) override;
  void start_writing() override;
  int start_loading() override;
  void synchronize() override { engine_.synchronize(); }
  // Caller has drained requests and released tree allocations. Stops,
  // clears and restarts the storage workers when storage is attached.
  void reset() override;
  CacheControllerStorage* storage() override { return &storage_; }
  std::int64_t evict_host(HostIndices indices, bool backup_only = true);
  std::shared_ptr<HostPoolGroup> host_pool_group() const override { return host_group_; }
  LayerDoneCounter& layer_done_counter() override { return layer_done_counter_; }
  L2TransferEngine& l2_transfer_engine() { return engine_; }
  std::deque<HiCacheAck>& ack_write_queue() override { return ack_write_queue_; }
  std::deque<HiCacheAck>& ack_load_queue() override { return ack_load_queue_; }
  void set_write_fence_stream(std::optional<c10::cuda::CUDAStream> stream) { write_fence_stream_ = stream; }
  void set_load_fence_stream(std::optional<c10::cuda::CUDAStream> stream) { load_fence_stream_ = stream; }
  // KV storage hooks: record a host transfer, end load reservations.
  std::function<void(std::shared_ptr<CacheEvent>, const std::vector<L2Transfer>&, bool)>
      record_host_transfer;
  std::function<void()> end_load_reservations;

 protected:
  struct HostAllocation { HostIndices indices; std::vector<PoolTransfer> transfers; };
  virtual std::optional<HostAllocation> allocate_host_transfers(
      HostIndices device_indices, std::span<PoolTransfer> extra_pools);
  virtual bool resolve_device_transfers(std::span<PoolTransfer> transfers,
                                        HostIndices device, HostIndices host);
  std::shared_ptr<HostPoolGroup> host_group_;

 private:
  std::vector<L2Transfer> l2_transfers(const CacheOperation& op, bool loading);
  HiCacheAck acknowledgement(const CacheOperation& op, const TransferCompletion& completion) const;
  void fence(const std::optional<c10::cuda::CUDAStream>& producer,
             c10::cuda::CUDAStream consumer);
  void check_usable() const;
  std::string io_backend_;
  int transfer_layer_id_max_;
  c10::DeviceIndex device_;
  LayerDoneCounter layer_done_counter_;
  L2TransferEngine engine_;
  std::vector<CacheOperation::Ptr> write_queue_, load_queue_;
  std::deque<HiCacheAck> ack_write_queue_, ack_load_queue_;
  std::optional<c10::cuda::CUDAStream> write_fence_stream_, load_fence_stream_;
  bool failed_ = false;
  // Last member: its workers stop before the rest of the controller goes.
  CacheControllerStorage storage_;
};

// Extra-pool allocation and rollback; dispatch/streams/events remain in the
// base controller.
class HybridCacheController final : public HiCacheController {
 public:
  using HiCacheController::HiCacheController;
 protected:
  std::optional<HostAllocation> allocate_host_transfers(
      HostIndices device, std::span<PoolTransfer> extras) override;
  bool resolve_device_transfers(std::span<PoolTransfer> transfers,
                                HostIndices device, HostIndices host) override;
};

}  // namespace qvac_grid
