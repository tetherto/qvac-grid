#pragma once

// Cache controller state boundary.
// CUDA event bindings, L2 dispatch and serving integration are separate.
#include "qvac_grid/mem_cache/host_pool_group.h"
#include <deque>

namespace qvac_grid {

class CacheControllerStorage;

// record/wait use the calling thread's current device stream. wait enqueues a
// stream dependency; HostTransferEvent::synchronize is the separate CPU wait.
class CacheEvent : public HostTransferEvent {
 public:
  virtual void record() = 0;
  virtual void wait() = 0;
  // Opaque CUDA event for graph EventWait rebinding; CPU events return null.
  virtual void* native_event_handle() const { return nullptr; }
};
using CacheEventFactory = std::function<std::shared_ptr<CacheEvent>()>;

class LayerLoadingEvent {
 public:
  LayerLoadingEvent(int num_layers, const CacheEventFactory& make_event);
  void complete(int layer_index);
  void wait(int layer_index);
  const std::shared_ptr<CacheEvent>& finish_event() const;
  const std::shared_ptr<CacheEvent>& start_event() const { return start_event_; }
  const std::shared_ptr<CacheEvent>& load_event(int layer) const { return load_events_.at(layer); }
  int num_layers() const { return static_cast<int>(load_events_.size()); }

 private:
  std::vector<std::shared_ptr<CacheEvent>> load_events_;
  std::shared_ptr<CacheEvent> start_event_;
};

// Scheduler owns producer/consumer state; event operations supply device
// synchronization. This class is not an inter-thread atomic counter.
class LayerDoneCounter {
 public:
  LayerDoneCounter(int num_layers, const CacheEventFactory& make_event);
  LayerDoneCounter(const LayerDoneCounter&) = delete;
  LayerDoneCounter& operator=(const LayerDoneCounter&) = delete;
  static constexpr int num_counters = 3;
  int update_producer();
  void set_consumer(int index);
  void wait_until(int threshold);
  void reset();
  int producer_index() const { return producer_index_; }
  int consumer_index() const { return consumer_index_; }
  int num_layers() const { return events_.front().num_layers(); }
  LayerLoadingEvent& event(int index);
  const LayerLoadingEvent& event(int index) const;

 private:
  std::vector<LayerLoadingEvent> events_;
  int producer_index_ = -1, consumer_index_ = -1;
};

// Native pools index their local layer storage, but a transfer waits on the
// original model layer before routing to that storage. Assembly supplies the
// inverse route, relative to the controller's start layer.
class LayerTransferBinding {
 public:
  void bind(LayerDoneCounter* counter, std::vector<int> layers, std::size_t count);
  void wait(std::size_t local_layer) const {
    if (counter_) counter_->wait_until(layers_.at(local_layer));
  }
  // Transfers land in layer order, so the last routed layer fences every
  // source layer of this pool part.
  void wait_for_part() const {
    if (counter_ && last_layer_ >= 0) counter_->wait_until(last_layer_);
  }
  LayerDoneCounter* counter() const { return counter_; }
  int transfer_layer(std::size_t local_layer) const { return layers_.at(local_layer); }
 private:
  LayerDoneCounter* counter_ = nullptr;
  std::vector<int> layers_;
  int last_layer_ = -1;
};

// CPU futures may have one callback per layer, so waiting only for the final
// layer is insufficient.
void wait_for_layer_loads(const LayerTransferBinding& pool);

class CacheOperation {
 public:
  using Ptr = std::shared_ptr<CacheOperation>;
  CacheOperation(HostIndices host_indices, HostIndices device_indices,
                 std::int64_t node_id, std::optional<std::int64_t> priority = {},
                 std::optional<std::vector<PoolTransfer>> pool_transfers = {});
  CacheOperation(const CacheOperation&) = delete;
  CacheOperation& operator=(const CacheOperation&) = delete;
  // A single operation keeps object identity; multiple operations retain
  // submission order and create one new operation id.
  static Ptr merge_ops(std::span<const Ptr> ops);
  bool operator<(const CacheOperation& other) const { return priority < other.priority; }

  HostIndices host_indices, device_indices;
  std::vector<std::int64_t> node_ids;
  std::optional<std::vector<PoolTransfer>> pool_transfers;
  const std::int64_t id;
  std::int64_t priority;
};

struct HiCacheAck {
  std::shared_ptr<CacheEvent> start_event, finish_event;
  std::vector<std::int64_t> node_ids;
  std::int64_t num_tokens = 0;
  bool timing_enabled = false;
  std::optional<std::map<std::string, std::int64_t>> num_tokens_by_pool = {};
  std::int64_t num_bytes = 0;
};

// Typed C++ boundary to the cache controller object. The production
// implementation is HiCacheController; tree policy remains independent of
// CUDA/ATen headers.
class HiCacheControllerInterface {
 public:
  virtual ~HiCacheControllerInterface() = default;
  virtual HostIndices write(HostIndices device_indices,
      std::optional<std::int64_t> priority = {}, std::int64_t node_id = -1,
      std::span<PoolTransfer> extra_pools = {}, bool flush = true) = 0;
  virtual HostIndices load(HostIndices host_indices,
      std::optional<std::int64_t> priority = {}, std::int64_t node_id = -1,
      std::span<PoolTransfer> extra_pools = {}, HostIndices device_indices = {},
      HostIndices anchor_indices = {}) = 0;
  virtual void start_writing() = 0;
  virtual int start_loading() = 0;
  virtual void reset() = 0;
  virtual void synchronize() = 0;
  virtual std::shared_ptr<HostPoolGroup> host_pool_group() const = 0;
  virtual LayerDoneCounter& layer_done_counter() = 0;
  virtual std::deque<HiCacheAck>& ack_write_queue() = 0;
  virtual std::deque<HiCacheAck>& ack_load_queue() = 0;
  // Storage attributes and methods (L3); null without a storage half.
  virtual CacheControllerStorage* storage() { return nullptr; }
};

}  // namespace qvac_grid
