#pragma once

#include "qvac_grid/model_executor/cuda_graph_pool_lease.h"
#include "qvac_grid/model_executor/graph_memory_pool.h"
#include "qvac_grid/model_executor/multi_device_cuda_graph.h"
#include "qvac_grid/model_executor/hicache_graph_events.h"

#include <algorithm>
#include <map>
#include <stdexcept>

namespace qvac_grid {

// A CUDA graph split into captured segments around eager breaks. Dense
// operations share captured storage across layers. Only eager breaks own
// bridge buffers; their fresh results are copied into the addresses consumed
// by the next segment. Attention-style callbacks instead receive
// graph-allocated output buffers as inputs and return no outputs, avoiding
// per-layer owning eager bridges. Work closures retained by eager() must
// reference stable metadata objects, updated by the model before run(), never
// a stack-local forward batch.
class BreakableCudaGraph final {
public:
  using Tensors = std::vector<at::Tensor>;
  using Work = std::function<Tensors(const Tensors &)>;

  // Without an explicit `pool`, captures go to the process-global graph
  // memory pool shared with every other graph runner.
  explicit BreakableCudaGraph(std::vector<int> devices,
                              std::function<void()> capture_barrier = {},
                              c10::MempoolId_t pool = {0, 0})
      : devices_(std::move(devices)),
        global_pool_(pool == c10::MempoolId_t{0, 0} ? global_graph_memory_pool() : nullptr),
        pool_(global_pool_ ? *global_pool_ : pool),
        capture_barrier_(std::move(capture_barrier)) {
    auto sorted = devices_;
    std::sort(sorted.begin(), sorted.end());
    if (sorted.empty() || sorted.front() < 0 ||
        std::adjacent_find(sorted.begin(), sorted.end()) != sorted.end())
      throw std::invalid_argument(
          "breakable graph needs distinct CUDA devices");
  }

  ~BreakableCudaGraph() {
    segment_.reset();
    entries_.clear();
  }

  static bool active() noexcept { return active_ != nullptr; }
  c10::MempoolId_t pool() const noexcept { return pool_; }

  void register_hicache_graph_events(std::shared_ptr<HiCacheGraphEvents> events) {
    if (!entries_.empty() || capturing_)
      throw std::logic_error("register HiCache graph events before capture");
    hicache_graph_events_ = std::move(events);
  }

  // Replay waits on this pool's layer loads when live event capture is
  // unavailable. The pool outlives the runner; its counter may attach after
  // startup capture.
  void register_hicache_pool(const LayerTransferBinding* pool) {
    if (!entries_.empty() || capturing_)
      throw std::logic_error("register HiCache pool before capture");
    hicache_pool_ = pool;
  }

  static Tensors eager(const Tensors &inputs, Work work, bool defer_to_replay = false) {
    if (!active_ || !active_->capturing_)
      return work(inputs);
    auto &self = *active_;
    self.end_segment();
    // During capture, in-place callbacks are recorded without executing
    // them. Warmup/replay still run the body. Legacy returning callbacks keep
    // their capture-time allocation until their separate shared migration.
    auto fresh = defer_to_replay ? Tensors{} : work(inputs);
    const auto index = self.building_->breaks.size();
    if (self.bridges_.size() <= index)
      self.bridges_.resize(index + 1);
    auto &storage = self.bridges_[index];
    if (storage.size() < fresh.size())
      storage.resize(fresh.size());
    Tensors outputs;
    for (std::size_t i = 0; i < fresh.size(); ++i) {
      auto &buffer = storage[i];
      if (!buffer.defined() || buffer.numel() < fresh[i].numel() ||
          buffer.scalar_type() != fresh[i].scalar_type() ||
          buffer.device() != fresh[i].device())
        buffer = at::empty({fresh[i].numel()}, fresh[i].options());
      outputs.push_back(
          buffer.narrow(0, 0, fresh[i].numel()).view(fresh[i].sizes()));
      outputs.back().copy_(fresh[i]);
    }
    Tensors weak_inputs;
    for (const auto &input : inputs)
      weak_inputs.push_back(weak(input));
    self.building_->breaks.push_back(
        [inputs = std::move(weak_inputs), outputs, work = std::move(work)] {
          auto fresh = work(inputs);
          if (fresh.size() != outputs.size())
            throw std::logic_error("breakable eager output count changed");
          for (std::size_t i = 0; i < outputs.size(); ++i) {
            if (fresh[i].sizes() != outputs[i].sizes() ||
                fresh[i].scalar_type() != outputs[i].scalar_type() ||
                fresh[i].device() != outputs[i].device())
              throw std::logic_error(
                  "breakable eager output shape/dtype/device changed");
            outputs[i].copy_(fresh[i]);
          }
        });
    self.begin_segment();
    return outputs;
  }

  Tensors run(const Tensors &inputs, const Work &work,
              const std::function<void(const std::function<void()> &)>
                  &capture_context = {}, bool allow_capture = true,
              std::shared_ptr<const void> capture_inputs = {}) {
    if (active_)
      throw std::logic_error("nested breakable graph execution");
    if (inputs.empty())
      throw std::invalid_argument("breakable graph has no inputs");
    // The first CUDA inputs have initialized the allocator. Pin its pool
    // across failed captures; a released (use_count=0) id cannot be reused.
    if (!pool_lease_)
      pool_lease_ = lease_cuda_graph_pool(devices_, pool_);
    std::vector<std::int64_t> key;
    for (const auto &input : inputs) {
      if (!input.is_cuda())
        throw std::invalid_argument("breakable input must be CUDA");
      key.push_back(input.device().index());
      key.push_back(static_cast<std::int64_t>(input.scalar_type()));
      key.push_back(input.dim());
      for (auto n : input.sizes())
        key.push_back(n);
    }
    auto found = entries_.find(key);
    if (found == entries_.end()) {
      if (!allow_capture)
        throw std::logic_error("breakable graph shape was not captured at startup");
      auto entry = std::make_unique<Entry>();
      // Capture-only metadata (including DP offsets/counts) stays alive at
      // recorded addresses. Live forward metadata may be replaced before the
      // next replay.
      entry->capture_inputs = std::move(capture_inputs);
      // One maximum-capacity input allocation serves all captured token
      // buckets; per-shape clones would retain the sum of all MTP
      // hidden-state buckets. Entries own their views so growing a buffer
      // keeps older graphs valid.
      if (input_buffers_.size() < inputs.size())
        input_buffers_.resize(inputs.size());
      for (std::size_t i = 0; i < inputs.size(); ++i) {
        const auto &input = inputs[i];
        auto &buffer = input_buffers_[i];
        if (!buffer.defined() || buffer.numel() < input.numel() ||
            buffer.scalar_type() != input.scalar_type() ||
            buffer.device() != input.device())
          buffer = at::empty({input.numel()}, input.options());
        entry->inputs.push_back(
            buffer.narrow(0, 0, input.numel()).view(input.sizes()));
        entry->inputs.back().copy_(input);
      }
      const ModelCaptureMode mode;
      active_ = this;
      try {
        const HiCacheGraphEvents::CaptureScope hicache_scope(hicache_graph_events_.get());
        const auto capture = [&] {
          // Lazy persistent workspaces belong outside graph-private storage:
          // warm the full body twice before recording its breaks.
          (void)work(entry->inputs);
          (void)work(entry->inputs);
          // Driver graph instantiation allocates outside LibTorch, so it
          // cannot trigger the caching allocator's OOM reclamation. Return
          // unused eager warmup storage before recording this shape. Live
          // tensors and leased graph pools keep their addresses; replay does
          // not empty the cache.
          c10::cuda::CUDACachingAllocator::emptyCache();
          building_ = entry.get();
          capturing_ = true;
          begin_segment();
          auto outputs = work(entry->inputs);
          end_segment();
          for (const auto &output : outputs)
            entry->outputs.push_back(weak(output));
          capturing_ = false;
          building_ = nullptr;
          active_ = nullptr;
        };
        if (capture_context)
          capture_context(capture);
        else
          capture();
        found = entries_.emplace(std::move(key), std::move(entry)).first;
      } catch (...) {
        if (segment_) {
          segment_->abort_capture();
          segment_.reset();
        }
        capturing_ = false;
        building_ = nullptr;
        active_ = nullptr;
        throw;
      }
    }
    auto &entry = *found->second;
    entry.segments.front()->activate_streams();
    for (std::size_t i = 0; i < inputs.size(); ++i)
      entry.inputs[i].copy_(inputs[i]);
    if (hicache_graph_events_)
      hicache_graph_events_->bind(entry.segments, entry.hicache_wait_nodes);
    else if (hicache_pool_)
      wait_for_layer_loads(*hicache_pool_);
    for (std::size_t i = 0; i < entry.segments.size(); ++i) {
      entry.segments[i]->replay();
      if (i < entry.breaks.size())
        entry.breaks[i]();
    }
    ++replays_;
    // The caller may keep hidden states through a later shape capture or MTP
    // forward. One owning exit bridge replaces per-layer copy-out bridges.
    Tensors result;
    for (const auto &output : entry.outputs)
      result.push_back(output.clone());
    return result;
  }

  std::uint64_t replays() const noexcept { return replays_; }

private:
  static at::Tensor weak(const at::Tensor &tensor) {
    if (tensor.numel() == 0)
      return tensor;
    return at::from_blob(tensor.data_ptr(), tensor.sizes(), tensor.strides(),
                         tensor.options());
  }
  struct Entry {
    std::shared_ptr<const void> capture_inputs;
    Tensors inputs, outputs;
    std::vector<std::function<void()>> breaks;
    std::vector<std::vector<HiCacheGraphEvents::LayerEventWait>> hicache_wait_nodes;
    // Destroy/synchronize graph owners before releasing eager bridge storage.
    std::vector<std::unique_ptr<MultiDeviceCudaGraph>> segments;
  };
  void begin_segment() {
    segment_ = std::make_unique<MultiDeviceCudaGraph>(devices_, pool_);
    segment_->capture_begin();
  }
  void end_segment() {
    segment_->capture_end();
    if (hicache_graph_events_)
      building_->hicache_wait_nodes.push_back(hicache_graph_events_->find_wait_nodes(*segment_));
    segment_->activate_streams();
    building_->segments.push_back(std::move(segment_));
    if (capture_barrier_)
      capture_barrier_();
  }
  inline static thread_local BreakableCudaGraph *active_ = nullptr;
  std::vector<int> devices_;
  // Declared before every graph owner: released after them.
  GraphMemoryPoolHandle global_pool_;
  c10::MempoolId_t pool_;
  std::shared_ptr<CudaGraphPoolLease> pool_lease_;
  // Shape captures share eager bridges by capacity. A larger later shape may
  // allocate a new buffer; existing callbacks keep the old address alive.
  std::vector<Tensors> bridges_;
  Tensors input_buffers_;
  std::shared_ptr<HiCacheGraphEvents> hicache_graph_events_;
  const LayerTransferBinding* hicache_pool_ = nullptr;
  std::map<std::vector<std::int64_t>, std::unique_ptr<Entry>> entries_;
  std::unique_ptr<MultiDeviceCudaGraph> segment_;
  Entry *building_ = nullptr;
  bool capturing_ = false;
  std::uint64_t replays_ = 0;
  std::function<void()> capture_barrier_;
};

} // namespace qvac_grid
