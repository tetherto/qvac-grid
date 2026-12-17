#include "qvac_grid/model_executor/hicache_graph_events.h"
#include "qvac_grid/model_executor/multi_device_cuda_graph.h"
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <stdexcept>

namespace qvac_grid {
namespace {
class ReadyEvent final : public CacheEvent {
 public:
  ReadyEvent() {
    C10_CUDA_CHECK(cudaEventCreateWithFlags(&event_, cudaEventDisableTiming));
    try { record(); synchronize(); }
    catch (...) { cudaEventDestroy(event_); throw; }
  }
  ~ReadyEvent() override { cudaEventDestroy(event_); }
  void record() override {
    C10_CUDA_CHECK(cudaEventRecord(event_, c10::cuda::getCurrentCUDAStream().stream()));
  }
  void wait() override {
    C10_CUDA_CHECK(cudaStreamWaitEvent(c10::cuda::getCurrentCUDAStream().stream(),
                                      event_, cudaEventWaitExternal));
  }
  void synchronize() override { C10_CUDA_CHECK(cudaEventSynchronize(event_)); }
  bool query() override { return true; }  // completed at construction
  void* native_event_handle() const override { return event_; }
 private:
  cudaEvent_t event_ = nullptr;
};
}

HiCacheGraphEvents::HiCacheGraphEvents(const LayerTransferBinding& pool, int device,
                                     std::vector<int> layers)
    : pool_(pool), layers_(std::move(layers)), device_(device) {
  for (int layer : layers_)
    if (layer < 0)
      throw std::invalid_argument("HiCache graph state layer must be nonnegative");
  const c10::cuda::CUDAGuard guard(device_);
  for (int layer : layers_)
    if (!ready_events_.contains(layer)) ready_events_.emplace(layer, std::make_shared<ReadyEvent>());
}

HiCacheGraphEvents::CaptureScope::CaptureScope(HiCacheGraphEvents* owner)
    : previous_(capture_) { capture_ = owner; }
HiCacheGraphEvents::CaptureScope::~CaptureScope() { capture_ = previous_; }

void HiCacheGraphEvents::capture_layer_wait(const LayerTransferBinding& pool, std::size_t local_layer) {
  if (!capture_ || &capture_->pool_ != &pool) return;
  cudaStreamCaptureStatus status;
  C10_CUDA_CHECK(cudaStreamIsCapturing(c10::cuda::getCurrentCUDAStream().stream(), &status));
  if (status == cudaStreamCaptureStatusNone) return;
  capture_->ready_events_.at(capture_->layers_.at(local_layer))->wait();
}

std::vector<HiCacheGraphEvents::LayerEventWait>
HiCacheGraphEvents::find_wait_nodes(const MultiDeviceCudaGraph& graph) const {
  if (!graph.captured()) throw std::logic_error("HiCache wait discovery requires a captured graph");
  const c10::cuda::CUDAGuard guard(device_);
  std::size_t count = 0;
  C10_CUDA_CHECK(cudaGraphGetNodes(graph.graph_->raw_cuda_graph(), nullptr, &count));
  std::vector<cudaGraphNode_t> nodes(count);
  if (count) C10_CUDA_CHECK(cudaGraphGetNodes(graph.graph_->raw_cuda_graph(), nodes.data(), &count));
  std::vector<LayerEventWait> result;
  for (auto node : nodes) {
    cudaGraphNodeType type;
    C10_CUDA_CHECK(cudaGraphNodeGetType(node, &type));
    if (type != cudaGraphNodeTypeWaitEvent) continue;
    cudaEvent_t event;
    C10_CUDA_CHECK(cudaGraphEventWaitNodeGetEvent(node, &event));
    for (const auto& [layer, ready] : ready_events_)
      if (event == ready->native_event_handle()) result.push_back({node, layer, ready});
  }
  return result;
}

void HiCacheGraphEvents::bind(
    const std::vector<std::unique_ptr<MultiDeviceCudaGraph>>& segments,
    std::vector<std::vector<LayerEventWait>>& bindings) const {
  if (segments.size() != bindings.size())
    throw std::logic_error("HiCache graph segment/binding counts disagree");
  bool any = false;
  for (const auto& waits : bindings) any |= !waits.empty();
  if (!any) return;
  const c10::cuda::CUDAGuard guard(device_);
  auto* counter = pool_.counter();
  if (counter) {
    for (std::size_t i = 0; i < layers_.size(); ++i)
      if (layers_[i] >= counter->num_layers() || pool_.transfer_layer(i) != layers_[i])
        throw std::logic_error("HiCache graph state routes changed after capture");
  }
  const int consumer = counter ? counter->consumer_index() : -1;
  bool native = consumer >= 0;
  if (native) {
    for (const auto& [layer, ready] : ready_events_)
      native &= counter->event(consumer).load_event(layer)->native_event_handle() != nullptr;
    // Without native events, the CPU fallback resolves every layer once before
    // any segment.
    if (!native) wait_for_layer_loads(pool_);
  }
  for (std::size_t i = 0; i < segments.size(); ++i) {
    for (auto& wait : bindings[i]) {
      auto event = native ? counter->event(consumer).load_event(wait.layer) : ready_events_.at(wait.layer);
      if (event->native_event_handle() != wait.event->native_event_handle()) {
        C10_CUDA_CHECK(cudaGraphExecEventWaitNodeSetEvent(segments[i]->graph_->raw_cuda_graph_exec(),
            wait.node, static_cast<cudaEvent_t>(event->native_event_handle())));
        wait.event = std::move(event);
      }
    }
  }
}
}  // namespace qvac_grid
