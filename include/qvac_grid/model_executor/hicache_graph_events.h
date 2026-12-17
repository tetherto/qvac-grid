#pragma once

#include "qvac_grid/managers/cache_controller.h"
#include <cuda_runtime_api.h>

namespace qvac_grid {
class MultiDeviceCudaGraph;

// The breakable runner owns this object; the pool binding must outlive the
// runner. The counter may be attached after startup capture. Bindings keep
// selected events alive until their executable has been destroyed.
class HiCacheGraphEvents {
 public:
  struct LayerEventWait {
    cudaGraphNode_t node;
    int layer;
    std::shared_ptr<CacheEvent> event;
  };
  HiCacheGraphEvents(const LayerTransferBinding& pool, int device, std::vector<int> layers);
  class CaptureScope {
   public:
    explicit CaptureScope(HiCacheGraphEvents* owner);
    ~CaptureScope();
    CaptureScope(const CaptureScope&) = delete;
    CaptureScope& operator=(const CaptureScope&) = delete;
   private:
    HiCacheGraphEvents* previous_;
  };
  static void capture_layer_wait(const LayerTransferBinding& pool, std::size_t local_layer);
  std::vector<LayerEventWait> find_wait_nodes(const MultiDeviceCudaGraph& graph) const;
  void bind(const std::vector<std::unique_ptr<MultiDeviceCudaGraph>>& segments,
            std::vector<std::vector<LayerEventWait>>& bindings) const;

 private:
  const LayerTransferBinding& pool_;
  std::vector<int> layers_;
  int device_;
  std::map<int, std::shared_ptr<CacheEvent>> ready_events_;
  inline static thread_local HiCacheGraphEvents* capture_ = nullptr;
};
}  // namespace qvac_grid
