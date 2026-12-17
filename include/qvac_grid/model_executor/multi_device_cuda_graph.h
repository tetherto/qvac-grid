#pragma once

#include "qvac_grid/model_executor/runtime_options.h"

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <functional>
#include <memory>
#include <vector>

namespace qvac_grid {

// Model capture mode: a graph runner holds a ModelCaptureMode for the whole
// warm-up and capture of a CUDA graph, and model code that takes a graph-only
// path (fixed-shape graph metadata, graph-stable buffers, the alternate-stream
// indexer) branches on get_is_capture_mode(), never on whether the current
// stream is capturing. The warm-up therefore runs exactly the code path the
// capture records, so every run-time compiled kernel the graph launches is
// compiled before capture. The flag is per thread because capture and model
// execution run on the same worker thread.
[[nodiscard]] bool get_is_capture_mode() noexcept;

class ModelCaptureMode final {
 public:
  ModelCaptureMode() noexcept;
  ~ModelCaptureMode();

  ModelCaptureMode(const ModelCaptureMode&) = delete;
  ModelCaptureMode& operator=(const ModelCaptureMode&) = delete;
};

// The worker's forward stream on `device`: every CUDA graph captures and
// replays on it, and a replay leaves it current.
[[nodiscard]] c10::cuda::CUDAStream serving_forward_stream(int device);

// Waits for `device`, then makes serving_forward_stream(device) the calling
// thread's current stream. A rank calls it once, before its first step, so
// eager forwards run on the stream later graph replays use, and every batch
// runs on one stream. Otherwise the steps before the first replay run
// on the default stream, and the caching allocator keeps their blocks there,
// where later forwards on the forward stream cannot reuse them.
void activate_serving_forward_stream(int device);

// CUDA graph owner for either one process-rank device or the legacy
// coordinating-process device set. In process-rank mode NCCL capture is
// collective across independently captured single-device graphs.
class MultiDeviceCudaGraph final {
 public:
  explicit MultiDeviceCudaGraph(std::vector<int> devices,
                                c10::MempoolId_t shared_pool = {0, 0});
  ~MultiDeviceCudaGraph();

  MultiDeviceCudaGraph(const MultiDeviceCudaGraph&) = delete;
  MultiDeviceCudaGraph& operator=(const MultiDeviceCudaGraph&) = delete;

  // With warm_up, `work` first runs once eagerly on the graph streams, so
  // kernels that compile or load on first launch (runtime-compiled Triton,
  // TileLang, CuTe DSL) do so outside capture. Its inputs must be the capture
  // inputs (the reserved padding rows), so the warm-up only writes state a
  // padded replay writes too. A caller whose model has graph-only paths holds
  // a ModelCaptureMode across this call, so warm-up and capture take them
  // alike.
  void capture(const std::function<at::Tensor()>& work, bool warm_up = false);
  // Split capture used by the breakable runner. Each eager boundary ends a
  // segment before executing attention, then starts another shared-pool graph.
  void capture_begin();
  void capture_end();
  // Ends a failed capture so no graph stream is left capturing: an exception
  // can leave another stream current, and CUDAGraph::capture_end refuses to
  // end capture from it. Never throws.
  void abort_capture() noexcept;
  void replay();
  void synchronize() const;
  void activate_streams() const;
  void restore_streams() const;

  [[nodiscard]] const at::Tensor& output() const;
  [[nodiscard]] std::size_t node_count() const;
  [[nodiscard]] bool captured() const;

 private:
  friend class HiCacheGraphEvents;
  std::vector<int> devices_;
  std::vector<c10::cuda::CUDAStream> streams_;
  std::vector<c10::cuda::CUDAStream> previous_streams_;
  std::unique_ptr<at::cuda::CUDAGraph> graph_;
  c10::MempoolId_t pool_{0, 0};
  std::vector<cudaEvent_t> handoff_events_;
  cudaEvent_t fork_event_{nullptr};
  std::vector<cudaEvent_t> join_events_;
  at::Tensor output_;
  std::size_t node_count_{0};
  bool captured_{false};
  // Instantiation can fail after stream capture has successfully ended.
  bool capture_ended_{false};
  bool secondary_pools_live_{false};
  // From capture_begin through capture_end: captured inputs stay in
  // IPC-exportable segments after serving enables expandable ones.
  std::unique_ptr<ScopedOrdinaryCudaSegments> ordinary_segments_;
};

}  // namespace qvac_grid
