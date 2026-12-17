#include "qvac_grid/model_executor/multi_device_cuda_graph.h"

#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAFunctions.h>
#include <c10/cuda/CUDAGuard.h>

#include <stdexcept>
#include <string>
#include <utility>
#include <cstdlib>
#include <iostream>
#include <mutex>
#include <unordered_map>

namespace qvac_grid {
namespace {

thread_local int capture_mode_depth = 0;

void check_cuda(cudaError_t status, const char* operation) {
  if (status != cudaSuccess) {
    throw std::runtime_error(
        std::string(operation) + ": " + cudaGetErrorString(status));
  }
}

c10::cuda::CUDAStream shared_graph_stream(int device) {
  // Target verify, draft decode, and draft extend replay on the worker's
  // stable forward stream.  Reusing one pooled stream per device preserves
  // phase ordering without a host-visible synchronization or an event edge
  // between every speculative phase.
  static std::mutex mutex;
  static std::unordered_map<int, c10::cuda::CUDAStream> streams;
  const std::lock_guard<std::mutex> lock(mutex);
  const auto found = streams.find(device);
  if (found != streams.end()) return found->second;
  return streams
      .emplace(device, c10::cuda::getStreamFromPool(false, device))
      .first->second;
}

}  // namespace

c10::cuda::CUDAStream serving_forward_stream(int device) {
  return shared_graph_stream(device);
}

void activate_serving_forward_stream(int device) {
  const c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
  // Work already queued on the default stream finishes before the forward
  // stream, which does not synchronize with it, runs anything.
  check_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize(serving forward stream)");
  c10::cuda::setCurrentCUDAStream(shared_graph_stream(device));
}

bool get_is_capture_mode() noexcept { return capture_mode_depth > 0; }

ModelCaptureMode::ModelCaptureMode() noexcept { ++capture_mode_depth; }

ModelCaptureMode::~ModelCaptureMode() { --capture_mode_depth; }

MultiDeviceCudaGraph::MultiDeviceCudaGraph(std::vector<int> devices,
                                           c10::MempoolId_t shared_pool)
    : devices_(std::move(devices)), pool_(shared_pool) {
  if (devices_.empty()) {
    throw std::invalid_argument("CUDA graph requires at least one GPU");
  }
  streams_.reserve(devices_.size());
  previous_streams_.reserve(devices_.size());
  for (int device : devices_) {
    streams_.push_back(shared_graph_stream(device));
    previous_streams_.push_back(c10::cuda::getCurrentCUDAStream(device));
  }

  // Graph capture switches every rank from the eager/prefill stream to a
  // pooled stream. Device 0 is already synchronized by greedy sampling, but
  // the peer rank may still be completing the final collective and cache
  // writes. Establish a capture boundary before changing streams; otherwise
  // those writes can race graph capture and its first replay.
  for (std::size_t rank = 0; rank < devices_.size(); ++rank) {
    check_cuda(cudaSetDevice(devices_[rank]), "cudaSetDevice(graph boundary)");
    check_cuda(
        cudaStreamSynchronize(previous_streams_[rank].stream()),
        "cudaStreamSynchronize(graph boundary)");
  }

  check_cuda(cudaSetDevice(devices_.front()), "cudaSetDevice(graph root)");
  handoff_events_.resize(devices_.size(), nullptr);
  for (std::size_t rank = 0; rank < devices_.size(); ++rank) {
    check_cuda(cudaSetDevice(devices_[rank]),
               "cudaSetDevice(graph handoff event)");
    check_cuda(cudaEventCreateWithFlags(&handoff_events_[rank],
                                        cudaEventDisableTiming),
               "cudaEventCreate(graph handoff)");
  }
  check_cuda(cudaSetDevice(devices_.front()), "cudaSetDevice(graph root)");
  check_cuda(
      cudaEventCreateWithFlags(&fork_event_, cudaEventDisableTiming),
      "cudaEventCreate(graph fork)");
  join_events_.resize(devices_.size() - 1, nullptr);
  for (std::size_t rank = 1; rank < devices_.size(); ++rank) {
    check_cuda(cudaSetDevice(devices_[rank]), "cudaSetDevice(graph join event)");
    check_cuda(
        cudaEventCreateWithFlags(
            &join_events_[rank - 1], cudaEventDisableTiming),
        "cudaEventCreate(graph join)");
  }
  check_cuda(cudaSetDevice(devices_.front()), "cudaSetDevice(graph root restore)");
}

MultiDeviceCudaGraph::~MultiDeviceCudaGraph() {
  try {
    synchronize();
  } catch (...) {
  }
  graph_.reset();
  if (secondary_pools_live_) {
    for (std::size_t rank = 1; rank < devices_.size(); ++rank) {
      c10::cuda::CUDACachingAllocator::releasePool(devices_[rank], pool_);
    }
  }
  for (std::size_t rank = 1; rank < devices_.size(); ++rank) {
    cudaSetDevice(devices_[rank]);
    if (join_events_[rank - 1] != nullptr)
      cudaEventDestroy(join_events_[rank - 1]);
  }
  for (std::size_t rank = 0; rank < devices_.size(); ++rank) {
    cudaSetDevice(devices_[rank]);
    if (handoff_events_[rank] != nullptr)
      cudaEventDestroy(handoff_events_[rank]);
  }
  cudaSetDevice(devices_.front());
  if (fork_event_ != nullptr) cudaEventDestroy(fork_event_);
  restore_streams();
}

void MultiDeviceCudaGraph::activate_streams() const {
  // Every graph bucket owns a different replay stream.  Record the producer
  // stream and make this bucket wait before switching the LibTorch current
  // stream.  This is the scheduler/forward stream WAR handoff: pool metadata,
  // prefill writes, target verification, and draft commit may share
  // pointer-stable buffers, but never race them.
  for (std::size_t rank = 0; rank < streams_.size(); ++rank) {
    check_cuda(cudaSetDevice(devices_[rank]),
               "cudaSetDevice(graph stream handoff)");
    const auto producer = c10::cuda::getCurrentCUDAStream(devices_[rank]);
    if (producer.stream() != streams_[rank].stream()) {
      check_cuda(cudaEventRecord(handoff_events_[rank], producer.stream()),
                 "cudaEventRecord(graph stream handoff)");
      check_cuda(cudaStreamWaitEvent(streams_[rank].stream(),
                                    handoff_events_[rank], 0),
                 "cudaStreamWaitEvent(graph stream handoff)");
    }
    c10::cuda::setCurrentCUDAStream(streams_[rank]);
  }
  check_cuda(cudaSetDevice(devices_.front()), "cudaSetDevice(graph activate)");
}

void MultiDeviceCudaGraph::restore_streams() const {
  for (const auto& stream : previous_streams_)
    c10::cuda::setCurrentCUDAStream(stream);
  cudaSetDevice(devices_.front());
}

void MultiDeviceCudaGraph::capture(const std::function<at::Tensor()>& work, bool warm_up) {
  if (captured_) throw std::logic_error("CUDA graph was already captured");
  synchronize();
  activate_streams();
  if (warm_up) {
    (void)work();
    synchronize();
    activate_streams();
  }
  capture_begin();
  try {
    output_ = work();
  } catch (...) {
    // End the stream capture before destroying a failed graph owner.
    abort_capture();
    throw;
  }
  capture_end();
}

void MultiDeviceCudaGraph::abort_capture() noexcept {
  if (!graph_ || captured_) return;
  if (capture_ended_) {
    ordinary_segments_.reset();
    restore_streams();
    return;
  }
  for (std::size_t rank = 0; rank < devices_.size(); ++rank) {
    cudaSetDevice(devices_[rank]);
    c10::cuda::setCurrentCUDAStream(streams_[rank]);
  }
  cudaSetDevice(devices_.front());
  try {
    capture_end();
    return;
  } catch (...) {
  }
  // CUDAGraph::capture_end may have thrown before or after ending capture
  // (an invalidated or unjoined capture still ends). Terminate any capture
  // still open on the graph streams and drop its partial graph.
  for (std::size_t rank = 0; rank < devices_.size(); ++rank) {
    cudaSetDevice(devices_[rank]);
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(streams_[rank].stream(), &status) == cudaSuccess &&
        status != cudaStreamCaptureStatusNone) {
      cudaGraph_t partial = nullptr;
      (void)cudaStreamEndCapture(streams_[rank].stream(), &partial);
      if (partial != nullptr) cudaGraphDestroy(partial);
    }
  }
  (void)cudaGetLastError();
  ordinary_segments_.reset();
  if (secondary_pools_live_) {
    for (std::size_t rank = 1; rank < devices_.size(); ++rank) {
      try {
        c10::cuda::CUDACachingAllocator::markCaptureEnd(devices_[rank]);
        c10::cuda::CUDACachingAllocator::endAllocateToPool(devices_[rank], pool_);
      } catch (...) {
      }
    }
  }
  cudaSetDevice(devices_.front());
  restore_streams();
}

void MultiDeviceCudaGraph::capture_begin() {
  if (captured_ || graph_) throw std::logic_error("CUDA graph capture already started");
  synchronize();
  activate_streams();
  if (pool_ == c10::MempoolId_t{0, 0})
    pool_ = at::cuda::graph_pool_handle();

  // Prepare allocator routing before any stream enters capture mode. The
  // secondary-device filter must follow the capture id, not just the rank's
  // root stream: MoE and QSA fork work onto model-wide alternate
  // streams. CUDA propagates the same capture id through event dependencies,
  // which is also how LibTorch's CUDAGraph routes allocations on child
  // streams for the root device. Restricting this filter to `selected` let
  // alternate-stream intermediates escape the graph pool; later graph
  // captures could then recycle their addresses and corrupt an earlier graph.
  for (std::size_t rank = 1; rank < devices_.size(); ++rank) {
    const cudaStream_t selected = streams_[rank].stream();
    c10::cuda::CUDACachingAllocator::beginAllocateToPool(
        devices_[rank], pool_,
        [selected](cudaStream_t stream) {
          const auto selected_capture =
              c10::cuda::captureIdMayInitCtx(selected);
          const auto stream_capture = c10::cuda::captureIdMayInitCtx(stream);
          return selected_capture.has_value() && stream_capture.has_value() &&
                 selected_capture.value() == stream_capture.value();
        });
  }
  secondary_pools_live_ = true;

  graph_ = std::make_unique<at::cuda::CUDAGraph>(true);
  check_cuda(cudaSetDevice(devices_.front()), "cudaSetDevice(graph capture)");
  ordinary_segments_ = std::make_unique<ScopedOrdinaryCudaSegments>();
  graph_->capture_begin(pool_, cudaStreamCaptureModeGlobal);
  check_cuda(
      cudaEventRecord(fork_event_, streams_.front().stream()),
      "cudaEventRecord(graph fork)");
  for (std::size_t rank = 1; rank < devices_.size(); ++rank) {
    check_cuda(cudaSetDevice(devices_[rank]), "cudaSetDevice(graph join)");
    check_cuda(
        cudaStreamWaitEvent(streams_[rank].stream(), fork_event_, 0),
        "cudaStreamWaitEvent(graph fork)");
    c10::cuda::CUDACachingAllocator::markCaptureBegin(devices_[rank]);
  }
  check_cuda(cudaSetDevice(devices_.front()), "cudaSetDevice(graph work)");

}

void MultiDeviceCudaGraph::capture_end() {
  if (!graph_ || captured_) throw std::logic_error("CUDA graph capture is not active");
  const bool diagnostic =
      std::getenv("QVAC_GRID_TARGET_VERIFY_CAPTURE_DIAGNOSTIC") != nullptr;
  if (diagnostic) std::cerr << "cuda_graph_capture work_complete\n";

  for (std::size_t rank = 1; rank < devices_.size(); ++rank) {
    if (diagnostic) std::cerr << "cuda_graph_capture join_begin rank=" << rank << '\n';
    check_cuda(cudaSetDevice(devices_[rank]), "cudaSetDevice(graph join record)");
    check_cuda(
        cudaEventRecord(join_events_[rank - 1], streams_[rank].stream()),
        "cudaEventRecord(graph join)");
    check_cuda(cudaSetDevice(devices_.front()), "cudaSetDevice(graph root wait)");
    check_cuda(
        cudaStreamWaitEvent(
            streams_.front().stream(), join_events_[rank - 1], 0),
        "cudaStreamWaitEvent(graph join)");
    if (diagnostic) std::cerr << "cuda_graph_capture join_end rank=" << rank << '\n';
  }

  if (diagnostic) std::cerr << "cuda_graph_capture capture_end_begin\n";
  graph_->capture_end();
  capture_ended_ = true;
  ordinary_segments_.reset();
  if (diagnostic) std::cerr << "cuda_graph_capture capture_end_done\n";
  for (std::size_t rank = 1; rank < devices_.size(); ++rank) {
    c10::cuda::CUDACachingAllocator::markCaptureEnd(devices_[rank]);
    c10::cuda::CUDACachingAllocator::endAllocateToPool(devices_[rank], pool_);
  }

  size_t nodes = 0;
  check_cuda(
      cudaGraphGetNodes(graph_->raw_cuda_graph(), nullptr, &nodes),
      "cudaGraphGetNodes");
  node_count_ = nodes;
  // LibTorch 2.14: a keep_graph=true capture is no longer instantiated by
  // capture_end (replay instantiates it on demand).
  if (!graph_->has_graph_exec()) graph_->instantiate();
  captured_ = true;
  restore_streams();
}

void MultiDeviceCudaGraph::replay() {
  if (!captured_) throw std::logic_error("CUDA graph has not been captured");
  activate_streams();
  graph_->replay();
}

void MultiDeviceCudaGraph::synchronize() const {
  for (std::size_t rank = 0; rank < devices_.size(); ++rank) {
    check_cuda(cudaSetDevice(devices_[rank]), "cudaSetDevice(graph sync)");
    check_cuda(
        cudaStreamSynchronize(streams_[rank].stream()),
        "cudaStreamSynchronize(graph)");
  }
  check_cuda(cudaSetDevice(devices_.front()), "cudaSetDevice(graph sync restore)");
}

const at::Tensor& MultiDeviceCudaGraph::output() const {
  if (!captured_ || !output_.defined()) {
    throw std::logic_error("CUDA graph output is unavailable");
  }
  return output_;
}

std::size_t MultiDeviceCudaGraph::node_count() const { return node_count_; }
bool MultiDeviceCudaGraph::captured() const { return captured_; }

}  // namespace qvac_grid
