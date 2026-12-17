#include "qvac_grid/model_executor/graph_replay_preparation.h"
#include "qvac_grid/model_executor/speculative_cuda_graph_runner.h"
#include <c10/cuda/CUDAGuard.h>
#include <stdexcept>
#include "qvac_grid/model_executor/multi_device_cuda_graph.h"
#include "qvac_grid/model_executor/cuda_graph_warmup.h"
#include "qvac_grid/distributed/nccl_group.h"
#include "qvac_grid/model_executor/runtime_options.h"
#include "qvac_grid/model_executor/cuda_graph_pool_lease.h"
#include <c10/cuda/CUDACachingAllocator.h>
#include <cstdio>
#include <cstdlib>
#include <string>

namespace qvac_grid {
namespace {
// Diagnostic only (QVAC_GRID_SPECULATIVE_GRAPH_TRACE): free device memory
// around each bucket capture; never changes what is captured.
double free_gib(int device) {
  const c10::cuda::CUDAGuard guard(device);
  std::size_t free = 0, total = 0;
  if (cudaMemGetInfo(&free, &total) != cudaSuccess) return -1.0;
  return static_cast<double>(free) / (1 << 30);
}
std::string allocator_gib(int device) {
  const auto stats = c10::cuda::CUDACachingAllocator::getDeviceStats(static_cast<c10::DeviceIndex>(device));
  const auto all = static_cast<std::size_t>(c10::CachingAllocator::StatType::AGGREGATE);
  char text[96];
  std::snprintf(text, sizeof text, "allocated %.3f reserved %.3f",
                stats.allocated_bytes[all].current / double(1 << 30),
                stats.reserved_bytes[all].current / double(1 << 30));
  return text;
}
const char* phase_name(SpeculativeCudaGraphRunner::Phase phase) {
  switch (phase) {
    case SpeculativeCudaGraphRunner::Phase::Draft: return "draft";
    case SpeculativeCudaGraphRunner::Phase::Verify: return "verify";
    case SpeculativeCudaGraphRunner::Phase::Extend: return "extend";
  }
  return "?";
}
}
struct SpeculativeCudaGraphRunner::Capture {
  explicit Capture(c10::cuda::CUDAStream stream) : stream(stream) {}
  ~Capture() { stream.synchronize(); }
  std::unique_ptr<SpeculativeGraphInput> input;
  // Retain values owned only by the capture callback until after graph
  // destruction. Reference captures still require an enclosing model owner, as
  // for the typed adapter.
  std::function<void()> capture_work;
  ReplayPreparations prepare_replay;
  std::unique_ptr<MultiDeviceCudaGraph> multi;
  c10::cuda::CUDAStream stream;
  at::cuda::CUDAGraph graph;
};
SpeculativeCudaGraphRunner::SpeculativeCudaGraphRunner(int device, c10::MempoolId_t pool)
    : global_pool_(pool == c10::MempoolId_t{0, 0} ? global_graph_memory_pool() : nullptr),
      pool_(global_pool_ ? *global_pool_ : pool), device_(device) {}
void SpeculativeCudaGraphRunner::lease_pool(const std::vector<int>& devices) {
  if (pool_lease_ && devices != pool_devices_)
    throw std::invalid_argument("speculative graph capture device set changed");
  if (!pool_lease_) {
    pool_lease_ = lease_cuda_graph_pool(devices, pool_);
    pool_devices_ = devices;
  }
}
SpeculativeCudaGraphRunner::~SpeculativeCudaGraphRunner() {
  // Replays run on the caller's stream, which can differ from capture.
  if (!captures_.empty() || !parked_.empty()) {
    c10::cuda::CUDAGuard guard(device_);
    cudaDeviceSynchronize();
  }
}
void SpeculativeCudaGraphRunner::select_variant(std::int64_t variant) {
  if (variant == variant_) return;
  if (!captures_.empty()) parked_[variant_] = std::move(captures_);
  captures_.clear();
  if (const auto found = parked_.find(variant); found != parked_.end()) {
    captures_ = std::move(found->second);
    parked_.erase(found);
  }
  variant_ = variant;
}
DecodeGraphState SpeculativeCudaGraphRunner::state(Phase phase, std::int64_t token_width) const {
  if (token_width <= 0) throw std::invalid_argument("speculative graph token width must be positive");
  DecodeGraphState result;
  for (const auto& [key, capture] : captures_) {
    if (key.first != phase) continue;
    result.batch_sizes.push_back(key.second);
    result.captured_graphs.push_back({phase == Phase::Verify ? ForwardMode::TARGET_VERIFY :
        phase == Phase::Extend ? ForwardMode::DRAFT_EXTEND_V2 : ForwardMode::DECODE,
        token_width, key.second});
    ++result.capture_count;
  }
  return result;
}
void SpeculativeCudaGraphRunner::capture(Phase phase, std::int64_t batch_size,
    c10::cuda::CUDAStream stream, const std::function<void()>& forward) {
  if (batch_size < 1 || stream.device_index() != device_ || !forward)
    throw std::invalid_argument("invalid speculative graph capture");
  const auto key = std::make_pair(phase, batch_size);
  if (captures_.contains(key))
    throw std::logic_error("speculative graph bucket already captured");
  lease_pool({device_});
  auto capture = std::make_unique<Capture>(stream);
  capture->capture_work = forward;
  c10::cuda::CUDAStreamGuard guard(stream);
  // The callback overload has the same model capture contract as the typed
  // adapter overload: warmup and recording both bypass nested prefill graphs.
  const ModelCaptureMode mode;
  for (int warmup = 0; warmup < 2; ++warmup) capture->capture_work();
  stream.synchronize();
  {
    // IPC-exportable segments for captured collective inputs.
    const ScopedOrdinaryCudaSegments ordinary_segments;
    capture->graph.capture_begin(pool_);
    try {
      RecordReplayPreparations record(capture->prepare_replay);
      capture->capture_work();
    } catch (...) {
      // End the failed capture on its original stream before unwinding.
      try { capture->graph.capture_end(); } catch (...) {}
      throw;
    }
    capture->graph.capture_end();
  }
  stream.synchronize();
  captures_.emplace(key, std::move(capture));
}
void SpeculativeCudaGraphRunner::replay(Phase phase, std::int64_t batch_size) {
  const auto found = captures_.find({phase, batch_size});
  if (found == captures_.end())
    throw std::logic_error("speculative graph phase/bucket is not captured");
  if (found->second->multi && !found->second->prepare_replay.empty())
    found->second->multi->activate_streams();
  for (auto& prepare : found->second->prepare_replay) prepare();
  if (found->second->multi) found->second->multi->replay();
  else found->second->graph.replay();
}
void SpeculativeCudaGraphRunner::capture(Phase phase, std::int64_t batch,
    const std::vector<int>& devices, std::shared_ptr<NcclGroup> group,
    std::unique_ptr<SpeculativeGraphInput> input, std::shared_ptr<NcclGroup> attention_tp_group) {
  if (batch<1 || devices.empty() || devices.front()!=device_ || !input)
    throw std::invalid_argument("invalid speculative model graph capture");
  const auto key=std::make_pair(phase,batch);
  if (captures_.contains(key)) throw std::logic_error("speculative graph bucket already captured");
  const bool trace = std::getenv("QVAC_GRID_SPECULATIVE_GRAPH_TRACE") != nullptr;
  const double start = trace ? free_gib(device_) : 0.0;
  lease_pool(devices);
  auto capture=std::make_unique<Capture>(c10::cuda::getCurrentCUDAStream(device_));
  capture->input=std::move(input);
  capture->multi=std::make_unique<MultiDeviceCudaGraph>(devices,pool_);
  auto& graph=*capture->multi;
  graph.activate_streams();
  const ModelCaptureMode mode;
  capture->input->prepare_capture();
  ParallelGraphCapture collectives({group.get(), attention_tp_group.get()});
  auto work=[&] { return capture->input->forward(); };
  run_cuda_graph_warmup([&] { graph.synchronize();graph.activate_streams(); },
      [&] { if(group)group->barrier(); },work,[&] { capture->input->after_warmup(); });
  const double before = trace ? free_gib(device_) : 0.0;
  const std::string warm = trace ? allocator_gib(device_) : std::string();
  graph.capture([&] {
    RecordReplayPreparations record(capture->prepare_replay);
    return work();
  });
  collectives.finish();
  captures_.emplace(key,std::move(capture));
  if (trace)
    std::fprintf(stderr, "speculative graph trace: %s bs=%lld avail %.3f, after warmup %.3f (%s), after capture %.3f (%s) GiB\n",
                 phase_name(phase), static_cast<long long>(batch), start, before, warm.c_str(),
                 free_gib(device_), allocator_gib(device_).c_str());
}
void SpeculativeCudaGraphRunner::activate(Phase phase,std::int64_t batch) {
  auto& c=*captures_.at({phase,batch});
  if (!c.multi) throw std::logic_error("speculative graph has no model input adapter");
  c.multi->activate_streams();
}
std::optional<std::int64_t> SpeculativeCudaGraphRunner::replay_bucket(
    Phase phase, std::int64_t live, bool disable_padding) const {
  const auto key = std::make_pair(phase, live);
  const auto found = disable_padding ? captures_.find(key) : captures_.lower_bound(key);
  if (live < 1 || found == captures_.end() || found->first.first != phase) return std::nullopt;
  return found->first.second;
}
std::int64_t SpeculativeCudaGraphRunner::bucket(Phase phase, std::int64_t live) const {
  if (auto size = replay_bucket(phase, live)) return *size;
  throw std::invalid_argument("no speculative graph bucket covers this batch");
}
bool SpeculativeCudaGraphRunner::empty(Phase phase) const {
  auto found=captures_.lower_bound({phase,0});
  return found==captures_.end() || found->first.first!=phase;
}
std::optional<ModelRunnerOutput> SpeculativeCudaGraphRunner::forward_target(ForwardBatch& batch) {
  if (!is_target_verify(batch.forward_mode)) return std::nullopt;
  auto found = captures_.lower_bound({Phase::Verify, batch.batch_size});
  if (batch.batch_size <= 0 || found == captures_.end() || found->first.first != Phase::Verify ||
      !found->second->input || !found->second->input->can_replay_target(batch))
    return std::nullopt;
  auto& capture = *found->second;
  capture.multi->activate_streams();
  capture.input->prepare_target_replay(batch);
  replay(Phase::Verify, found->first.second);
  auto result = capture.input->target_result(batch.batch_size);
  result.can_run_graph = true;
  return result;
}
SpeculativeGraphInput& SpeculativeCudaGraphRunner::input(Phase phase,std::int64_t batch) {
  auto& c=*captures_.at({phase,batch});
  if (!c.input) throw std::logic_error("speculative graph has no model input adapter");
  return *c.input;
}
const at::Tensor& SpeculativeCudaGraphRunner::output(Phase phase,std::int64_t batch) const {
  return captures_.at({phase,batch})->multi->output();
}
std::size_t SpeculativeCudaGraphRunner::node_count(Phase phase,std::int64_t batch) const {
  auto found=captures_.find({phase,batch});
  return found==captures_.end()?0:found->second->multi->node_count();
}
bool SpeculativeCudaGraphRunner::contains(Phase phase, std::int64_t batch_size) const {
  return captures_.contains({phase, batch_size});
}
} // namespace qvac_grid
