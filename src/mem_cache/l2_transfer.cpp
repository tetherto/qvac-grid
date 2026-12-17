#include "qvac_grid/mem_cache/l2_transfer.h"
#include <ATen/cuda/CUDAEvent.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>
#include <algorithm>
#include <exception>
#include <stdexcept>

namespace qvac_grid {
namespace {
class CudaCacheEvent final : public CacheEvent {
 public:
  explicit CudaCacheEvent(bool timing)
      : event_(timing ? cudaEventDefault : cudaEventDisableTiming) {}
  void record() override { event_.record(); }
  void wait() override { event_.block(c10::cuda::getCurrentCUDAStream()); }
  bool query() override { return event_.query(); }
  void synchronize() override { event_.synchronize(); }
  void* native_event_handle() const override { return event_.event(); }
 private:
  at::cuda::CUDAEvent event_;
};

void record_indices(const std::vector<L2Transfer>& transfers, c10::cuda::CUDAStream stream) {
  for (const auto& transfer : transfers)
    for (const auto& indices : {transfer.host_indices, transfer.device_indices})
      if (indices.defined() && indices.is_cuda())
        c10::cuda::CUDACachingAllocator::recordStream(indices.storage().data_ptr(), stream);
}
}  // namespace

std::shared_ptr<CacheEvent> make_cuda_cache_event(bool timing) {
  return std::make_shared<CudaCacheEvent>(timing);
}

at::Tensor controller_virtual_ids(const L2Transfer& transfer, const at::Tensor& indices) {
  if (!transfer.pool || transfer.pool->dcp_size < 1)
    throw std::invalid_argument("L2 transfer requires a positive host DCP width");
  return transfer.pool->dcp_size > 1 ? at::floor_divide(indices, transfer.pool->dcp_size) : indices;
}

L2TransferEngine::L2TransferEngine(std::string backend, c10::DeviceIndex device)
    : io_backend_(std::move(backend)),
      device_to_host_stream_(c10::cuda::getStreamFromPool(false, device)),
      host_to_device_stream_(c10::cuda::getStreamFromPool(false, device)),
      index_stream_(c10::cuda::getStreamFromPool(false, device)) {
  if (io_backend_ != "direct" && io_backend_ != "kernel")
    throw std::invalid_argument("Unsupported CUDA HiCache IO backend: " + io_backend_);
}

L2TransferEngine::~L2TransferEngine() {
  // Releasing pool owners while DMA is live is unsafe, including on exceptions.
  // A CUDA synchronization failure makes the rank unusable; do not hide it.
  try { synchronize(); } catch (...) { std::terminate(); }
}

L2TransferEngine::CurrentStreamScope::CurrentStreamScope(L2TransferEngine& engine)
    : engine_(engine), previous_(engine.h2d_on_current_stream_) {
  engine_.h2d_on_current_stream_ = true;
}
L2TransferEngine::CurrentStreamScope::~CurrentStreamScope() {
  engine_.h2d_on_current_stream_ = previous_;
}

std::vector<L2Transfer> L2TransferEngine::prepare_transfers(
    const std::vector<L2Transfer>& transfers) {
  auto prepared = transfers;
  for (auto& transfer : prepared) {
    const auto& pool = transfer.pool;
    if (!pool || !pool->host_pool || pool->layer_num < 1 || pool->dcp_size < 1 ||
        !pool->prepare_transfer_indices || pool->device != index_stream_.device())
      throw std::invalid_argument("Incomplete or wrong-device HiCache L2 pool binding");
    auto indices = transfer.device_indices;
    if (transfer.device_translate) {
      const auto original_device = indices.device();
      indices = indices.to(pool->device).contiguous();
      auto resolved = transfer.device_translate(controller_virtual_ids(transfer, indices));
      if (pool->dcp_size > 1)
        resolved = resolved * pool->dcp_size + indices.remainder(pool->dcp_size);
      indices = resolved.to(original_device);
    }
    auto [host, device] = pool->prepare_transfer_indices(
        transfer.host_indices, indices, io_backend_);
    transfer.host_indices = std::move(host);
    transfer.device_indices = std::move(device);
  }
  return prepared;
}

TransferCompletion L2TransferEngine::submission(std::vector<L2Transfer> transfers,
    c10::cuda::CUDAStream stream, std::shared_ptr<CacheEvent> start_event,
    const std::function<void(const std::vector<L2Transfer>&)>& submit) {
  c10::cuda::CUDAGuard device_guard(stream.device());
  reap_completed();
  // Allocate bookkeeping before enqueueing DMA. Once the copy starts,
  // moving owners into the retention queue must not allocate or throw.
  in_flight_.reserve(in_flight_.size() + 1);
  if (!start_event) {
    start_event = make_cuda_cache_event();
    start_event->record();
  }
  TransferCompletion completion{make_cuda_cache_event(true), make_cuda_cache_event(true), true};
  const bool own = stream == device_to_host_stream_ || stream == host_to_device_stream_;
  auto preparation_stream = own ? index_stream_ : stream;
  auto& key = layout_keys_[stream.id()];
  if (!key) key = std::make_unique<char>();
  const auto layout_key = reinterpret_cast<std::uintptr_t>(key.get());
  std::vector<std::shared_ptr<SharedPageEnvelopeHostBacking>> domains;
  std::set<SharedPageEnvelopeHostBacking*> seen;
  for (const auto& transfer : transfers) {
    if (!transfer.pool || !transfer.pool->host_pool)
      throw std::invalid_argument("L2 transfer requires a host pool");
    auto domain = transfer.pool->host_pool->shared_allocation_domain();
    if (domain && seen.insert(domain.get()).second) domains.push_back(std::move(domain));
  }
  std::size_t acquired = 0;
  bool finish_recorded = false;
  std::vector<L2Transfer> prepared;
  try {
    for (const auto& domain : domains) { domain->acquire_layout(); ++acquired; }
    auto prepared_event = make_cuda_cache_event();
    {
      c10::cuda::CUDAStreamGuard guard(preparation_stream);
      start_event->wait();
      prepared = prepare_transfers(transfers);
      prepared_event->record();
    }
    {
      c10::cuda::CUDAStreamGuard guard(stream);
      prepared_event->wait();
      completion.start_event->record();
      submit(prepared);
      completion.finish_event->record();
      finish_recorded = true;
      record_indices(transfers, stream);
      record_indices(prepared, stream);
    }
    in_flight_.push_back({std::move(transfers), std::move(prepared), completion.finish_event});
  } catch (...) {
    // Drain BOTH streams: preparation can have failed after enqueueing
    // translation, or submission after enqueueing only part of a payload.
    preparation_stream.synchronize();
    stream.synchronize();
    while (acquired) domains[--acquired]->release_layout();
    throw;
  }
  while (acquired)
    domains[--acquired]->release_layout(
        finish_recorded ? completion.finish_event : nullptr, layout_key);
  return completion;
}

TransferCompletion L2TransferEngine::submit_device_to_host(std::vector<L2Transfer> transfers) {
  return submission(std::move(transfers), device_to_host_stream_, {}, [&](const auto& prepared) {
    for (const auto& transfer : prepared) {
      if (!transfer.pool->backup_from_device_all_layer_physical)
        throw std::invalid_argument("HiCache pool has no device-to-host binding");
      transfer.pool->backup_from_device_all_layer_physical(
          transfer.host_indices, transfer.device_indices, io_backend_);
    }
  });
}

TransferCompletion L2TransferEngine::submit_host_to_device(std::vector<L2Transfer> transfers,
    int max_layer, std::shared_ptr<CacheEvent> start_event,
    const std::function<void(int)>& on_layer_done) {
  if (max_layer < 1) throw std::invalid_argument("HiCache requires a positive transfer layer count");
  auto stream = h2d_on_current_stream_
      ? c10::cuda::getCurrentCUDAStream(host_to_device_stream_.device_index()) : host_to_device_stream_;
  return submission(std::move(transfers), stream, std::move(start_event), [&](const auto& prepared) {
    for (int layer = 0; layer < max_layer; ++layer) {
      for (std::size_t i = 0; i < prepared.size(); ++i) {
        const auto& transfer = prepared[i];
        auto local = transfer.layer_mapper ? transfer.layer_mapper(layer) : std::optional<int>(layer);
        if (!local || (i != 0 && !transfer.layer_mapper && layer >= transfer.pool->layer_num)) continue;
        if (!transfer.pool->load_to_device_per_layer_physical)
          throw std::invalid_argument("HiCache pool has no host-to-device binding");
        transfer.pool->load_to_device_per_layer_physical(
            transfer.host_indices, transfer.device_indices, *local, io_backend_, transfer.is_draft);
      }
      if (on_layer_done) on_layer_done(layer);
    }
  });
}

void L2TransferEngine::reap_completed() {
  std::erase_if(in_flight_, [](const InFlight& op) { return op.finish->query(); });
}
void L2TransferEngine::synchronize() {
  index_stream_.synchronize();
  device_to_host_stream_.synchronize();
  host_to_device_stream_.synchronize();
  // Includes submissions on caller-owned streams.
  for (const auto& op : in_flight_) op.finish->synchronize();
  in_flight_.clear();
}

}  // namespace qvac_grid
