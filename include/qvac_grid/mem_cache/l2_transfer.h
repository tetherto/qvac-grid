#pragma once

// L2 (host) transfers. This layer moves resolved rows; the cache/controller own
// allocations, locks, cancellation and eviction.
#include "qvac_grid/managers/cache_controller.h"
#include <ATen/ATen.h>
#include <c10/cuda/CUDAStream.h>

namespace qvac_grid {

std::shared_ptr<CacheEvent> make_cuda_cache_event(bool timing = false);

// Binding of the host_pool/device_pool transfer interface. Captured
// typed pool descriptors must own every tensor read by these methods. No
// callbacks may borrow scheduler temporaries or implement an alternate transfer
// kernel.
struct L2PoolBinding {
  // Retains package-loaded C10 code until all submissions release this binding.
  std::shared_ptr<const void> code_owner;
  std::shared_ptr<HostKVCache> host_pool;
  at::Device device = at::Device(at::kCPU);  // assembler supplies the CUDA device
  int layer_num = 0;
  std::int64_t dcp_size = 1;
  std::string layout;
  bool can_use_write_back_jit = false;
  std::function<std::pair<at::Tensor, at::Tensor>(
      const at::Tensor&, const at::Tensor&, const std::string&)> prepare_transfer_indices;
  std::function<void(const at::Tensor&, const at::Tensor&, const std::string&)>
      backup_from_device_all_layer_physical;
  std::function<void(const at::Tensor&, const at::Tensor&, int,
                     const std::string&, bool)> load_to_device_per_layer_physical;
};

struct L2Transfer {
  std::shared_ptr<const L2PoolBinding> pool;
  at::Tensor host_indices, device_indices;
  std::function<std::optional<int>(int)> layer_mapper;
  bool is_draft = false;
  std::function<at::Tensor(const at::Tensor&)> device_translate;
};

struct TransferCompletion {
  std::shared_ptr<CacheEvent> start_event, finish_event;
  bool timing_enabled = false;
};

at::Tensor controller_virtual_ids(const L2Transfer& transfer,
                                  const at::Tensor& indices);

// Scheduler-thread owned. Destruction drains outstanding work before releasing
// callbacks/pools; the cache must still retain allocated slots until its ack.
class L2TransferEngine {
 public:
  L2TransferEngine(std::string io_backend, c10::DeviceIndex device);
  ~L2TransferEngine();
  L2TransferEngine(const L2TransferEngine&) = delete;
  L2TransferEngine& operator=(const L2TransferEngine&) = delete;

  class CurrentStreamScope {
   public:
    explicit CurrentStreamScope(L2TransferEngine& engine);
    ~CurrentStreamScope();
    CurrentStreamScope(const CurrentStreamScope&) = delete;
    CurrentStreamScope& operator=(const CurrentStreamScope&) = delete;
   private:
    L2TransferEngine& engine_;
    bool previous_;
  };
  CurrentStreamScope on_current_stream() { return CurrentStreamScope(*this); }
  TransferCompletion submit_device_to_host(std::vector<L2Transfer> transfers);
  TransferCompletion submit_host_to_device(std::vector<L2Transfer> transfers,
      int transfer_layer_id_max, std::shared_ptr<CacheEvent> start_event = {},
      const std::function<void(int)>& on_layer_done = {});
  void synchronize();
  void reap_completed();
  c10::cuda::CUDAStream device_to_host_stream() const { return device_to_host_stream_; }
  c10::cuda::CUDAStream host_to_device_stream() const { return host_to_device_stream_; }
  c10::cuda::CUDAStream index_stream() const { return index_stream_; }

 private:
  TransferCompletion submission(std::vector<L2Transfer> transfers,
      c10::cuda::CUDAStream stream, std::shared_ptr<CacheEvent> start_event,
      const std::function<void(const std::vector<L2Transfer>&)>& submit);
  std::vector<L2Transfer> prepare_transfers(const std::vector<L2Transfer>& transfers);
  struct InFlight {
    std::vector<L2Transfer> original, prepared;
    std::shared_ptr<CacheEvent> finish;
  };
  std::string io_backend_;
  c10::cuda::CUDAStream device_to_host_stream_, host_to_device_stream_, index_stream_;
  bool h2d_on_current_stream_ = false;
  std::vector<InFlight> in_flight_;
  // Stable per-engine, per-stream keys: caller-stream submissions must not
  // replace a completion from an unrelated stream in the host layout ledger.
  std::map<std::int64_t, std::unique_ptr<char>> layout_keys_;
};

}  // namespace qvac_grid
