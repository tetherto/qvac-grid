#pragma once

#include "qvac_grid/utils/confidential_compute.h"

#include <ATen/cuda/CUDAEvent.h>
#include <c10/core/Device.h>
#include <c10/cuda/CUDAStream.h>

#include <condition_variable>
#include <deque>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>

namespace qvac_grid {

// HostCopyDone: the copy_done of a result whose copy runs on the worker;
// carries the copy's exception.
class HostCopyDone final {
 public:
  void set_done(std::exception_ptr error = nullptr);
  // Blocks until the copy completes; rethrows when it failed.
  void synchronize();
  [[nodiscard]] bool query() const;

 private:
  mutable std::mutex mutex_;
  std::condition_variable done_cv_;
  bool done_ = false;
  std::exception_ptr error_;
};

// AsyncD2HCopyWorker: runs blocking device-to-host copies on a dedicated
// thread. Under CC a D2H cudaMemcpyAsync is forced synchronous and blocks at
// issue; this keeps the submitting (scheduler) thread launching the next step.
// The copy stream is private so its blanket synchronize never waits on the
// caller's later work.
class AsyncD2HCopyWorker final {
 public:
  explicit AsyncD2HCopyWorker(const at::Device& device);
  ~AsyncD2HCopyWorker();
  AsyncD2HCopyWorker(const AsyncD2HCopyWorker&) = delete;
  AsyncD2HCopyWorker& operator=(const AsyncD2HCopyWorker&) = delete;

  // Records readiness on the CURRENT stream (the one that produced the copy
  // sources) and enqueues copy_fn; the worker event-syncs, runs it on its
  // stream and synchronizes that stream before signalling, also when the
  // callback throws after submitting a partial copy. Captures stay alive
  // through that fence; shutdown drains all accepted submissions.
  [[nodiscard]] std::shared_ptr<HostCopyDone> submit(std::function<void()> copy_fn);

 private:
  struct Item {
    std::unique_ptr<at::cuda::CUDAEvent> src_ready;
    std::function<void()> copy_fn;
    std::shared_ptr<HostCopyDone> done;
  };
  void loop();

  at::Device device_;
  c10::cuda::CUDAStream d2h_copy_stream_;
  std::mutex mutex_;
  std::condition_variable queue_cv_;
  std::deque<Item> queue_;
  bool stopping_ = false;
  std::thread thread_;
};

}  // namespace qvac_grid
