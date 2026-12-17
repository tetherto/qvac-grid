#include "qvac_grid/managers/async_d2h_copy_worker.h"

#include <c10/cuda/CUDAGuard.h>
#include <stdexcept>
#include <string>

namespace qvac_grid {

void HostCopyDone::set_done(std::exception_ptr error) {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    error_ = std::move(error);
    done_ = true;
  }
  done_cv_.notify_all();
}

void HostCopyDone::synchronize() {
  std::unique_lock<std::mutex> lock(mutex_);
  done_cv_.wait(lock, [this] { return done_; });
  if (error_) {
    try {
      std::rethrow_exception(error_);
    } catch (const std::exception& error) {
      throw std::runtime_error(
          std::string("Async device->host copy failed; destination tensors are invalid: ") +
          error.what());
    }
  }
}

bool HostCopyDone::query() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return done_;
}

AsyncD2HCopyWorker::AsyncD2HCopyWorker(const at::Device& device)
    : device_(device),
      // Private stream of the caller's device, created on the caller's thread.
      d2h_copy_stream_([&device] {
        if (!device.is_cuda() || !device.has_index())
          throw std::invalid_argument("AsyncD2HCopyWorker needs an indexed CUDA device");
        return c10::cuda::getStreamFromPool(/*isHighPriority=*/false, device.index());
      }()),
      thread_([this] { loop(); }) {}

AsyncD2HCopyWorker::~AsyncD2HCopyWorker() {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    stopping_ = true;
  }
  queue_cv_.notify_all();
  if (thread_.joinable()) thread_.join();
}

std::shared_ptr<HostCopyDone> AsyncD2HCopyWorker::submit(std::function<void()> copy_fn) {
  Item item;
  item.src_ready = std::make_unique<at::cuda::CUDAEvent>();
  item.src_ready->record(c10::cuda::getCurrentCUDAStream(device_.index()));
  item.copy_fn = std::move(copy_fn);
  item.done = std::make_shared<HostCopyDone>();
  auto done = item.done;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (stopping_) throw std::logic_error("AsyncD2HCopyWorker is shut down");
    queue_.push_back(std::move(item));
  }
  queue_cv_.notify_one();
  return done;
}

void AsyncD2HCopyWorker::loop() {
  c10::cuda::CUDAGuard device_guard(device_);
  while (true) {
    Item item;
    {
      std::unique_lock<std::mutex> lock(mutex_);
      queue_cv_.wait(lock, [this] { return stopping_ || !queue_.empty(); });
      // Shutdown drains what was submitted, so no caller waits forever.
      if (queue_.empty()) return;
      item = std::move(queue_.front());
      queue_.pop_front();
    }
    std::exception_ptr error;
    try {
      // Event-sync, not a stream wait: a stream wait would re-expose the
      // caller's thread to the blocking copy.
      item.src_ready->synchronize();
      {
        c10::cuda::CUDAStreamGuard stream_guard(d2h_copy_stream_);
        item.copy_fn();
      }
    } catch (...) {
      error = std::current_exception();
    }
    // A callback can enqueue some copies and then throw. In C++ releasing
    // its captures immediately would release their storage before those
    // transfers finish. Completion (including cancellation/error) fences all
    // submitted copies, not merely successful callbacks.
    try {
      d2h_copy_stream_.synchronize();
    } catch (...) {
      if (!error) error = std::current_exception();
    }
    // Release the copy's tensors before signalling (their uses are done).
    item.copy_fn = nullptr;
    item.src_ready.reset();
    // Signal on failure too, so the caller never hangs.
    item.done->set_done(error);
  }
}

}  // namespace qvac_grid
