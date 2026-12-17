#include "qvac_grid/managers/async_d2h_copy_worker.h"
#include "qvac_grid/managers/generation_batch_result.h"

#include <torch/torch.h>
#include <c10/cuda/CUDAGuard.h>

#include <chrono>
#include <future>
#include <iostream>
#include <stdexcept>

namespace {
using namespace std::chrono_literals;
void require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

// Hold the copy stream without calling CUDA from its host callback. Always
// unblock on test failure, and bound the wait if the controlling thread dies.
struct Gate {
  std::promise<void> entered, release;
  std::shared_future<void> released = release.get_future().share();
  ~Gate() { open(); }
  void open() {
    try { release.set_value(); } catch (const std::future_error&) {}
  }
  static void CUDART_CB wait(void* opaque) {
    auto& gate = *static_cast<Gate*>(opaque);
    gate.entered.set_value();
    gate.released.wait_for(10s);
  }
};

struct Payload {
  at::Tensor source, destination;
};
}

int main() {
  try {
    if (!torch::cuda::is_available()) {
      std::cout << "QVAC_GRID_TEST_SKIPPED: async copy lifetime needs CUDA\n";
      return 0;
    }
    const at::Device device(at::kCUDA, 0);
    const c10::cuda::CUDAGuard device_guard(device);
    const auto producer = c10::cuda::getStreamFromPool(false, 0);
    Gate gate;
    qvac_grid::AsyncD2HCopyWorker worker(device);
    struct OpenOnExit {
      Gate& gate;
      ~OpenOnExit() { gate.open(); }
    } open_on_exit{gate};
    auto entered = gate.entered.get_future();
    auto submitted = std::make_shared<std::promise<void>>();
    auto submission = submitted->get_future();
    auto payload = std::make_shared<Payload>();
    payload->destination = at::empty({4096}, at::TensorOptions()
        .device(at::kCPU).dtype(at::kFloat).pinned_memory(true));
    const auto result = payload->destination;
    std::weak_ptr<Payload> lifetime = payload;
    std::shared_ptr<qvac_grid::HostCopyDone> done;
    {
      const c10::cuda::CUDAStreamGuard stream_guard(producer);
      payload->source = at::full({4096}, 37, at::TensorOptions().device(device));
      done = worker.submit([payload, &gate, submitted] {
        const auto stream = c10::cuda::getCurrentCUDAStream().stream();
        // CUDA may block even an asynchronous memcpy at issue (including
        // under CC). Hold a tail marker AFTER the copy so this test checks
        // the worker's completion fence without assuming nonblocking issue.
        payload->destination.copy_(payload->source, true);
        require(cudaLaunchHostFunc(stream, Gate::wait, &gate) == cudaSuccess,
                "cannot hold the copy stream");
        submitted->set_value();
        throw std::runtime_error("injected partial submission failure");
      });
    }
    payload.reset();
    require(entered.wait_for(5s) == std::future_status::ready,
            "copy stream did not start");
    require(submission.wait_for(5s) == std::future_status::ready,
            "copy and stream tail marker were not submitted");
    // Give the worker time to process the exception while CUDA is held.
    std::this_thread::sleep_for(100ms);
    const bool signalled_early = done->query();
    const bool released_early = lifetime.expired();
    gate.open();
    bool reported = false;
    try { done->synchronize(); }
    catch (const std::runtime_error& error) {
      reported = std::string(error.what()).find("injected partial submission failure")
                 != std::string::npos;
    }
    require(!signalled_early && !released_early,
            "partial failure released input or signalled before transfer completion");
    require(reported && lifetime.expired(),
            "copy error or completed input release was lost");
    require(at::equal(result, at::full({4096}, 37, at::kFloat)),
            "partial copy did not complete before signalling");

    // A failed submission must not poison the next result; shutdown drains
    // accepted work even when the submitting scope has released its inputs.
    std::shared_ptr<qvac_grid::HostCopyDone> final_done;
    auto destination = at::empty_like(result);
    {
      qvac_grid::AsyncD2HCopyWorker draining(device);
      auto source = at::full({4096}, 19, at::TensorOptions().device(device));
      auto recovery = worker.submit([source, destination] {
        destination.copy_(source, true);
      });
      recovery->synchronize();
      require(at::equal(destination, at::full({4096}, 19, at::kFloat)),
              "copy worker failed to recover");
      final_done = draining.submit([source, destination] {
        destination.copy_(source + 1, true);
      });
    }
    require(final_done->query(), "shutdown left an accepted copy pending");
    final_done->synchronize();
    require(at::equal(destination, at::full({4096}, 20, at::kFloat)),
            "shutdown released transfer storage early");

    // Scheduler submission owns the queued result, even if its caller drops
    // the last reference while an earlier worker item is still running.
    {
      Gate queue_gate;
      struct ReleaseQueue { Gate& gate; ~ReleaseQueue() { gate.open(); } } release_queue{queue_gate};
      auto hold = worker.submit([&] {
        queue_gate.entered.set_value();
        queue_gate.released.wait_for(10s);
      });
      require(queue_gate.entered.get_future().wait_for(5s) == std::future_status::ready,
              "copy worker queue did not start");
      auto result = std::make_shared<qvac_grid::GenerationBatchResult>();
      {
        c10::cuda::CUDAStreamGuard guard(producer);
        result->next_token_ids = at::full({4096}, 23,
            at::TensorOptions().device(device).dtype(at::kLong));
      }
      std::weak_ptr<qvac_grid::GenerationBatchResult> retained = result;
      const auto copy_stream = c10::cuda::getStreamFromPool(false, 0);
      qvac_grid::copy_result_to_cpu(result, producer, copy_stream, &worker, false, false);
      auto receipt = result->host_copy_done;
      result.reset();
      require(!retained.expired() && !receipt->query(),
              "scheduler submission did not retain its queued result");
      queue_gate.open();
      receipt->synchronize();
      hold->synchronize();
      require(retained.expired(), "completed scheduler submission retained its result");
    }

    // A later producer tail must not become part of this result's fence.
    // Exercise immediate and worker dispatch, including graph-alias guards.
    for (bool enabled : {false, true}) for (bool hidden : {false, true})
      for (bool dspark : {false, true}) {
        auto result = std::make_shared<qvac_grid::GenerationBatchResult>();
        {
          c10::cuda::CUDAStreamGuard guard(producer);
          result->next_token_ids = at::full({4096}, 29,
              at::TensorOptions().device(device).dtype(at::kLong));
        }
        Gate tail;
        const auto copy_stream = c10::cuda::getStreamFromPool(false, 0);
        qvac_grid::copy_result_to_cpu(result, producer, copy_stream,
            enabled ? &worker : nullptr, hidden, dspark);
        require(bool(result->host_copy_done) == (enabled && !hidden && !dspark),
                "scheduler selected the wrong result-copy path");
        require(cudaLaunchHostFunc(producer.stream(), Gate::wait, &tail) == cudaSuccess,
                "cannot hold the producer tail");
        const auto deadline = std::chrono::steady_clock::now() + 5s;
        auto done = [&] { return result->host_copy_done ? result->host_copy_done->query()
                                                      : result->copy_done->query(); };
        while (!done() && std::chrono::steady_clock::now() < deadline)
          std::this_thread::sleep_for(1ms);
        const bool independent = done();
        tail.open();
        producer.synchronize();
        result->synchronize_copy();
        require(independent, "result-copy fence waited for later producer work");
        require(at::equal(result->next_token_ids, at::full({4096}, 29, at::kLong)),
                "scheduler copy did not wait for its producer");
      }
    std::cout << "async_copy_failure_fence_recovery_shutdown=pass\n";
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
