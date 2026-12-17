#include "qvac_grid/entrypoints/http_event_signal.h"

#include <future>
#include <iostream>
#include <stdexcept>
#include <thread>

int main() {
  using namespace std::chrono_literals;
  try {
    qvac_grid::HttpEventSignal signal;
    auto observed = signal.snapshot();
    if (signal.wait(observed, 0ms))
      throw std::runtime_error("empty queues reported ready");
    signal.notify();  // Arrival between queue draining and wait must survive.
    if (!signal.wait(observed, 0ms))
      throw std::runtime_error("notification before wait was lost");
    observed = signal.snapshot();
    if (signal.wait(observed, 0ms))
      throw std::runtime_error("consumed notification caused busy spinning");
    std::promise<void> started;
    auto waking = std::async(std::launch::async, [&] {
      started.set_value();
      return signal.wait(observed, 5s);
    });
    started.get_future().wait();
    signal.notify();  // Wakes an idle batch without serial per-request waits.
    if (!waking.get()) throw std::runtime_error("batch notification timed out");
    observed = signal.snapshot();
    for (int i = 0; i < 8; ++i) signal.notify();
    if (!signal.wait(observed, 0ms))
      throw std::runtime_error("coalesced batch notifications were lost");
    std::cout << "http_event_signal=pass before_wait_during_wait_coalescing=pass\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
