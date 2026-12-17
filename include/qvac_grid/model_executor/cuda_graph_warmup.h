#pragma once

namespace qvac_grid {

// Warmup runs the forward to be captured twice and invokes attention-backend
// cleanup after each iteration. Keep this host lifecycle independently
// testable; the caller supplies CUDA synchronization.
template <class Synchronize, class Barrier, class Forward, class Cleanup>
void run_cuda_graph_warmup(Synchronize&& synchronize, Barrier&& barrier,
                          Forward&& forward, Cleanup&& cleanup) {
  for (int step = 0; step < 2; ++step) {
    synchronize();
    barrier();
    forward();
    // Native backend cleanup can release allocator blocks, so finish its
    // preceding device work before invoking the cleanup hook.
    synchronize();
    cleanup();
  }
}

}  // namespace qvac_grid
