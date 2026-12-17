#pragma once

#include <c10/core/Allocator.h>

#include <memory>

namespace qvac_grid {

// Every CUDA graph runner of the process (prefill, decode, target verify,
// draft) captures into one pool, so each capture reuses what earlier captures
// released. Replays are serialized on the forward stream. Runners hold the
// handle for as long as their graphs live; once the last holder is gone the
// next call mints a fresh id, because a released id cannot be reused.
using GraphMemoryPoolHandle = std::shared_ptr<const c10::MempoolId_t>;
GraphMemoryPoolHandle global_graph_memory_pool();

}  // namespace qvac_grid
