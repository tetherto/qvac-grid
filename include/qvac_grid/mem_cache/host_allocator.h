#pragma once

#include "qvac_grid/mem_cache/host_memory_budget.h"
#include "qvac_grid/mem_cache/host_pool_payload.h"

namespace qvac_grid {

// Resolved host allocator settings, internal to pool assembly. They are not
// additional HiCache server arguments.
struct HostAllocationOptions {
  HostPagePolicy pages;
  std::int64_t register_chunk_gib = 256;
  int parallel_alloc_threads = 0;
  bool pin_memory = true;
};

// The default HostTensorAllocator: anonymous mmap -> prefault ->
// register -> mlock. Tensor storage retains ownership, including all aliases
// and transfers. Capacity/budget admission belongs to the host-pool assembler,
// before this.
HostTensorAllocator make_mmap_host_allocator(HostAllocationOptions options = {});

}  // namespace qvac_grid
