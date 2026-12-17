#include "qvac_grid/model_executor/graph_memory_pool.h"
#include "qvac_grid/model_executor/cuda_graph_pool_lease.h"

#include <ATen/cuda/CUDAGraph.h>

#include <map>
#include <mutex>

namespace qvac_grid {
namespace {
struct GraphMemoryPool {
  const c10::MempoolId_t id = at::cuda::graph_pool_handle();
  std::map<std::vector<int>, std::shared_ptr<CudaGraphPoolLease>> leases;
};
std::mutex pool_mutex;
std::weak_ptr<GraphMemoryPool> current;
}  // namespace

GraphMemoryPoolHandle global_graph_memory_pool() {
  const std::lock_guard lock(pool_mutex);
  auto pool = current.lock();
  if (!pool) {
    pool = std::make_shared<GraphMemoryPool>();
    current = pool;
  }
  return GraphMemoryPoolHandle(pool, &pool->id);
}

std::shared_ptr<CudaGraphPoolLease> lease_cuda_graph_pool(
    const std::vector<int>& devices, c10::MempoolId_t id) {
  const std::lock_guard lock(pool_mutex);
  auto pool = current.lock();
  if (!pool || pool->id != id) return std::make_shared<CudaGraphPoolLease>(devices, id);
  auto& lease = pool->leases[devices];
  if (!lease) lease = std::make_shared<CudaGraphPoolLease>(devices, id);
  return lease;
}

}  // namespace qvac_grid
