#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>

#include <iostream>
#include <stdexcept>

#include "qvac_grid/layers/attention/gated_delta_net.h"
#include "qvac_grid/distributed/nccl_group.h"

int main() {
  try {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count < 2) {
      std::cout << "QVAC_GRID_TEST_SKIPPED: two CUDA devices required\n";
      return 0;
    }
    qvac_grid::NcclGroup group({0, 1});
    for (const auto rows : {1, 3}) {
      std::vector<at::Tensor> matrices;
      for (const auto device : {0, 1}) {
        const c10::cuda::CUDAGuard guard(at::Device(at::kCUDA, device));
        matrices.push_back((at::arange(rows * 4, at::TensorOptions()
                                                     .device(at::kCUDA, device)
                                                     .dtype(at::kFloat)) +
                            device * 100)
                               .view({rows, 4}));
      }
      const auto before = at::arange(rows * 4, at::kFloat).view({rows, 4});
      const auto gathered = group.all_gather(matrices).cpu();
      if (!at::equal(gathered, at::cat({before, before + 100}, 1)))
        throw std::runtime_error("rank vocabulary gather scrambled batch rows");
      group.all_reduce_sum(matrices);
      for (const auto& matrix : matrices)
        if (!at::equal(matrix.cpu(), 2 * before + 100))
          throw std::runtime_error("TP row-projection reduction is incorrect");
    }
    // Prefix-cache slots represent every rank's recurrent state, including
    // rank-local channels that differ between shards.
    std::vector<std::shared_ptr<qvac_grid::MambaStatePool>> owned;
    for (const int device : {0, 1}) {
      auto pool = std::make_shared<qvac_grid::MambaStatePool>(
          3, at::Device(at::kCUDA, device));
      pool->reserve_gdn_layers(2, 6, 3, 2, 4, 4, at::kBFloat16,
                               at::kFloat);
      for (int layer = 0; layer < 2; ++layer)
        (void)pool->register_gdn_layer(6, 3, 2, 4, 4, at::kBFloat16,
                                       at::kFloat);
      owned.push_back(std::move(pool));
    }
    std::vector<qvac_grid::MambaStatePool*> pools{owned[0].get(),
                                                  owned[1].get()};
    for (std::size_t rank = 0; rank < pools.size(); ++rank) {
      pools[rank]->packed_gdn_convolution().select(1, 1).fill_(rank + 1);
      pools[rank]->packed_gdn_temporal().select(1, 1).fill_(rank + 11);
    }
    for (auto* pool : pools) pool->copy_slot(1, 2);
    for (const auto* pool : pools) {
      if (!at::equal(pool->packed_gdn_convolution().select(1, 1),
                     pool->packed_gdn_convolution().select(1, 2)) ||
          !at::equal(pool->packed_gdn_temporal().select(1, 1),
                     pool->packed_gdn_temporal().select(1, 2)))
        throw std::runtime_error(
            "prefix-cache copy missed a recurrent TP rank");
    }
    for (auto* pool : pools) pool->clear_slot(2);
    for (const auto* pool : pools) {
      if (pool->packed_gdn_convolution().select(1, 2).count_nonzero().item<std::int64_t>() ||
          pool->packed_gdn_temporal().select(1, 2).count_nonzero().item<std::int64_t>() ||
          !pool->packed_gdn_temporal().select(1, 1).count_nonzero().item<std::int64_t>())
        throw std::runtime_error(
            "prefix-cache clear missed or corrupted a TP rank");
    }
    std::cout << "status=pass\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
