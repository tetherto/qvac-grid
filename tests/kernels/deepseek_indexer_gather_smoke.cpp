#include "qvac_grid/kernels/aot_kernel_package.h"
#include "qvac_grid/models/deepseek_v4/deepseek_aot_ops.h"
#include "qvac_grid/model_loader/kernel_manifest.h"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace {
void require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}
}

int main(int argc, char** argv) {
  try {
    require(argc == 4, "usage: deepseek_indexer_gather_smoke MANIFEST ARTIFACT_DIR DEVICE");
    const int device = std::stoi(argv[3]);
    c10::cuda::CUDAGuard guard(device);
    qvac_grid::AotKernelPackage package(
        qvac_grid::KernelManifest::from_file(argv[1]), argv[2]);
    package.preflight("DeepseekV4ForCausalLM", "sm90", 4);
    qvac_grid::DeepseekAotOps ops(package, device);
    const at::Device gpu(at::kCUDA, device);
    constexpr std::int64_t page_size = 64;
    constexpr std::int64_t head_dim = 128;
    constexpr std::int64_t page_bytes = page_size * (head_dim + 4);
    const auto cache_cpu = at::arange(128 * page_bytes, at::kLong)
                               .remainder(251).to(at::kByte)
                               .view({128, page_bytes});
    const auto cache = cache_cpu.to(gpu);
    // Partial pages, empty rows, non-power-of-two batches, and token-block
    // boundaries. Revisit the small shape after a full 8K-prompt index extent.
    const std::vector<std::vector<std::int64_t>> cases{
        {1}, {63, 64, 65}, {0, 127, 257, 511}, {2048}, {1}};
    for (const auto dtype : {at::kInt, at::kLong}) {
      for (const auto& lengths : cases) {
        const auto maximum = *std::max_element(lengths.begin(), lengths.end());
        const auto total = std::accumulate(lengths.begin(), lengths.end(), std::int64_t{0});
        const auto columns = (maximum + page_size - 1) / page_size;
        auto pages_cpu = at::empty({static_cast<std::int64_t>(lengths.size()), columns}, at::kLong);
        auto pages = pages_cpu.accessor<std::int64_t, 2>();
        auto expected_keys = at::empty({total, head_dim}, at::kByte);
        auto expected_scales = at::empty({total, 4}, at::kByte);
        std::int64_t offset = 0;
        for (std::size_t row = 0; row < lengths.size(); ++row) {
          for (std::int64_t page = 0; page < columns; ++page)
            pages[row][page] = (127 - page * 3 - static_cast<std::int64_t>(row) * 7 + 256) % 128;
          for (std::int64_t token = 0; token < lengths[row]; ++token) {
            const auto physical_page = pages[row][token / page_size];
            const auto in_page = token % page_size;
            expected_keys.select(0, offset + token).copy_(
                cache_cpu.select(0, physical_page).narrow(0, in_page * head_dim, head_dim));
            expected_scales.select(0, offset + token).copy_(
                cache_cpu.select(0, physical_page).narrow(0, page_size * head_dim + in_page * 4, 4));
          }
          offset += lengths[row];
        }
        const auto [keys, scales] = ops.gather_index_k_scale(
            cache, pages_cpu.to(gpu, dtype), at::tensor(lengths, at::kLong).to(gpu, dtype),
            total, maximum, page_size, head_dim);
        require(at::equal(keys.cpu(), expected_keys), "fused indexer gather changed key bytes or request order");
        require(at::equal(scales.cpu(), expected_scales), "fused indexer gather changed scale bytes or request order");
      }
    }
    const auto pages = at::zeros({1, 1}, cache.options().dtype(at::kInt));
    const auto lengths = at::zeros({1}, cache.options().dtype(at::kInt));
    const auto [empty_keys, empty_scales] = ops.gather_index_k_scale(
        cache, pages, lengths, 0, 0, page_size, head_dim);
    require(empty_keys.numel() == 0 && empty_scales.numel() == 0, "empty gather was not empty");
    bool rejected = false;
    try {
      (void)ops.gather_index_k_scale(cache, pages, lengths, 65, 65, page_size, head_dim);
    } catch (const std::invalid_argument&) { rejected = true; }
    require(rejected, "indexer gather accepted an extent beyond its page table");
    rejected = false;
    try {
      (void)ops.gather_index_k_scale(cache.to(at::kFloat), pages, lengths, 0, 0, page_size, head_dim);
    } catch (const std::invalid_argument&) { rejected = true; }
    require(rejected, "indexer gather accepted a non-byte cache");
    std::cout << "indexer_gather_partial_pages_batch_order_bytes=pass\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
