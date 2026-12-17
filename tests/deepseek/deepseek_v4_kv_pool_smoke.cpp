#include "qvac_grid/model_loader/kernel_manifest.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_kv_pool.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_model_config.h"

#include <iostream>
#include <set>
#include <stdexcept>
#include <string>

namespace {
// HiCache page-first kernel transfers stage every compressed row through one
// module per row size, which the package ships. Speculative rings change the
// checkpoint rows, so both ring sizes the pool can take must be packaged.
void require_staged_rows(const qvac_grid::DeepseekV4ModelConfig& config,
                         const qvac_grid::DeepseekV4PoolSizes& sizes,
                         const qvac_grid::KernelManifest& manifest,
                         std::int64_t draft_tokens) {
  const qvac_grid::DeepseekV4KvPool pool(config, sizes, draft_tokens,
                                         at::Device(at::kCPU));
  std::set<std::int64_t> rows;
  for (const auto& info : pool.get_device_pool_infos()) {
    if (const auto* paged = std::get_if<qvac_grid::PagedBufferInfo>(&info.buffer_info))
      rows.insert(paged->page_bytes);
    else
      for (const auto& state :
           std::get<qvac_grid::CheckpointBufferInfo>(info.buffer_info).states)
        rows.insert(state.pages.size(1));
  }
  for (const auto bytes : rows) {
    if (bytes % 16) continue;  // no staged copy for unaligned rows
    bool found = false;
    for (const auto& record : manifest.artifacts()) {
      const auto family = record.selectors.find("hicache_transfer");
      const auto size = record.selectors.find("element_bytes");
      found |= family != record.selectors.end() && family->second == "staged" &&
               size != record.selectors.end() && size->second == std::to_string(bytes);
    }
    if (!found)
      throw std::runtime_error("package lacks HiCache staged rows of " +
                               std::to_string(bytes) + " bytes (draft tokens " +
                               std::to_string(draft_tokens) + ")");
  }
}
}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc != 2 && argc != 3) {
      std::cerr << "usage: " << argv[0] << " MODEL_DIRECTORY [PACKAGE_MANIFEST]\n";
      return 2;
    }
    const auto config =
        qvac_grid::DeepseekV4ModelConfig::from_model_directory(argv[1]);
    // Tiny capacities validate the exact physical ABI without consuming the
    // production pool's multi-GiB allocation in a component test.
    const qvac_grid::DeepseekV4PoolSizes sizes{
        .full_tokens = 256,
        .swa_tokens = 256,
        .c4_tokens = 256,
        .c128_tokens = 128,
        .c4_state_rows = 16,
        .c128_state_rows = 256,
    };
    const qvac_grid::DeepseekV4KvPool pool(config, sizes, 6, at::Device(at::kCPU));
    if (pool.swa_buffers().size() != 43 || pool.c4_buffers().size() != 21 ||
        pool.c128_buffers().size() != 20 ||
        pool.indexer_buffers().size() != 21 ||
        pool.swa_buffers().front().size(1) != 149760 ||
        pool.c4_buffers().front().size(1) != 37440 ||
        pool.c128_buffers().front().size(1) != 1728 ||
        pool.indexer_buffers().front().size(1) != 8448) {
      throw std::runtime_error("DeepSeek V4 physical cache layout mismatch");
    }
    // Physical KV pages: ceil((size + 256) / page), the logical page being the
    // SWA page for SWA and 256 for the compressed KV and C4 indexer pools.
    if (pool.swa_buffers().front().size(0) != 2 ||
        (config.compress_ratios.size() >
             static_cast<std::size_t>(config.num_hidden_layers) &&
         pool.dspark_swa_buffer(0).size(0) != 2) ||
        pool.c4_buffers().front().size(0) != 8 ||
        pool.c128_buffers().front().size(0) != 192 ||
        pool.indexer_buffers().front().size(0) != 8) {
      throw std::runtime_error("DeepSeek V4 physical page count mismatch");
    }
    if (argc == 3) {
      const auto manifest = qvac_grid::KernelManifest::from_file(argv[2]);
      // Non-speculative and the DSpark draft window (default 6 tokens).
      for (const std::int64_t draft_tokens : {0, 6})
        require_staged_rows(config, sizes, manifest, draft_tokens);
      std::cout << "hicache_staged_rows=covered\n";
    }
    std::cout << "component=deepseek_v4_kv_pool\n"
              << "swa_layers=" << pool.swa_buffers().size() << "\n"
              << "c4_layers=" << pool.c4_buffers().size() << "\n"
              << "c128_layers=" << pool.c128_buffers().size() << "\n"
              << "indexer_layers=" << pool.indexer_buffers().size() << "\n"
              << "allocated_bytes=" << pool.allocated_bytes() << "\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "deepseek_v4_kv_pool_smoke: FAIL: " << error.what() << '\n';
    return 1;
  }
}
