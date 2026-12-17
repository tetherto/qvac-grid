// A QSA layer whose KV pool is deferred is built before memory profiling
// with the unresolved request limit (256 + 1 slots). Its per-request decode
// workspaces must follow the resolved pool: they are sized after the request
// pool. Otherwise the placeholder rows are charged to the KV budget.
// The layers bound to one pool share one compact-KV scratch pair; a layer
// of another pool has its own.
#include <ATen/ATen.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/torch.h>

#include <cstdint>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>

#include "qvac_grid/models/qwen4_exp/qwen_package_kernels.h"
#include "qvac_grid/models/qwen4_exp/qwen_qsa_attention_decode.h"
#include "qvac_grid/mem_cache/paged_sequence_allocator.h"
#include "qvac_grid/model_loader/torch_checkpoint.h"

int main(int argc, char **argv) {
  try {
    if (argc != 4) {
      std::cerr << "usage: " << argv[0] << " MODEL QWEN_PACKAGE_MANIFEST QSA_AOT\n";
      return 2;
    }
    if (!torch::cuda::is_available()) throw std::runtime_error("CUDA unavailable");
    constexpr std::int64_t capacity = 10004;
    constexpr std::int64_t resolved_slots = 17;
    constexpr std::int64_t placeholder_slots = 257;
    const at::Device device(at::kCUDA, 0);
    (void)qvac_grid::qwen_package_kernels(device.index(), argv[2]);
    qvac_grid::TorchCheckpoint checkpoint(argv[1]);
    const std::string prefix = "model.language_model.layers.3.self_attn.";
    const auto make_pool = [&] {
      return std::make_shared<qvac_grid::PagedAttentionKvPool>(
          resolved_slots, capacity, 64, 1024, 256, device);
    };
    const auto allocated = [&] {
      return c10::cuda::CUDACachingAllocator::getDeviceStats(device.index())
          .allocated_bytes[0]
          .current;
    };

    std::int64_t eager_bytes = 0;
    {
      auto pool = make_pool();
      const auto before = allocated();
      qvac_grid::QwenQsaAttentionDecode eager(checkpoint, qvac_grid::QwenModelConfig::from_model_directory(checkpoint.model_directory()), prefix, argv[3], device,
                                              0, 2, resolved_slots, capacity, {},
                                              pool);
      eager_bytes = allocated() - before;
    }
    std::int64_t deferred_bytes = 0;
    {
      auto pool = make_pool();
      const auto before = allocated();
      qvac_grid::QwenQsaAttentionDecode deferred(
          checkpoint, qvac_grid::QwenModelConfig::from_model_directory(checkpoint.model_directory()), prefix, argv[3], device, 0, 2, placeholder_slots,
          capacity, {}, nullptr, true);
      deferred.register_kv_pool(pool);
      deferred_bytes = allocated() - before;
    }
    // Allocator rounding only: one placeholder workspace set is hundreds of
    // MiB per layer.
    const bool sized_by_pool = deferred_bytes <= eager_bytes + (16LL << 20);

    bool shared = false;
    bool separate = false;
    std::int64_t scratch_bytes = 0;
    std::int64_t second_layer_bytes = 0;
    {
      const auto config =
          qvac_grid::QwenModelConfig::from_model_directory(checkpoint.model_directory());
      const std::string second_prefix = "model.language_model.layers.7.self_attn.";
      auto pool = make_pool();
      qvac_grid::QwenQsaAttentionDecode first(checkpoint, config, prefix, argv[3],
                                              device, 0, 2, resolved_slots, capacity,
                                              {}, pool, false, 3);
      const auto before = allocated();
      qvac_grid::QwenQsaAttentionDecode second(checkpoint, config, second_prefix,
                                               argv[3], device, 0, 2, resolved_slots,
                                               capacity, {}, pool, false, 7);
      second_layer_bytes = allocated() - before;
      qvac_grid::QwenQsaAttentionDecode deferred(
          checkpoint, config, "model.language_model.layers.11.self_attn.", argv[3],
          device, 0, 2, placeholder_slots, capacity, {}, nullptr, true, 11);
      deferred.register_kv_pool(pool);
      auto other_pool = make_pool();
      qvac_grid::QwenQsaAttentionDecode other(checkpoint, config, second_prefix,
                                              argv[3], device, 0, 2, resolved_slots,
                                              capacity, {}, other_pool, false, 7);
      const auto &key = first.batch_packed_key();
      scratch_bytes = 2 * key.numel() * static_cast<std::int64_t>(key.element_size());
      shared = key.defined() && second.batch_packed_key().is_same(key) &&
               deferred.batch_packed_key().is_same(key);
      separate = !other.batch_packed_key().is_same(key) &&
                 other.batch_packed_key().data_ptr() != key.data_ptr();
    }
    // The second layer allocates its weights and small buffers, not the pair.
    const bool shared_bytes = second_layer_bytes + scratch_bytes <= eager_bytes + (16LL << 20);
    const bool ok = sized_by_pool && shared && separate && shared_bytes;
    std::cout << "component=qsa_deferred_workspace\n"
              << "eager_bytes=" << eager_bytes << "\n"
              << "deferred_bytes=" << deferred_bytes << "\n"
              << "sized_by_pool=" << (sized_by_pool ? "true" : "false") << "\n"
              << "scratch_bytes=" << scratch_bytes << "\n"
              << "second_layer_bytes=" << second_layer_bytes << "\n"
              << "shared_by_pool=" << (shared && shared_bytes ? "true" : "false") << "\n"
              << "separate_pools=" << (separate ? "true" : "false") << "\n";
    return ok ? 0 : 3;
  } catch (const std::exception &error) {
    std::cerr << error.what() << "\n";
    return 4;
  }
}
