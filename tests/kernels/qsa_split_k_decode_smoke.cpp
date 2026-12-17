// --enable-split-k-qsa-decode: batched QSA decode through the split-K sparse
// kernels (selected K/V read in place, gated merge) against the default
// compacting path on identical pools, prefixes and selections. The split-K
// reduction order differs from FlashAttention's, so outputs agree within a
// tolerance; the split-K path itself must be bitwise reproducible.
#include "qvac_grid/models/qwen4_exp/qwen_qsa_attn_backend.h"
#include "qvac_grid/model_executor/forward_context.h"
#include "qvac_grid/model_executor/runtime_options.h"
#include <ATen/ATen.h>
#include <torch/torch.h>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "qvac_grid/mem_cache/paged_sequence_allocator.h"
#include "qvac_grid/models/qwen4_exp/qwen_qsa_attention_decode.h"
#include "qvac_grid/model_loader/torch_checkpoint.h"
#include "qvac_grid/models/qwen4_exp/qwen_package_kernels.h"

namespace {

struct Layer {
  std::shared_ptr<qvac_grid::PagedAttentionKvPool> pool;
  std::unique_ptr<qvac_grid::PagedSequenceAllocator> allocator;
  std::unique_ptr<qvac_grid::QwenQsaAttentionDecode> attention;
};

}  // namespace

int main(int argc, char** argv) {
  try {
    qvac_grid::QsaAttnBackend backend;
    qvac_grid::ForwardContextScope context(qvac_grid::ForwardContext{backend});
    if (argc != 4 && argc != 5) {
      std::cerr << "usage: " << argv[0] << " MODEL QWEN_PACKAGE_MANIFEST QSA_AOT [FLASH_OPS]\n";
      return 2;
    }
    const std::string flash_ops = argc == 5 ? argv[4] : "";
    if (!torch::cuda::is_available()) throw std::runtime_error("CUDA unavailable");
    constexpr std::int64_t capacity = 10004;
    constexpr std::int64_t state_slots = 17;
    constexpr std::int64_t page_size = 64;
    constexpr std::int64_t page_count = 1024;
    const at::Device device(at::kCUDA, 0);
    (void)qvac_grid::qwen_package_kernels(device.index(), argv[2]);
    const auto bf16 = at::TensorOptions().device(device).dtype(at::kBFloat16);
    const auto i32 = at::TensorOptions().device(device).dtype(at::kInt);
    const auto i64 = at::TensorOptions().device(device).dtype(at::kLong);
    at::manual_seed(20261215);

    qvac_grid::TorchCheckpoint checkpoint(argv[1]);
    const auto config =
        qvac_grid::QwenModelConfig::from_model_directory(checkpoint.model_directory());
    const auto make_layer = [&](bool split_k) {
      qvac_grid::set_split_k_qsa_decode(split_k);
      Layer layer;
      layer.pool = std::make_shared<qvac_grid::PagedAttentionKvPool>(
          state_slots, capacity, page_size, page_count, 256, device);
      layer.allocator = std::make_unique<qvac_grid::PagedSequenceAllocator>(*layer.pool);
      layer.attention = std::make_unique<qvac_grid::QwenQsaAttentionDecode>(
          checkpoint, config, "model.language_model.layers.3.self_attn.", argv[3], device, 0, 2,
          state_slots, capacity, flash_ops, layer.pool);
      return layer;
    };
    Layer compact = make_layer(false);
    Layer split = make_layer(true);
    qvac_grid::set_split_k_qsa_decode(false);

    // Heterogeneous lengths: shorter than one compression group, around the
    // selection budget, and long enough that the selection is full.
    const std::vector<std::int64_t> positions = {2,    3,    4,    1,    5,    2048, 2051,
                                                 9997, 9998, 9999, 10000, 6,   7,    300, 4095};
    const std::vector<std::int64_t> slots = {3, 12, 1, 14, 5, 9, 2, 13, 4, 11, 6, 10, 7, 8, 0};
    std::vector<at::Tensor> tokens;
    for (std::size_t index = 0; index < positions.size(); ++index) {
      const at::Tensor prefix = at::randn({positions[index], 2560}, bf16);
      tokens.push_back(at::randn({1, 2560}, bf16));
      for (Layer* layer : {&compact, &split}) {
        const auto allocation = layer->allocator->allocate_sequence(slots[index]);
        if (!allocation || !layer->allocator->reserve(*allocation, positions[index] + 1))
          throw std::runtime_error("cannot allocate QSA sequence");
        layer->attention->seed_prefix(prefix, at::arange(positions[index], i64).repeat({3, 1}),
                                      slots[index]);
        layer->allocator->commit(*allocation, positions[index]);
      }
    }

    double max_error = 0.0;
    double squared_error = 0.0;
    double squared_norm = 0.0;
    bool reproducible = true;
    const std::vector<std::int64_t> group_sizes = {1, 2, 3, 9};
    std::int64_t begin = 0;
    for (const std::int64_t batch : group_sizes) {
      std::vector<at::Tensor> rows;
      std::vector<std::int32_t> states;
      std::vector<std::int64_t> logical;
      for (std::int64_t row = 0; row < batch; ++row) {
        rows.push_back(tokens[begin + row]);
        states.push_back(static_cast<std::int32_t>(slots[begin + row]));
        logical.push_back(positions[begin + row]);
      }
      const at::Tensor hidden = at::cat(rows, 0);
      const at::Tensor position_tensor = at::tensor(logical, i64).repeat({3, 1});
      const at::Tensor state_tensor = at::tensor(states, i32);
      const at::Tensor expected =
          compact.attention->forward(hidden, position_tensor, state_tensor).to(at::kFloat);
      // The indexer's top-k order is not exact between layer instances (tied
      // scores), so the split-K layer attends over the compacting layer's
      // selection: the comparison covers the attention alone.
      const at::Tensor selected = compact.attention->last_selected_tokens().clone();
      const at::Tensor actual =
          split.attention->forward(hidden, position_tensor, state_tensor, nullptr, selected)
              .clone();
      // The same token, position and selection again: identical stores, so
      // the split-K output must repeat bit for bit.
      const at::Tensor again =
          split.attention->forward(hidden, position_tensor, state_tensor, nullptr, selected);
      reproducible = reproducible && at::equal(actual, again);
      const at::Tensor difference = actual.to(at::kFloat) - expected;
      max_error = std::max(max_error, difference.abs().max().item<double>());
      squared_error += difference.square().sum().item<double>();
      squared_norm += expected.square().sum().item<double>();
      begin += batch;
    }
    const double relative_error = std::sqrt(squared_error / std::max(squared_norm, 1e-30));
    std::cout << "component=qsa_split_k_decode\n"
              << "batch_sizes=1,2,3,9\n"
              << "split_k_reproducible=" << (reproducible ? "true" : "false") << "\n"
              << "output_max_abs_error=" << max_error << "\n"
              << "output_relative_l2_error=" << relative_error << "\n";
    return reproducible && relative_error <= 1e-2 && max_error <= 0.25 ? 0 : 3;
  } catch (const std::exception& error) {
    std::cerr << error.what() << "\n";
    return 4;
  }
}
