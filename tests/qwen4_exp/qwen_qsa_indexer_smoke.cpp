#include <ATen/ATen.h>
#include <torch/torch.h>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <unordered_set>

#include "qvac_grid/models/qwen4_exp/qwen_package_kernels.h"
#include "qvac_grid/models/qwen4_exp/qwen_qsa_indexer.h"
#include "qvac_grid/mem_cache/paged_sequence_allocator.h"
#include "qvac_grid/model_loader/torch_checkpoint.h"

namespace {
bool python_runtime_mapped() {
  std::ifstream maps("/proc/self/maps");
  std::string line;
  while (std::getline(maps, line))
    if (line.find("libpython") != std::string::npos) return true;
  return false;
}
}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc != 3) {
      std::cerr << "usage: " << argv[0] << " MODEL_DIRECTORY QSA_AOT_MODULE\n";
      return 2;
    }
    if (!torch::cuda::is_available()) throw std::runtime_error("CUDA unavailable");
    at::manual_seed(20260912);
    const at::Device device(at::kCUDA, 0);
    // The Qwen4Exp kernel package compiles its Triton kernels at run time; its
    // manifest is QVAC_GRID_KERNEL_MANIFEST or the one beside the QSA module.
    {
      const char* exported = std::getenv("QVAC_GRID_KERNEL_MANIFEST");
      (void)qvac_grid::qwen_package_kernels(
          device.index(),
          exported != nullptr && *exported != '\0'
              ? std::filesystem::path(exported)
              : std::filesystem::path(argv[2]).parent_path() / "manifest.json");
    }
    qvac_grid::TorchCheckpoint checkpoint(argv[1]);
    const std::string prefix =
        "model.language_model.layers.3.self_attn.indexer.";
    qvac_grid::QwenQsaIndexer aot(checkpoint, qvac_grid::QwenModelConfig::from_model_directory(checkpoint.model_directory()), prefix, argv[2], device, 1, 2052);
    qvac_grid::QwenQsaIndexer reference(checkpoint, qvac_grid::QwenModelConfig::from_model_directory(checkpoint.model_directory()), prefix, "", device, 1, 2052);

    const std::int64_t prefix_tokens = 2051;
    const at::Tensor hidden =
        at::randn(
            {prefix_tokens + 1, 2560},
            at::TensorOptions().device(device).dtype(at::kFloat))
            .to(at::kBFloat16);
    const at::Tensor base_positions = at::arange(
        prefix_tokens,
        at::TensorOptions().device(device).dtype(at::kLong));
    const at::Tensor prefix_positions = base_positions.repeat({3, 1});
    aot.seed_prefix(hidden.narrow(0, 0, prefix_tokens), prefix_positions, 0);
    reference.seed_prefix(
        hidden.narrow(0, 0, prefix_tokens), prefix_positions, 0);

    const at::Tensor decode_positions = at::full(
        {3, 1}, prefix_tokens,
        at::TensorOptions().device(device).dtype(at::kLong));
    const at::Tensor states = at::zeros(
        {1}, at::TensorOptions().device(device).dtype(at::kInt));
    const at::Tensor selected = aot.select_decode(
        hidden.narrow(0, prefix_tokens, 1), decode_positions, states);
    const at::Tensor expected = reference.select_decode(
        hidden.narrow(0, prefix_tokens, 1), decode_positions, states);

    const double query_error =
        (aot.last_query().to(at::kFloat) - reference.last_query().to(at::kFloat))
            .abs()
            .max()
            .item<double>();
    const double compressed_error =
        (aot.compressed_key_cache().to(at::kFloat) -
         reference.compressed_key_cache().to(at::kFloat))
            .abs()
            .max()
            .item<double>();
    const at::Tensor selected_valid = selected.masked_select(selected >= 0);
    const at::Tensor expected_valid = expected.masked_select(expected >= 0);
    const at::Tensor selected_sorted = std::get<0>(at::sort(selected_valid));
    const at::Tensor expected_sorted = std::get<0>(at::sort(expected_valid));
    const bool sets_equal = at::equal(selected_sorted, expected_sorted);
    const std::int64_t overlap =
        (selected_valid.unsqueeze(1) == expected_valid.unsqueeze(0))
            .any(1)
            .sum()
            .item<std::int64_t>();
    const std::int64_t valid = (selected >= 0).sum().item<std::int64_t>();
    const at::Tensor selected_cpu =
        selected.masked_select(selected >= 0).to(at::kCPU).to(at::kLong);
    std::unordered_set<std::int64_t> unique_tokens;
    const auto* selected_data = selected_cpu.const_data_ptr<std::int64_t>();
    for (std::int64_t i = 0; i < selected_cpu.numel(); ++i)
      unique_tokens.insert(selected_data[i]);
    const std::int64_t unique = unique_tokens.size();
    const bool sparse_boundary = valid == 2048 && unique == 2048;
    const bool no_python = !python_runtime_mapped();

    // Production packed prefill must release its query at the call boundary,
    // rather than accumulating one activation per layer.
    aot.reset_state();
    aot.seed_prefix(hidden.narrow(0, 0, prefix_tokens), prefix_positions, 0);
    const auto prefill_expected = aot.select_prefill(prefix_positions, 0);
    aot.reset_state();
    const auto prefill_actual = aot.forward_prefill_packed(
        hidden.narrow(0, 0, prefix_tokens), prefix_positions,
        {0}, {static_cast<std::int32_t>(prefix_tokens)}, {0});
    const bool packed_prefill_exact = at::equal(prefill_actual, prefill_expected);
    const bool packed_query_released = !aot.last_query().defined();

    // A speculative boundary row and its successor name the same compressed
    // group. Compare eager writes with the graph write plan:
    // the successor must not restore a stale key over the completed group.
    auto pool = std::make_shared<qvac_grid::PagedAttentionKvPool>(
        3, 2112, 64, 40, 256, device);
    const auto eager_layer = pool->register_layer(qvac_grid::AttentionKvKind::Qsa);
    const auto graph_layer = pool->register_layer(qvac_grid::AttentionKvKind::Qsa);
    qvac_grid::PagedSequenceAllocator allocator(*pool);
    const auto allocation = allocator.allocate_sequence(0);
    if (!allocation || !allocator.reserve(*allocation, 2053))
      throw std::runtime_error("cannot allocate speculative QSA regression");
    qvac_grid::QwenQsaIndexer eager(checkpoint, qvac_grid::QwenModelConfig::from_model_directory(checkpoint.model_directory()), prefix, argv[2], device,
                                     3, 2112, pool, eager_layer);
    qvac_grid::QwenQsaIndexer graph(checkpoint, qvac_grid::QwenModelConfig::from_model_directory(checkpoint.model_directory()), prefix, argv[2], device,
                                     3, 2112, pool, graph_layer);
    qvac_grid::QwenQsaGraphMetadataBuilder builder(pool, device);
    const auto i64 = at::TensorOptions().device(device).dtype(at::kLong);
    const auto i32 = at::TensorOptions().device(device).dtype(at::kInt);
    const auto packed_positions = at::arange(2050, 2053, i64).repeat({3, 1});
    const auto packed_states = at::zeros({3}, i32);
    const auto metadata = builder.target_verify(packed_positions, states);
    const auto packed_hidden = at::randn({3, 2560}, hidden.options());
    bool speculative_cache_exact = true;
    for (int history = 0; history < 8; ++history) {
      eager.reset_state();
      graph.reset_state();
      eager.seed_prefix(hidden.narrow(0, 0, 2050),
                        prefix_positions.narrow(1, 0, 2050), 0);
      graph.seed_prefix(hidden.narrow(0, 0, 2050),
                        prefix_positions.narrow(1, 0, 2050), 0);
      const auto location = at::floor_divide(
          pool->locations_for_positions(0, at::full({1}, 2048, i64)), 4);
      // Different previous traffic must not affect this newly completed key.
      eager.compressed_key_cache().index_fill_(0, location, history);
      graph.compressed_key_cache().index_fill_(0, location, history);
      (void)eager.select_decode(packed_hidden, packed_positions, packed_states);
      (void)graph.select_decode_graph(packed_hidden, packed_positions,
                                      packed_states, metadata);
      speculative_cache_exact &= at::equal(
          eager.compressed_key_cache().index_select(0, location),
          graph.compressed_key_cache().index_select(0, location));
    }

    std::cout << "component=qwen_qsa_indexer_decode\n"
              << "sequence_length=2052\n"
              << "compressed_blocks=513\n"
              << "selected_blocks=512\n"
              << "selected_tokens=" << valid << "\n"
              << "unique_selected_tokens=" << unique << "\n"
              << "query_max_abs_error=" << query_error << "\n"
              << "compressed_key_max_abs_error=" << compressed_error << "\n"
              << "upstream_fast_topk=true\n"
              << "selection_set_matches_reference=" << (sets_equal ? "true" : "false")
              << "\nselection_reference_overlap=" << overlap
              << "\npython_runtime_mapped=" << (no_python ? "false" : "true")
              << "\nspeculative_cache_exact="
              << (speculative_cache_exact ? "true" : "false")
              << "\npacked_prefill_exact=" << (packed_prefill_exact ? "true" : "false")
              << "\npacked_query_released=" << (packed_query_released ? "true" : "false")
              << "\n";
    return query_error <= 0.015625 && compressed_error <= 0.015625 &&
                   overlap >= 2044 && sparse_boundary && no_python &&
                   speculative_cache_exact && packed_prefill_exact && packed_query_released
               ? 0
               : 3;
  } catch (const std::exception& error) {
    std::cerr << error.what() << "\n";
    return 4;
  }
}
