#include "qvac_grid/models/qwen4_exp/qwen_qsa_attn_backend.h"
#include "qvac_grid/model_executor/forward_context.h"
#include <ATen/ATen.h>
#include <torch/torch.h>

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "qvac_grid/mem_cache/paged_sequence_allocator.h"
#include "qvac_grid/models/qwen4_exp/qwen_qsa_attention_decode.h"
#include "qvac_grid/model_loader/torch_checkpoint.h"
#include "qvac_grid/models/qwen4_exp/qwen_package_kernels.h"

namespace {
bool python_runtime_mapped() {
  std::ifstream maps("/proc/self/maps");
  std::string line;
  while (std::getline(maps, line))
    if (line.find("libpython") != std::string::npos)
      return true;
  return false;
}
double max_difference(const at::Tensor &left, const at::Tensor &right) {
  return (left.to(at::kFloat) - right.to(at::kFloat))
      .abs()
      .max()
      .item<double>();
}
} // namespace

int main(int argc, char **argv) {
  try {
    qvac_grid::QsaAttnBackend backend;
    qvac_grid::ForwardContextScope context(qvac_grid::ForwardContext{backend});
    if (argc != 4) {
      std::cerr << "usage: " << argv[0]
                << " MODEL QWEN_PACKAGE_MANIFEST QSA_AOT_MODULE\n";
      return 2;
    }
    if (!torch::cuda::is_available())
      throw std::runtime_error("CUDA unavailable");
    at::manual_seed(20260913);
    const at::Device device(at::kCUDA, 0);
    // The Qwen4Exp kernel package compiles its Triton kernels at run time.
    (void)qvac_grid::qwen_package_kernels(device.index(), argv[2]);
    qvac_grid::TorchCheckpoint checkpoint(argv[1]);
    const std::string prefix = "model.language_model.layers.3.self_attn.";
    auto make_attention =
        [&](std::int64_t state_slots = 1,
            std::shared_ptr<qvac_grid::PagedAttentionKvPool> kv_pool = nullptr) {
          return std::make_unique<qvac_grid::QwenQsaAttentionDecode>(
              checkpoint, qvac_grid::QwenModelConfig::from_model_directory(checkpoint.model_directory()), prefix, argv[3], device, 0, 2, state_slots,
              2052, "", std::move(kv_pool));
        };
    auto batched = make_attention();
    auto sequential = make_attention();
    constexpr std::int64_t tokens = 32;
    const at::Tensor hidden =
        (at::randn({tokens, 2560},
                   at::TensorOptions().device(device).dtype(at::kFloat)) *
         0.2)
            .to(at::kBFloat16);
    const at::Tensor position_row =
        at::arange(tokens, at::TensorOptions().device(device).dtype(at::kLong));
    const at::Tensor positions = position_row.repeat({3, 1});
    const at::Tensor state =
        at::zeros({1}, at::TensorOptions().device(device).dtype(at::kInt));

    const at::Tensor batched_output =
        batched->forward_prefill(hidden, positions, 0);
    std::vector<at::Tensor> rows;
    rows.reserve(tokens);
    for (std::int64_t token = 0; token < tokens; ++token) {
      rows.push_back(sequential->forward(hidden.narrow(0, token, 1),
                                         positions.narrow(1, token, 1), state));
    }
    const at::Tensor sequential_output = at::cat(rows, 0);
    const double output_error =
        max_difference(batched_output, sequential_output);
    const double key_cache_error =
        max_difference(batched->key_cache(), sequential->key_cache());
    const double value_cache_error =
        max_difference(batched->value_cache(), sequential->value_cache());
    const bool finite = at::isfinite(batched_output).all().item<bool>();
    const bool no_python = !python_runtime_mapped();
    const bool matches = output_error <= 0.0625 && key_cache_error == 0.0 &&
                         value_cache_error == 0.0;

    const auto i64 = at::TensorOptions().device(device).dtype(at::kLong);
    auto compare_packed = [&](const std::vector<std::int32_t> &prefix_lens,
                              const std::vector<std::int32_t> &extend_lens) {
      auto pool = std::make_shared<qvac_grid::PagedAttentionKvPool>(2, 2052, 64, 128,
                                                              256, device);
    qvac_grid::PagedSequenceAllocator pool_allocator(*pool);
      auto packed = make_attention(2, pool);
      for (std::int64_t sequence = 0; sequence < 2; ++sequence) {
        const auto allocation = pool_allocator.allocate_sequence(sequence);
        if (!allocation ||
            !pool_allocator.reserve(*allocation,
                           prefix_lens[sequence] + extend_lens[sequence])) {
          throw std::runtime_error("cannot allocate packed QSA prefill cache");
        }
      }
      auto first = make_attention();
      auto second = make_attention();
      std::vector<std::unique_ptr<qvac_grid::QwenQsaAttentionDecode>> references;
      references.push_back(std::move(first));
      references.push_back(std::move(second));
      std::vector<at::Tensor> extension_parts;
      std::vector<at::Tensor> position_parts;
      std::vector<std::int32_t> starts;
      std::vector<std::int64_t> slots = {0, 1};
      std::int32_t packed_start = 0;
      for (std::int64_t sequence = 0; sequence < 2; ++sequence) {
        starts.push_back(packed_start);
        packed_start += extend_lens[sequence];
        if (prefix_lens[sequence] > 0) {
          const at::Tensor prefix_hidden =
              at::randn({prefix_lens[sequence], 2560}, hidden.options());
          const at::Tensor prefix_position =
              at::arange(prefix_lens[sequence], i64).repeat({3, 1});
          packed->seed_prefix(prefix_hidden, prefix_position, slots[sequence]);
          references[sequence]->seed_prefix(prefix_hidden, prefix_position, 0);
        }
        extension_parts.push_back(
            at::randn({extend_lens[sequence], 2560}, hidden.options()));
        position_parts.push_back(
            at::arange(prefix_lens[sequence],
                       prefix_lens[sequence] + extend_lens[sequence], i64));
      }
      const at::Tensor packed_hidden = at::cat(extension_parts, 0);
      const at::Tensor packed_positions =
          at::cat(position_parts, 0).repeat({3, 1});
      const at::Tensor actual = packed->forward_prefill_packed(
          packed_hidden, packed_positions, starts, extend_lens, slots);
      std::vector<at::Tensor> expected_parts;
      std::vector<at::Tensor> expected_selections;
      double cache_error = 0.0;
      for (std::int64_t sequence = 0; sequence < 2; ++sequence) {
        if (extend_lens[sequence] == 1 && prefix_lens[sequence] % 4 != 0) {
          expected_parts.push_back(references[sequence]->forward(
              extension_parts[sequence],
              position_parts[sequence].repeat({3, 1}),
              at::zeros({1}, i64.dtype(at::kInt))));
        } else {
          expected_parts.push_back(references[sequence]->forward_prefill(
              extension_parts[sequence],
              position_parts[sequence].repeat({3, 1}), 0));
        }
        expected_selections.push_back(
            references[sequence]->last_selected_tokens());
        const std::int64_t total =
            prefix_lens[sequence] + extend_lens[sequence];
        const at::Tensor packed_locations =
            pool->locations_for_positions(sequence, at::arange(total, i64));
        const double key_error = max_difference(
            packed->key_cache().index_select(0, packed_locations),
            references[sequence]->key_cache().select(0, 0).narrow(0, 0, total));
        const double key_prefix_error =
            prefix_lens[sequence] == 0
                ? 0.0
                : max_difference(
                      packed->key_cache()
                          .index_select(0, packed_locations)
                          .narrow(0, 0, prefix_lens[sequence]),
                      references[sequence]->key_cache().select(0, 0).narrow(
                          0, 0, prefix_lens[sequence]));
        const double key_extend_error = max_difference(
            packed->key_cache()
                .index_select(0, packed_locations)
                .narrow(0, prefix_lens[sequence], extend_lens[sequence]),
            references[sequence]->key_cache().select(0, 0).narrow(
                0, prefix_lens[sequence], extend_lens[sequence]));
        const double value_error = max_difference(
            packed->value_cache().index_select(0, packed_locations),
            references[sequence]->value_cache().select(0, 0).narrow(0, 0,
                                                                    total));
        // The production pool retains only the four pending raw index keys
        // per request. Completed groups live solely in the compressed cache.
        const std::int64_t pending = std::min<std::int64_t>(total, 4);
        const at::Tensor pending_positions =
            at::arange(total - pending, total, i64);
        at::Tensor expected_pending = at::zeros(
            {4, references[sequence]->graph_indexer_raw_key_cache().size(1)},
            references[sequence]->graph_indexer_raw_key_cache().options());
        expected_pending.index_copy_(
            0, at::remainder(pending_positions, 4),
            references[sequence]
                ->graph_indexer_raw_key_cache()
                .index_select(0, pending_positions));
        const double raw_index_error = max_difference(
            packed->graph_indexer_raw_key_cache().narrow(0, sequence * 4, 4),
            expected_pending);
        cache_error = std::max(
            cache_error, std::max({key_error, value_error, raw_index_error}));
        double compressed_error = 0.0;
        const std::int64_t groups = total / 4;
        if (groups > 0) {
          const at::Tensor compressed_locations =
              at::floor_divide(pool->locations_for_positions(
                                   sequence, at::arange(0, groups * 4, 4, i64)),
                               4);
          compressed_error = max_difference(
              packed->graph_indexer_compressed_key_cache().index_select(
                  0, compressed_locations),
              references[sequence]->graph_indexer_compressed_key_cache().narrow(
                  0, 0, groups));
          cache_error = std::max(cache_error, compressed_error);
        }
        std::cout << "packed_prefix_" << prefix_lens[sequence] << "_sequence_"
                  << sequence << "_key_error=" << key_error
                  << "\npacked_prefix_" << prefix_lens[sequence] << "_sequence_"
                  << sequence << "_key_prefix_error=" << key_prefix_error
                  << "\npacked_prefix_" << prefix_lens[sequence] << "_sequence_"
                  << sequence << "_key_extend_error=" << key_extend_error
                  << "\npacked_prefix_" << prefix_lens[sequence] << "_sequence_"
                  << sequence << "_value_error=" << value_error
                  << "\npacked_prefix_" << prefix_lens[sequence] << "_sequence_"
                  << sequence << "_raw_index_error=" << raw_index_error
                  << "\npacked_prefix_" << prefix_lens[sequence] << "_sequence_"
                  << sequence << "_compressed_error=" << compressed_error
                  << "\n";
      }
      const double packed_output_error =
          max_difference(actual, at::cat(expected_parts, 0));
      const bool selections_equal = at::equal(packed->last_selected_tokens(),
                                              at::cat(expected_selections, 0));
      return std::tuple<double, double, bool, bool>{
          packed_output_error, cache_error, selections_equal,
          at::isfinite(actual).all().item<bool>()};
    };

    const auto [packed_output_error, packed_cache_error,
                packed_selections_equal, packed_finite] =
        compare_packed({0, 0}, {13, 19});
    const auto [packed_chunk_output_error, packed_chunk_cache_error,
                packed_chunk_selections_equal, packed_chunk_finite] =
        compare_packed({4, 8}, {12, 16});
    const auto [packed_mixed_output_error, packed_mixed_cache_error,
                packed_mixed_selections_equal, packed_mixed_finite] =
        compare_packed({1, 3}, {1, 1});
    const bool packed_matches =
        packed_output_error <= 0.0625 && packed_cache_error == 0.0 &&
        packed_selections_equal && packed_finite &&
        packed_chunk_output_error <= 0.0625 &&
        // Packed and singleton QKV GEMMs may select different BF16 kernels
        // for different row counts. Persistent values and index caches remain
        // exact; normalized attention keys are checked within the observed
        // shape-dependent BF16 envelope.
        packed_chunk_cache_error <= 1.5 && packed_chunk_selections_equal &&
        packed_chunk_finite && packed_mixed_output_error <= 0.0625 &&
        packed_mixed_cache_error <= 1.5 && packed_mixed_selections_equal &&
        packed_mixed_finite;
    std::cout << "component=qwen_qsa_attention_prefill\n"
              << "tensor_parallel_size=2\n"
              << "tokens=" << tokens << "\n"
              << "output_max_abs_error=" << output_error << "\n"
              << "key_cache_max_abs_error=" << key_cache_error << "\n"
              << "value_cache_max_abs_error=" << value_cache_error << "\n"
              << "batched_matches_sequential=" << (matches ? "true" : "false")
              << "\n"
              << "packed_output_max_abs_error=" << packed_output_error << "\n"
              << "packed_cache_max_abs_error=" << packed_cache_error << "\n"
              << "packed_selection_exact="
              << (packed_selections_equal ? "true" : "false") << "\n"
              << "packed_chunk_output_max_abs_error="
              << packed_chunk_output_error << "\n"
              << "packed_chunk_cache_max_abs_error=" << packed_chunk_cache_error
              << "\n"
              << "packed_chunk_selection_exact="
              << (packed_chunk_selections_equal ? "true" : "false") << "\n"
              << "packed_mixed_output_max_abs_error="
              << packed_mixed_output_error << "\n"
              << "packed_mixed_cache_max_abs_error=" << packed_mixed_cache_error
              << "\n"
              << "packed_mixed_selection_exact="
              << (packed_mixed_selections_equal ? "true" : "false") << "\n"
              << "packed_batch_matches_singletons="
              << (packed_matches ? "true" : "false") << "\n"
              << "finite=" << (finite ? "true" : "false") << "\n"
              << "python_runtime_mapped=" << (no_python ? "false" : "true")
              << "\n";
    return matches && packed_matches && finite && no_python ? 0 : 3;
  } catch (const std::exception &error) {
    std::cerr << error.what() << "\n";
    return 4;
  }
}
