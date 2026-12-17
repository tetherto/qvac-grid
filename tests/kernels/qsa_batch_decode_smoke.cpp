#include "qvac_grid/models/qwen4_exp/qwen_qsa_attn_backend.h"
#include "qvac_grid/model_executor/forward_context.h"
#include <ATen/ATen.h>
#include <torch/torch.h>

#include <algorithm>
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

struct DecodeCase {
  std::int64_t slot;
  std::int64_t position;
  at::Tensor prefix;
  at::Tensor token;
};

}  // namespace

int main(int argc, char** argv) {
  try {
    qvac_grid::QsaAttnBackend backend;
    qvac_grid::ForwardContextScope context(qvac_grid::ForwardContext{backend});
    if (argc != 4 && argc != 5) {
      std::cerr << "usage: " << argv[0]
                << " MODEL QWEN_PACKAGE_MANIFEST QSA_AOT [FLASH_OPS]\n";
      return 2;
    }
    // FLASH_OPS (the sgl_kernel flash_ops library) is not packaged; without
    // it the test uses reference attention.
    const std::string flash_ops = argc == 5 ? argv[4] : "";
    if (!torch::cuda::is_available()) throw std::runtime_error("CUDA unavailable");
    constexpr std::int64_t capacity = 10004;
    constexpr std::int64_t state_slots = 17;
    constexpr std::int64_t page_size = 64;
    constexpr std::int64_t page_count = 1024;
    const at::Device device(at::kCUDA, 0);
    // The Qwen4Exp kernel package compiles its Triton kernels at run time.
    (void)qvac_grid::qwen_package_kernels(device.index(), argv[2]);
    const auto bf16 = at::TensorOptions().device(device).dtype(at::kBFloat16);
    const auto i32 = at::TensorOptions().device(device).dtype(at::kInt);
    const auto i64 = at::TensorOptions().device(device).dtype(at::kLong);
    at::manual_seed(20260916);

    qvac_grid::TorchCheckpoint checkpoint(argv[1]);
    auto pool = std::make_shared<qvac_grid::PagedAttentionKvPool>(
        state_slots, capacity, page_size, page_count, 256, device);
    qvac_grid::PagedSequenceAllocator pool_allocator(*pool);
    qvac_grid::QwenQsaAttentionDecode batched(
        checkpoint, qvac_grid::QwenModelConfig::from_model_directory(checkpoint.model_directory()),
        "model.language_model.layers.3.self_attn.",
        argv[3],
        device,
        0,
        2,
        state_slots,
        capacity,
        flash_ops,
        pool);

    std::vector<DecodeCase> cases;
    cases.reserve(15);
    auto make_case = [&](std::int64_t slot, std::int64_t position) {
      DecodeCase value{
          slot,
          position,
          at::randn({position, 2560}, bf16),
          at::randn({1, 2560}, bf16)};
      cases.push_back(std::move(value));
    };

    // B=2 uses a radix-style fork with physically shared prefix pages.
    const auto source = pool_allocator.allocate_sequence(16);
    if (!source || !pool_allocator.reserve(*source, 2048)) {
      throw std::runtime_error("cannot allocate QSA fork source");
    }
    DecodeCase source_case{
        16, 2048, at::randn({2048, 2560}, bf16), at::randn({1, 2560}, bf16)};
    batched.seed_prefix(
        source_case.prefix, at::arange(2048, i64).repeat({3, 1}), 16);
    // The prefix KV is written: commit it, as the runtime does after a step
    // (reserve only maps pages since committed and reserved lengths split).
    pool_allocator.commit(*source, 2048);
    const auto forked = pool_allocator.fork_sequence_prefix(*source, 15, 2048);
    if (!forked || !pool_allocator.reserve(*source, 2049) ||
        !pool_allocator.reserve(*forked, 2049)) {
      throw std::runtime_error("cannot reserve QSA fork continuations");
    }
    batched.prepare_sequence(15, 2048);
    cases.push_back(source_case);
    cases.push_back(
        DecodeCase{
            15, 2048, source_case.prefix, at::randn({1, 2560}, bf16)});

    const std::vector<std::int64_t> positions = {
        2, 3, 4, 1, 5, 2048, 2051, 9997, 9998, 9999, 10000, 6, 7};
    const std::vector<std::int64_t> slots = {
        3, 12, 1, 14, 5, 9, 2, 13, 4, 11, 6, 10, 7};
    for (std::size_t index = 0; index < positions.size(); ++index) {
      const auto allocation = pool_allocator.allocate_sequence(slots[index]);
      if (!allocation ||
          !pool_allocator.reserve(*allocation, positions[index] + 1)) {
        throw std::runtime_error("cannot allocate batched QSA sequence");
      }
      make_case(slots[index], positions[index]);
      batched.seed_prefix(
          cases.back().prefix,
          at::arange(positions[index], i64).repeat({3, 1}),
          slots[index]);
      pool_allocator.commit(*allocation, positions[index]);
    }

    std::vector<at::Tensor> actual_outputs(cases.size());
    std::vector<at::Tensor> actual_indices(cases.size());
    const std::vector<std::int64_t> group_sizes = {2, 3, 10};
    std::int64_t begin = 0;
    for (const std::int64_t batch : group_sizes) {
      std::vector<at::Tensor> tokens;
      std::vector<std::int32_t> states;
      std::vector<std::int64_t> logical;
      for (std::int64_t row = 0; row < batch; ++row) {
        const DecodeCase& value = cases[begin + row];
        tokens.push_back(value.token);
        states.push_back(static_cast<std::int32_t>(value.slot));
        logical.push_back(value.position);
      }
      const at::Tensor hidden = at::cat(tokens, 0);
      const at::Tensor positions_tensor =
          at::tensor(logical, i64).repeat({3, 1});
      const at::Tensor states_tensor = at::tensor(states, i32);
      const at::Tensor output =
          batched.forward(hidden, positions_tensor, states_tensor);
      const at::Tensor selected = batched.last_selected_tokens().clone();
      for (std::int64_t row = 0; row < batch; ++row) {
        actual_outputs[begin + row] = output.narrow(0, row, 1).clone();
        actual_indices[begin + row] = selected.narrow(0, row, 1).clone();
      }
      begin += batch;
    }

    auto reference_pool = std::make_shared<qvac_grid::PagedAttentionKvPool>(
        1, capacity, page_size, 160, 256, device);
    qvac_grid::PagedSequenceAllocator reference_pool_allocator(*reference_pool);
    qvac_grid::QwenQsaAttentionDecode singleton(
        checkpoint, qvac_grid::QwenModelConfig::from_model_directory(checkpoint.model_directory()),
        "model.language_model.layers.3.self_attn.",
        argv[3],
        device,
        0,
        2,
        1,
        capacity,
        flash_ops,
        reference_pool);
    const auto reference_allocation = reference_pool_allocator.allocate_sequence(0);
    if (!reference_allocation ||
        !reference_pool_allocator.reserve(*reference_allocation, capacity)) {
      throw std::runtime_error("cannot allocate singleton QSA reference");
    }

    double output_error = 0.0;
    double key_error = 0.0;
    bool indices_exact = true;
    std::int64_t max_selection_missing = 0;
    for (std::size_t index = 0; index < cases.size(); ++index) {
      const DecodeCase& value = cases[index];
      singleton.reset_state();
      singleton.seed_prefix(
          value.prefix,
          at::arange(value.position, i64).repeat({3, 1}),
          0);
      const at::Tensor expected = singleton.forward(
          value.token,
          at::full({3, 1}, value.position, i64),
          at::zeros({1}, i32));
      const double row_output_error =
          (actual_outputs[index].to(at::kFloat) - expected.to(at::kFloat))
              .abs()
              .max()
              .item<double>();
      output_error = std::max(
          output_error,
          row_output_error);
      const bool row_indices_exact =
          at::equal(actual_indices[index], singleton.last_selected_tokens());
      indices_exact = indices_exact && row_indices_exact;
      const at::Tensor actual_valid =
          actual_indices[index].masked_select(actual_indices[index] >= 0);
      const at::Tensor expected_valid =
          singleton.last_selected_tokens().masked_select(
              singleton.last_selected_tokens() >= 0);
      const std::int64_t overlap =
          (actual_valid.unsqueeze(1) == expected_valid.unsqueeze(0))
              .any(1)
              .sum()
              .item<std::int64_t>();
      max_selection_missing = std::max(
          max_selection_missing, actual_valid.numel() - overlap);
      const at::Tensor actual_location = pool->locations_for_positions(
          value.slot, at::full({1}, value.position, i64));
      const at::Tensor expected_location = reference_pool->locations_for_positions(
          0, at::full({1}, value.position, i64));
      const double row_key_error =
          (batched.key_cache().index_select(0, actual_location).to(at::kFloat) -
           singleton.key_cache()
               .index_select(0, expected_location)
               .to(at::kFloat))
              .abs()
              .max()
              .item<double>();
      key_error = std::max(key_error, row_key_error);
    }

    std::cout << "component=qsa_batch_decode\n"
              << "batch_sizes=2,3,10\n"
              << "heterogeneous_modulo4=true\n"
              << "positions_2048_2051_10000=true\n"
              << "permuted_direct_slots=true\n"
              << "forked_physical_pages=true\n"
              << "selected_order_exact="
              << (indices_exact ? "true" : "false") << "\n"
              << "selected_index_sets_exact="
              << (max_selection_missing == 0 ? "true" : "false") << "\n"
              << "max_selection_missing=" << max_selection_missing << "\n"
              << "kv_max_abs_error=" << key_error << "\n"
              << "output_max_abs_error=" << output_error << "\n";
    return max_selection_missing <= 16 && key_error <= 4.0 &&
                   output_error <= 0.5
               ? 0
               : 3;
  } catch (const std::exception& error) {
    std::cerr << error.what() << "\n";
    return 4;
  }
}
