#include <ATen/ATen.h>
#include <torch/torch.h>

#include <algorithm>
#include <array>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "qvac_grid/models/qwen4_exp/qwen_gated_delta.h"
#include "qvac_grid/models/qwen4_exp/qwen_model_config.h"
#include "qvac_grid/models/qwen4_exp/qwen_package_kernels.h"
#include "qvac_grid/model_loader/torch_checkpoint.h"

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
    if (argc != 4) {
      std::cerr << "usage: " << argv[0]
                << " MODEL COMMON_OPS QWEN_KERNEL_MANIFEST\n";
      return 2;
    }
    if (!torch::cuda::is_available())
      throw std::runtime_error("CUDA is unavailable through LibTorch");

    at::manual_seed(20260913);
    const at::Device device(at::kCUDA, 0);
    qvac_grid::TorchCheckpoint checkpoint(argv[1]);
    const auto config = qvac_grid::QwenModelConfig::from_model_directory(argv[1]).gated_delta_config();
    // The layer launches its Triton and CuTe DSL (FlashInfer GDN prefill)
    // kernels through the Qwen4Exp package named by the manifest, which
    // compiles them at run time.
    (void)qvac_grid::qwen_package_kernels(device.index(), argv[3]);
    auto make_layer = [&]() {
      return std::make_unique<qvac_grid::QwenGatedDeltaDecode>(
          checkpoint, config, "model.language_model.layers.0.linear_attn.", argv[2],
          device, 0, 2, 5);
    };
    auto batched = make_layer();
    auto sequential = make_layer();
    constexpr std::int64_t tokens = 32;
    const at::Tensor hidden =
        (at::randn({tokens, 2560},
                   at::TensorOptions().device(device).dtype(at::kFloat)) *
         0.2)
            .to(at::kBFloat16);
    const at::Tensor state_index =
        at::zeros({1}, at::TensorOptions().device(device).dtype(at::kInt));

    const at::Tensor batched_output =
        batched->forward_prefill(hidden, state_index);
    std::vector<at::Tensor> token_outputs;
    token_outputs.reserve(tokens);
    for (std::int64_t token = 0; token < tokens; ++token) {
      token_outputs.push_back(
          sequential->forward_decode(hidden.narrow(0, token, 1), state_index));
    }
    const at::Tensor sequential_output = at::cat(token_outputs, 0);
    const double output_error =
        max_difference(batched_output, sequential_output);
    const double convolution_state_error = max_difference(
        batched->convolution_state(), sequential->convolution_state());
    const double recurrent_state_error = max_difference(
        batched->recurrent_state(), sequential->recurrent_state());
    const bool finite = at::isfinite(batched_output).all().item<bool>();
    const bool shape =
        batched_output.sizes() == at::IntArrayRef({tokens, 2560});
    // The prefill kernel accumulates all tokens inside one program while
    // decode launches one program per token, so FP32 reduction ordering can
    // differ slightly before the BF16 output projection.
    const bool matches = output_error <= 0.25 &&
                         recurrent_state_error <= 0.05 &&
                         convolution_state_error == 0.0;

    auto packed = make_layer();
    auto packed_reference = make_layer();
    const at::Tensor packed_indices = at::tensor(
        {4, 1, 3}, at::TensorOptions().device(device).dtype(at::kInt));
    const std::vector<std::int64_t> packed_slots = {4, 1, 3};
    auto check_packed_chunk = [&](const std::vector<std::int32_t> &lengths) {
      std::vector<std::int32_t> starts;
      starts.reserve(lengths.size());
      std::int32_t total = 0;
      for (const std::int32_t length : lengths) {
        starts.push_back(total);
        total += length;
      }
      const at::Tensor chunk =
          (at::randn({total, 2560},
                     at::TensorOptions().device(device).dtype(at::kFloat)) *
           0.2)
              .to(at::kBFloat16);
      const at::Tensor packed_output = packed->forward_prefill_packed(
          chunk, packed_indices, starts, lengths, packed_slots);
      std::vector<at::Tensor> reference_outputs;
      reference_outputs.reserve(lengths.size());
      for (std::size_t sequence = 0; sequence < lengths.size(); ++sequence) {
        reference_outputs.push_back(packed_reference->forward_prefill(
            chunk.narrow(0, starts[sequence], lengths[sequence]),
            packed_indices.narrow(0, static_cast<std::int64_t>(sequence), 1),
            packed_slots[sequence]));
      }
      const at::Tensor reference_output = at::cat(reference_outputs, 0);
      return std::array<double, 3>{
          max_difference(packed_output, reference_output),
          max_difference(packed->convolution_state(),
                         packed_reference->convolution_state()),
          max_difference(packed->recurrent_state(),
                         packed_reference->recurrent_state())};
    };
    // The second packed call resumes all three states and includes a length-one
    // segment, matching a heterogeneous MIXED batch with one decode-like row.
    const auto packed_first =
        check_packed_chunk(std::vector<std::int32_t>{5, 1, 9});
    const auto packed_second =
        check_packed_chunk(std::vector<std::int32_t>{1, 4, 2});
    const auto packed_long =
        check_packed_chunk(std::vector<std::int32_t>{4096, 1, 1});
    // Match the scheduler's real split-prefill shape. The second call resumes
    // the same three states after two 8,192-token chunks and a trailing mixed
    // decode row, then completes each long request with 1,808 tokens.
    const auto packed_split_first =
        check_packed_chunk(std::vector<std::int32_t>{8192, 8192, 1});
    const auto packed_split_second =
        check_packed_chunk(std::vector<std::int32_t>{1808, 1808, 1});
    const double packed_output_error =
        std::max({packed_first[0], packed_second[0], packed_long[0],
                  packed_split_first[0], packed_split_second[0]});
    const double packed_convolution_state_error =
        std::max({packed_first[1], packed_second[1], packed_long[1],
                  packed_split_first[1], packed_split_second[1]});
    const double packed_recurrent_state_error =
        std::max({packed_first[2], packed_second[2], packed_long[2],
                  packed_split_first[2], packed_split_second[2]});
    // FlashInfer (as chunk_gated_delta_rule dispatches it) runs the packed
    // three-sequence batch on its non-CP kernel and each single sequence on
    // the context-parallel one, so the two differ by reduction order. Each
    // kernel's exactness against FlashInfer is checked by
    // qvac_grid_flashinfer_gdn_prefill_differential.
    const bool packed_matches = packed_output_error <= 3.0e-2 &&
                                packed_recurrent_state_error <= 1.0e-2 &&
                                packed_convolution_state_error == 0.0;
    // Exercise the model-to-dispatcher checkpoint metadata, not only the
    // FlashInfer wrapper: unaligned tracked rows must restore the state at
    // the preceding 64-token boundary, including a resumed prefix.
    for (const std::int64_t prefix : {0, 17}) {
      auto tracked = make_layer();
      auto reference = make_layer();
      const auto indices = at::tensor({0, 1}, state_index.options());
      const std::vector<std::int64_t> slots{0, 1};
      if (prefix) {
        const auto initial = at::randn({2 * prefix, 2560}, hidden.options()) * 0.1;
        for (auto* layer : {tracked.get(), reference.get()})
          (void)layer->forward_prefill_packed(initial, indices,
              {0, static_cast<std::int32_t>(prefix)},
              {static_cast<std::int32_t>(prefix), static_cast<std::int32_t>(prefix)}, slots);
      }
      const auto input = at::randn({194, 2560}, hidden.options()) * 0.1;
      const auto track = qvac_grid::make_gated_delta_extend_track(
          {129, 65}, {prefix, prefix}, {prefix + 65, prefix + 65}, {2, 3},
          slots, 3, 64, tracked->chunk_state_layout(), device);
      (void)tracked->forward_prefill_packed(input, indices, {0, 129}, {129, 65}, slots, &track);
      (void)reference->forward_prefill_packed(
          at::cat({input.narrow(0, 0, 64), input.narrow(0, 129, 64)}, 0),
          indices, {0, 64}, {64, 64}, slots);
      for (std::int64_t row = 0; row < 2; ++row) {
        if (max_difference(tracked->convolution_state()[row + 2],
                           reference->convolution_state()[row]) != 0.0 ||
            max_difference(tracked->recurrent_state()[row + 2],
                           reference->recurrent_state()[row]) > 1.0e-2)
          throw std::runtime_error("dispatcher prefill checkpoint state mismatch");
      }
    }
    const bool no_python = !python_runtime_mapped();

    std::cout << "component=qwen_gated_delta_prefill\n"
              << "tensor_parallel_size=2\n"
              << "tokens=" << tokens << "\n"
              << "output_max_abs_error=" << output_error << "\n"
              << "convolution_state_max_abs_error=" << convolution_state_error
              << "\n"
              << "recurrent_state_max_abs_error=" << recurrent_state_error
              << "\n"
              << "batched_matches_sequential=" << (matches ? "true" : "false")
              << "\n"
              << "packed_sequences=3\n"
              << "packed_output_max_abs_error=" << packed_output_error << "\n"
              << "packed_convolution_state_max_abs_error="
              << packed_convolution_state_error << "\n"
              << "packed_recurrent_state_max_abs_error="
              << packed_recurrent_state_error << "\n"
              << "packed_matches_singleton="
              << (packed_matches ? "true" : "false") << "\n"
              << "finite=" << (finite ? "true" : "false") << "\n"
              << "python_runtime_mapped=" << (no_python ? "false" : "true")
              << "\n";
    return shape && finite && matches && packed_matches && no_python ? 0 : 3;
  } catch (const std::exception &error) {
    std::cerr << error.what() << "\n";
    return 4;
  }
}
