#include <ATen/ATen.h>
#include <torch/torch.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "qvac_grid/model_executor/multi_device_cuda_graph.h"
#include "qvac_grid/models/qwen4_exp/qwen_package_kernels.h"
#include "qvac_grid/models/qwen4_exp/qwen_ple.h"
#include "qvac_grid/models/qwen4_exp/qwen_decoder_layer.h"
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
} // namespace

int main(int argc, char **argv) {
  try {
    if (argc != 2 && argc != 3) {
      std::cerr << "usage: " << argv[0]
                << " MODEL_DIRECTORY [QWEN_KERNEL_MANIFEST]\n";
      return 2;
    }
    if (!torch::cuda::is_available())
      throw std::runtime_error("CUDA is unavailable through LibTorch");
    const at::Device device(at::kCUDA, 0);
    qvac_grid::TorchCheckpoint checkpoint(argv[1]);
    // The pinned gather, n-gram hash and prefill convolution compile at run
    // time through the Qwen4Exp kernel package named by the manifest.
    if (argc == 3)
      (void)qvac_grid::qwen_package_kernels(device.index(), argv[2]);
    qvac_grid::Qwen4ExpLayerExtensionMixin extension;
    extension.ple.push_back(std::make_unique<qvac_grid::QwenPleDecode>(
        checkpoint, qvac_grid::QwenModelConfig::from_model_directory(checkpoint.model_directory()), device, 4, 1, 248044, nullptr, argc == 3));
    auto& ple = *extension.ple.front();
    const at::Tensor input =
        (at::randn({1, 4 * 2560},
                   at::TensorOptions().device(device).dtype(at::kFloat)) *
         0.2)
            .to(at::kBFloat16);
    const at::Tensor token =
        at::tensor({17}, at::TensorOptions().device(device).dtype(at::kLong));
    // Request rows use nonzero state slots: slot 0 is the padding slot, which
    // the packed prefill convolution never writes back.
    const at::Tensor state =
        at::ones({1}, at::TensorOptions().device(device).dtype(at::kInt));
    const at::Tensor output = extension.add_ple_decode({input}, {state}, token, {}).front();
    constexpr std::array<std::int64_t, 16> expected = {
        7961118,   35595600,  53154041,  65925962,  86478454,  100794091,
        133015820, 144041389, 176216895, 183261499, 211010573, 235637741,
        252030661, 269649351, 289128081, 308564037};
    const bool ids_match = ple.last_lookup_ids().size() == 1 &&
                           ple.last_lookup_ids().front() == expected;
    (void)ple.forward(
        input,
        at::tensor({42}, at::TensorOptions().device(device).dtype(at::kLong)),
        state);
    ple.reset_state();
    const at::Tensor replay = extension.add_ple_decode({input}, {state}, token, {}).front();
    const bool replay_exact = at::equal(output, replay);
    ple.reset_state();
    qvac_grid::QwenPleDecode sequential(checkpoint, qvac_grid::QwenModelConfig::from_model_directory(checkpoint.model_directory()), device, 4);
    constexpr std::int64_t prefill_tokens = 16;
    const at::Tensor prefill_input =
        (at::randn({prefill_tokens, 4 * 2560},
                   at::TensorOptions().device(device).dtype(at::kFloat)) *
         0.2)
            .to(at::kBFloat16);
    const at::Tensor prefill_ids =
        at::arange(17, 17 + prefill_tokens,
                   at::TensorOptions().device(device).dtype(at::kLong));
    const at::Tensor batched_prefill =
        extension.add_ple_extend(prefill_input, prefill_ids, state);
    std::vector<at::Tensor> sequential_rows;
    sequential_rows.reserve(prefill_tokens);
    for (std::int64_t index = 0; index < prefill_tokens; ++index) {
      sequential_rows.push_back(
          sequential.forward(prefill_input.narrow(0, index, 1),
                             prefill_ids.narrow(0, index, 1), state));
    }
    const at::Tensor sequential_prefill = at::cat(sequential_rows, 0);
    const double prefill_error =
        (batched_prefill.to(at::kFloat) - sequential_prefill.to(at::kFloat))
            .abs()
            .max()
            .item<double>();
    const at::Tensor continuation_input = prefill_input.narrow(0, 0, 1);
    const at::Tensor continuation_id =
        at::tensor({99}, at::TensorOptions().device(device).dtype(at::kLong));
    const at::Tensor batched_continuation =
        ple.forward(continuation_input, continuation_id, state);
    const at::Tensor sequential_continuation =
        sequential.forward(continuation_input, continuation_id, state);
    const double continuation_error = (batched_continuation.to(at::kFloat) -
                                       sequential_continuation.to(at::kFloat))
                                          .abs()
                                          .max()
                                          .item<double>();
    const bool prefill_matches =
        prefill_error <= 0.015625 && continuation_error <= 0.015625;
    ple.reset_state();
    sequential.reset_state();
    const at::Tensor batch_tokens =
        at::tensor({77, 77, 91, 77, 91, 91, 123, 77},
                   at::TensorOptions().device(device).dtype(at::kLong));
    const at::Tensor batch_states =
        at::tensor({3, 1, 3, 2, 1, 3, 2, 3},
                   at::TensorOptions().device(device).dtype(at::kInt));
    const at::Tensor prepared_batch =
        ple.prepare_embedding(batch_tokens, batch_states);
    const at::Tensor prepared_batch_cpu = prepared_batch.cpu();
    const auto batched_lookup_ids = ple.last_lookup_ids();

    const at::Tensor batch_tokens_cpu = batch_tokens.cpu();
    const at::Tensor batch_states_cpu = batch_states.to(at::kLong).cpu();
    const auto *token_data = batch_tokens_cpu.const_data_ptr<std::int64_t>();
    const auto *state_data = batch_states_cpu.const_data_ptr<std::int64_t>();
    std::vector<at::Tensor> prepared_rows;
    std::vector<std::array<std::int64_t, 16>> sequential_lookup_ids;
    prepared_rows.reserve(batch_tokens.size(0));
    sequential_lookup_ids.reserve(batch_tokens.size(0));
    for (std::int64_t row = 0; row < batch_tokens.size(0); ++row) {
      prepared_rows.push_back(
          sequential.prepare_embedding_token(token_data[row], state_data[row]));
      sequential_lookup_ids.push_back(sequential.last_lookup_ids().front());
    }
    const at::Tensor prepared_sequential_cpu = at::cat(prepared_rows, 0).cpu();

    const at::Tensor continuation_tokens = at::tensor(
        {77, 123, 91}, at::TensorOptions().device(device).dtype(at::kLong));
    const at::Tensor continuation_states = at::tensor(
        {3, 1, 2}, at::TensorOptions().device(device).dtype(at::kInt));
    const at::Tensor batched_history_continuation =
        ple.prepare_embedding(continuation_tokens, continuation_states);
    const auto batched_continuation_ids = ple.last_lookup_ids();
    const at::Tensor continuation_tokens_cpu = continuation_tokens.cpu();
    const at::Tensor continuation_states_cpu =
        continuation_states.to(at::kLong).cpu();
    const auto *continuation_token_data =
        continuation_tokens_cpu.const_data_ptr<std::int64_t>();
    const auto *continuation_state_data =
        continuation_states_cpu.const_data_ptr<std::int64_t>();
    std::vector<at::Tensor> sequential_continuation_rows;
    std::vector<std::array<std::int64_t, 16>> sequential_continuation_ids;
    for (std::int64_t row = 0; row < continuation_tokens.size(0); ++row) {
      sequential_continuation_rows.push_back(sequential.prepare_embedding_token(
          continuation_token_data[row], continuation_state_data[row]));
      sequential_continuation_ids.push_back(
          sequential.last_lookup_ids().front());
    }
    double batched_embedding_error = 0.0;
    double batched_history_embedding_error = 0.0;
    const at::Tensor sequential_history_embedding =
        at::cat(sequential_continuation_rows, 0);
    if (argc != 3) {
      batched_embedding_error = (prepared_batch_cpu.to(at::kFloat) -
                                 prepared_sequential_cpu.to(at::kFloat))
                                    .abs()
                                    .max()
                                    .item<double>();
      batched_history_embedding_error =
          (batched_history_continuation.to(at::kFloat) -
           sequential_history_embedding.to(at::kFloat))
              .abs()
              .max()
              .item<double>();
    }
    const bool batched_decode_parity =
        (argc == 3 || prepared_batch.sizes() == at::IntArrayRef({8, 2560})) &&
        (argc == 3 || batched_embedding_error <= 0.015625) &&
        batched_lookup_ids == sequential_lookup_ids &&
        (argc == 3 || batched_history_embedding_error <= 0.015625) &&
        batched_continuation_ids == sequential_continuation_ids;

    // The overlapped decode path keeps the last two consumed tokens on the
    // device and hashes the next lookup without a host round trip.  Exercise
    // that path with the parity case that crosses from a 67-token prefill into
    // decode and compare every lookup and history update with the host path.
    bool device_decode_lookup_parity = true;
    bool device_decode_history_parity = true;
    if (argc == 3) {
      std::vector<std::int64_t> parity_prompt(67);
      for (std::size_t index = 0; index < parity_prompt.size(); ++index)
        parity_prompt[index] =
            9419 + static_cast<std::int64_t>((index + 13) % 7);
      const std::vector<std::int64_t> parity_continuation = {
          9422, 9423, 9424, 487, 198, 285, 3919, 91, 9286, 91, 9585};

      ple.reset_state();
      for (const std::int64_t prompt_token : parity_prompt)
        (void)ple.prepare_embedding_token(prompt_token, 0);
      std::vector<std::array<std::int64_t, 16>> expected_device_ids;
      expected_device_ids.reserve(parity_continuation.size());
      for (const std::int64_t continuation_token : parity_continuation) {
        (void)ple.prepare_embedding_token(continuation_token, 0);
        expected_device_ids.push_back(ple.last_lookup_ids().front());
      }

      ple.reset_state();
      for (const std::int64_t prompt_token : parity_prompt)
        (void)ple.prepare_embedding_token(prompt_token, 0);
      ple.upload_history(0);
      const at::Tensor device_slot =
          at::zeros({1}, at::TensorOptions().device(device).dtype(at::kInt));
      const at::Tensor device_slot_long = device_slot.to(at::kLong);
      std::array<std::int64_t, 2> expected_history = {
          parity_prompt[parity_prompt.size() - 2], parity_prompt.back()};
      for (std::size_t step = 0; step < parity_continuation.size(); ++step) {
        const std::int64_t continuation_token = parity_continuation[step];
        const at::Tensor device_token =
            at::tensor({continuation_token},
                       at::TensorOptions().device(device).dtype(at::kLong));
        const at::Tensor device_ids =
            ple.prepare_embedding_device(device_token, device_slot).cpu();
        const std::vector<std::int64_t> expected_ids(
            expected_device_ids[step].begin(), expected_device_ids[step].end());
        const at::Tensor expected_ids_tensor =
            at::tensor(expected_ids, at::TensorOptions().dtype(at::kLong))
                .view({1, 16});
        device_decode_lookup_parity =
            device_decode_lookup_parity &&
            at::equal(device_ids, expected_ids_tensor);

        expected_history = {expected_history[1], continuation_token};
        const at::Tensor device_history =
            ple.target_verify_context(device_slot_long).cpu();
        const at::Tensor expected_history_tensor =
            at::tensor({expected_history[0], expected_history[1]},
                       at::TensorOptions().dtype(at::kLong))
                .view({1, 2});
        device_decode_history_parity =
            device_decode_history_parity &&
            at::equal(device_history, expected_history_tensor);
      }
    }

    double decode_graph_step_1_error = 0.0;
    double decode_graph_step_2_error = 0.0;
    bool decode_graph_matches_eager = true;
    if (argc == 3) {
      ple.reset_state();
      sequential.reset_state();
      at::Tensor graph_branch =
          at::randn({1, 4 * 2560},
                    at::TensorOptions().device(device).dtype(at::kFloat))
              .to(at::kBFloat16);
      at::Tensor graph_embedding =
          at::randn({1, 2560},
                    at::TensorOptions().device(device).dtype(at::kFloat))
              .to(at::kBFloat16);
      at::Tensor graph_state =
          at::zeros({1}, at::TensorOptions().device(device).dtype(at::kInt));
      qvac_grid::MultiDeviceCudaGraph graph({0});
      {
        const qvac_grid::ModelCaptureMode capture_mode;
        graph.capture(
            [&] {
              return extension.add_ple_decode(
                  {graph_branch}, {graph_state}, {}, graph_embedding).front();
            },
            /*warm_up=*/true);
      }

      const at::Tensor active_state =
          at::full({1}, 3, at::TensorOptions().device(device).dtype(at::kInt));
      const at::Tensor step_1_branch =
          at::randn({1, 4 * 2560},
                    at::TensorOptions().device(device).dtype(at::kFloat))
              .to(at::kBFloat16);
      const at::Tensor step_1_embedding =
          at::randn({1, 2560},
                    at::TensorOptions().device(device).dtype(at::kFloat))
              .to(at::kBFloat16);
      graph_branch.copy_(step_1_branch);
      graph_embedding.copy_(step_1_embedding);
      graph_state.copy_(active_state);
      graph.replay();
      graph.synchronize();
      const at::Tensor graph_step_1 = graph.output().clone();
      const at::Tensor eager_step_1 = sequential.forward_with_embedding(
          step_1_branch, step_1_embedding, active_state);
      decode_graph_step_1_error =
          (graph_step_1.to(at::kFloat) - eager_step_1.to(at::kFloat))
              .abs()
              .max()
              .item<double>();

      const at::Tensor step_2_branch =
          at::randn({1, 4 * 2560},
                    at::TensorOptions().device(device).dtype(at::kFloat))
              .to(at::kBFloat16);
      const at::Tensor step_2_embedding =
          at::randn({1, 2560},
                    at::TensorOptions().device(device).dtype(at::kFloat))
              .to(at::kBFloat16);
      graph_branch.copy_(step_2_branch);
      graph_embedding.copy_(step_2_embedding);
      graph.replay();
      graph.synchronize();
      const at::Tensor graph_step_2 = graph.output().clone();
      const at::Tensor eager_step_2 = sequential.forward_with_embedding(
          step_2_branch, step_2_embedding, active_state);
      decode_graph_step_2_error =
          (graph_step_2.to(at::kFloat) - eager_step_2.to(at::kFloat))
              .abs()
              .max()
              .item<double>();
      decode_graph_matches_eager = decode_graph_step_1_error <= 0.015625 &&
                                   decode_graph_step_2_error <= 0.015625;
    }

    ple.reset_state();
    sequential.reset_state();
    const at::Tensor packed_states = at::tensor(
        {2, 1, 3}, at::TensorOptions().device(device).dtype(at::kInt));
    const std::vector<std::int64_t> packed_state_slots = {2, 1, 3};
    const at::Tensor prime_input =
        (at::randn({3, 4 * 2560},
                   at::TensorOptions().device(device).dtype(at::kFloat)) *
         0.2)
            .to(at::kBFloat16);
    const at::Tensor prime_tokens = at::tensor(
        {301, 401, 501}, at::TensorOptions().device(device).dtype(at::kLong));
    (void)ple.forward(prime_input, prime_tokens, packed_states);
    (void)sequential.forward(prime_input, prime_tokens, packed_states);

    const std::vector<std::int32_t> packed_starts = {0, 5, 17};
    const std::vector<std::int32_t> packed_lengths = {5, 12, 2};
    constexpr std::int64_t packed_tokens_count = 19;
    const at::Tensor packed_input =
        (at::randn({packed_tokens_count, 4 * 2560},
                   at::TensorOptions().device(device).dtype(at::kFloat)) *
         0.2)
            .to(at::kBFloat16);
    const at::Tensor packed_tokens =
        at::tensor({11, 12, 13, 14, 15, 101, 102, 103, 104, 105, 106, 107, 108,
                    109, 110, 111, 112, 201, 202},
                   at::TensorOptions().device(device).dtype(at::kLong));
    qvac_grid::QwenPackedPrefillMetadata metadata;
    metadata.start_locs = packed_starts;
    metadata.sequence_lens = packed_lengths;
    metadata.recurrent_state_slots = packed_state_slots;
    const at::Tensor packed_output = extension.add_ple_packed_extend(
        {packed_input}, {packed_tokens}, {packed_states}, metadata).front();
    const auto packed_lookup_ids = ple.last_lookup_ids();
    std::vector<at::Tensor> packed_reference_segments;
    std::vector<std::array<std::int64_t, 16>> packed_reference_ids;
    for (std::size_t sequence = 0; sequence < packed_lengths.size();
         ++sequence) {
      packed_reference_segments.push_back(sequential.forward_prefill(
          packed_input.narrow(0, packed_starts[sequence],
                              packed_lengths[sequence]),
          packed_tokens.narrow(0, packed_starts[sequence],
                               packed_lengths[sequence]),
          packed_states.narrow(0, static_cast<std::int64_t>(sequence), 1)));
      const auto &sequence_ids = sequential.last_lookup_ids();
      packed_reference_ids.insert(packed_reference_ids.end(),
                                  sequence_ids.begin(), sequence_ids.end());
    }
    const at::Tensor packed_reference = at::cat(packed_reference_segments, 0);
    const double packed_prefill_error =
        (packed_output.to(at::kFloat) - packed_reference.to(at::kFloat))
            .abs()
            .max()
            .item<double>();
    const at::Tensor packed_continuation_input = packed_input.narrow(0, 0, 3);
    const at::Tensor packed_continuation_tokens = at::tensor(
        {701, 702, 703}, at::TensorOptions().device(device).dtype(at::kLong));
    const at::Tensor packed_continuation = ple.forward(
        packed_continuation_input, packed_continuation_tokens, packed_states);
    const at::Tensor packed_reference_continuation = sequential.forward(
        packed_continuation_input, packed_continuation_tokens, packed_states);
    const double packed_continuation_error =
        (packed_continuation.to(at::kFloat) -
         packed_reference_continuation.to(at::kFloat))
            .abs()
            .max()
            .item<double>();
    const bool packed_prefill_matches =
        packed_output.sizes() ==
            at::IntArrayRef({packed_tokens_count, 4 * 2560}) &&
        packed_lookup_ids == packed_reference_ids &&
        packed_prefill_error <= 0.015625 &&
        packed_continuation_error <= 0.015625;

    // Hold the packed shapes and arithmetic fixed while comparing the
    // production pinned-table gather with the reference host row gather.
    // Singleton comparisons above permit GEMM shape-dependent rounding;
    // switching the gather itself must preserve every output bit.
    sequential.reset_state();
    (void)sequential.forward(prime_input, prime_tokens, packed_states);
    const at::Tensor packed_host_gather = sequential.forward_prefill_packed(
        packed_input, packed_tokens, packed_states, packed_starts,
        packed_lengths, packed_state_slots);
    const bool packed_gather_exact = at::equal(packed_output, packed_host_gather);
    const at::Tensor packed_host_continuation = sequential.forward(
        packed_continuation_input, packed_continuation_tokens, packed_states);
    const bool packed_gather_continuation_exact =
        at::equal(packed_continuation, packed_host_continuation);

    // TARGET_VERIFY must cache every exact short-convolution window that four
    // sequential decode calls would produce. Acceptance can select any row,
    // including row 0 when the first draft is rejected.
    auto verify_pool = std::make_shared<qvac_grid::MambaStatePool>(3, device);
    verify_pool->reserve_gdn_layers(1, 1, 1, 1, 1, 1);
    (void)verify_pool->register_gdn_layer(1, 1, 1, 1, 1);
    verify_pool->reserve_ple_layers(1, 10240, 9);
    qvac_grid::Qwen4ExpLayerExtensionMixin verify_extension;
    verify_extension.ple.push_back(std::make_unique<qvac_grid::QwenPleDecode>(
        checkpoint, qvac_grid::QwenModelConfig::from_model_directory(checkpoint.model_directory()), device, 4, 1, 248044, verify_pool, argc == 3));
    auto& verify_ple = *verify_extension.ple.front();
    verify_pool->reserve_speculative(/*rows=*/1, /*steps=*/4);

    auto sequential_pool =
        std::make_shared<qvac_grid::MambaStatePool>(3, device);
    sequential_pool->reserve_ple_layers(1, 10240, 9);
    qvac_grid::QwenPleDecode sequential_ple(checkpoint, qvac_grid::QwenModelConfig::from_model_directory(checkpoint.model_directory()), device, 4, 1, 248044,
                                            sequential_pool);
    const at::Tensor verify_branches =
        at::randn({4, 10240},
                  at::TensorOptions().device(device).dtype(at::kFloat))
            .to(at::kBFloat16);
    const at::Tensor verify_embeddings =
        at::randn({4, 2560},
                  at::TensorOptions().device(device).dtype(at::kFloat))
            .to(at::kBFloat16);
    const at::Tensor verify_slot =
        at::tensor({1}, at::TensorOptions().device(device).dtype(at::kInt));
    const auto adapter_output = verify_extension.add_ple_verify(
        {verify_branches}, {}, verify_embeddings, {verify_slot}).front().clone();
    verify_ple.reset_state();
    const auto adapter_reference = verify_ple.forward_prefill_with_embedding(
        verify_branches, verify_embeddings, verify_slot);
    if (!at::equal(adapter_output, adapter_reference))
      throw std::runtime_error("decoder extension prepared-embedding verify differs");
    verify_ple.reset_state();
    const at::Tensor verify_output = verify_ple.forward_prefill_with_embedding(
        verify_branches, verify_embeddings, verify_slot,
        /*target_verify=*/true);
    std::vector<at::Tensor> sequential_verify_rows;
    std::vector<at::Tensor> sequential_verify_states;
    sequential_verify_rows.reserve(4);
    sequential_verify_states.reserve(4);
    for (std::int64_t step = 0; step < 4; ++step) {
      sequential_verify_rows.push_back(sequential_ple.forward_with_embedding(
          verify_branches.narrow(0, step, 1),
          verify_embeddings.narrow(0, step, 1), verify_slot));
      sequential_verify_states.push_back(
          sequential_pool->ple_convolution_state(0).select(0, 1).clone());
    }
    const at::Tensor sequential_verify_output =
        at::cat(sequential_verify_rows, 0);
    const at::Tensor verify_states =
        verify_pool->packed_ple_intermediate_convolution_windows()
            .select(0, 0)
            .select(0, 0);
    const double target_verify_output_error =
        (verify_output.to(at::kFloat) - sequential_verify_output.to(at::kFloat))
            .abs()
            .max()
            .item<double>();
    double target_verify_state_error = 0.0;
    for (std::int64_t step = 0; step < 4; ++step) {
      target_verify_state_error =
          std::max(target_verify_state_error,
                   (verify_states.select(0, step).to(at::kFloat) -
                    sequential_verify_states[static_cast<std::size_t>(step)].to(
                        at::kFloat))
                       .abs()
                       .max()
                       .item<double>());
    }
    bool target_verify_matches = target_verify_output_error <= 0.015625 &&
                                 target_verify_state_error == 0.0;
    if (argc == 3) {
      const at::Tensor committed = verify_pool->ple_convolution_state(0).clone();
      const at::Tensor padding_output = verify_ple.forward_prefill_with_embedding(
          verify_branches, verify_embeddings, at::zeros_like(verify_slot), true);
      target_verify_matches = target_verify_matches &&
          at::equal(padding_output, verify_branches) &&
          at::equal(verify_pool->ple_convolution_state(0), committed) &&
          at::count_nonzero(verify_states).item<std::int64_t>() == 0;
    }

    constexpr int prepare_repeats = 20;
    double batched_prepare_ms = 0.0;
    double sequential_prepare_ms = 0.0;
    for (int repeat = 0; repeat < prepare_repeats; ++repeat) {
      ple.reset_state();
      (void)batch_tokens.cpu();
      auto begin = std::chrono::steady_clock::now();
      (void)ple.prepare_embedding(batch_tokens, batch_states).cpu();
      batched_prepare_ms += std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - begin)
                                .count();

      sequential.reset_state();
      (void)batch_tokens.cpu();
      begin = std::chrono::steady_clock::now();
      std::vector<at::Tensor> rows;
      rows.reserve(batch_tokens.size(0));
      for (std::int64_t row = 0; row < batch_tokens.size(0); ++row) {
        rows.push_back(sequential.prepare_embedding_token(token_data[row],
                                                          state_data[row]));
      }
      (void)at::cat(rows, 0).cpu();
      sequential_prepare_ms += std::chrono::duration<double, std::milli>(
                                   std::chrono::steady_clock::now() - begin)
                                   .count();
    }
    batched_prepare_ms /= prepare_repeats;
    sequential_prepare_ms /= prepare_repeats;
    const bool finite = at::isfinite(output).all().item<bool>();
    const bool no_python = !python_runtime_mapped();
    std::cout
        << "component=qwen_ple_decode\n"
        << "embedding_heads=16\n"
        << "embedding_width=2560\n"
        << "hash_ids_match=" << (ids_match ? "true" : "false") << "\n"
        << "mapped_checkpoint_shards=" << checkpoint.mapped_shard_count()
        << "\nreset_replay_exact=" << (replay_exact ? "true" : "false")
        << "\nprefill_tokens=" << prefill_tokens
        << "\nprefill_max_abs_error=" << prefill_error
        << "\ncontinuation_max_abs_error=" << continuation_error
        << "\nbatched_prefill_matches_sequential="
        << (prefill_matches ? "true" : "false") << "\nbatched_decode_rows=8"
        << "\nbatched_decode_history_embedding_parity="
        << (batched_decode_parity ? "true" : "false")
        << "\nbatched_embedding_max_abs_error=" << batched_embedding_error
        << "\nbatched_history_embedding_max_abs_error="
        << batched_history_embedding_error << "\ndevice_decode_lookup_parity="
        << (device_decode_lookup_parity ? "true" : "false")
        << "\ndevice_decode_history_parity="
        << (device_decode_history_parity ? "true" : "false")
        << "\ndecode_graph_step_1_max_abs_error=" << decode_graph_step_1_error
        << "\ndecode_graph_step_2_max_abs_error=" << decode_graph_step_2_error
        << "\ndecode_graph_matches_eager="
        << (decode_graph_matches_eager ? "true" : "false")
        << "\npacked_prefill_sequences=3"
        << "\npacked_prefill_tokens=" << packed_tokens_count
        << "\npacked_prefill_max_abs_error=" << packed_prefill_error
        << "\npacked_continuation_max_abs_error=" << packed_continuation_error
        << "\npacked_prefill_matches_singletons="
        << (packed_prefill_matches ? "true" : "false")
        << "\npacked_gather_matches_host_exact="
        << (packed_gather_exact ? "true" : "false")
        << "\npacked_gather_continuation_matches_host_exact="
        << (packed_gather_continuation_exact ? "true" : "false")
        << "\ntarget_verify_output_max_abs_error=" << target_verify_output_error
        << "\ntarget_verify_state_max_abs_error=" << target_verify_state_error
        << "\ntarget_verify_matches_sequential="
        << (target_verify_matches ? "true" : "false")
        << "\nprefill_convolution_aot=" << (argc == 3 ? "true" : "false")
        << "\nprefill_workspace_tokens="
        << ple.prefill_workspace_capacity_tokens()
        << "\nbatched_prepare_ms=" << batched_prepare_ms
        << "\nsequential_prepare_ms=" << sequential_prepare_ms
        << "\nfinite=" << (finite ? "true" : "false")
        << "\npython_runtime_mapped=" << (no_python ? "false" : "true") << "\n";
    return ids_match && replay_exact && prefill_matches &&
                   batched_decode_parity && packed_prefill_matches &&
                   packed_gather_exact && packed_gather_continuation_exact &&
                   device_decode_lookup_parity &&
                   device_decode_history_parity && decode_graph_matches_eager &&
                   target_verify_matches && finite && no_python
               ? 0
               : 3;
  } catch (const std::exception &error) {
    std::cerr << error.what() << "\n";
    return 4;
  }
}
