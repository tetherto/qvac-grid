#include "qvac_grid/models/qwen4_exp/qwen_qsa_attn_backend.h"
#include "qvac_grid/model_executor/forward_context.h"
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime_api.h>
#include <torch/torch.h>

#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "qvac_grid/model_executor/multi_device_cuda_graph.h"
#include "qvac_grid/mem_cache/paged_sequence_allocator.h"
#include "qvac_grid/models/qwen4_exp/qwen_package_kernels.h"
#include "qvac_grid/models/qwen4_exp/qwen_qsa_attention_decode.h"
#include "qvac_grid/model_loader/torch_checkpoint.h"

int main(int argc, char **argv) {
  try {
    qvac_grid::QsaAttnBackend backend;
    qvac_grid::ForwardContextScope context(qvac_grid::ForwardContext{backend});
    if (argc != 4 && argc != 5) {
      std::cerr << "usage: " << argv[0]
                << " MODEL_DIRECTORY QWEN_PACKAGE_MANIFEST QSA_AOT_MODULE "
                   "[FLASH_OPS]\n";
      return 2;
    }
    // FLASH_OPS (the sgl_kernel flash_ops library) is not packaged; without
    // it the test uses reference attention.
    const std::string flash_ops = argc == 5 ? argv[4] : "";
    if (!torch::cuda::is_available())
      throw std::runtime_error("CUDA unavailable");
    at::manual_seed(20260914);
    const at::Device device(at::kCUDA, 0);
    // The Qwen4Exp kernel package compiles its Triton kernels at run time.
    (void)qvac_grid::qwen_package_kernels(device.index(), argv[2]);
    // Match scheduler-serving dimensions and its highest direct logical slot.
    constexpr std::int64_t prefix_tokens = 131;
    constexpr std::int64_t capacity = 2052;
    constexpr std::int64_t state_slots = 17;
    constexpr std::int64_t active_state = 16;
    constexpr std::int64_t page_size = 64;
    constexpr std::int64_t page_count = 129;
    const auto bf16 = at::TensorOptions().device(device).dtype(at::kBFloat16);
    const auto i64 = at::TensorOptions().device(device).dtype(at::kLong);
    const auto i32 = at::TensorOptions().device(device).dtype(at::kInt);

    qvac_grid::TorchCheckpoint checkpoint(argv[1]);
    auto kv_pool = std::make_shared<qvac_grid::PagedAttentionKvPool>(
        state_slots, capacity, page_size, page_count, 256, device,
        at::kBFloat16);
    qvac_grid::PagedSequenceAllocator kv_pool_allocator(*kv_pool);
    qvac_grid::QwenQsaAttentionDecode attention(
        checkpoint, qvac_grid::QwenModelConfig::from_model_directory(checkpoint.model_directory()), "model.language_model.layers.3.self_attn.", argv[3], device,
        0, 2, state_slots, capacity, flash_ops, kv_pool);
    auto eager_kv_pool = std::make_shared<qvac_grid::PagedAttentionKvPool>(
        state_slots, capacity, page_size, page_count, 256, device,
        at::kBFloat16);
    qvac_grid::PagedSequenceAllocator eager_kv_pool_allocator(*eager_kv_pool);
    qvac_grid::QwenQsaAttentionDecode eager_attention(
        checkpoint, qvac_grid::QwenModelConfig::from_model_directory(checkpoint.model_directory()), "model.language_model.layers.3.self_attn.", argv[3], device,
        0, 2, state_slots, capacity, flash_ops, eager_kv_pool);
    const auto active_allocation = kv_pool_allocator.allocate_sequence(active_state);
    const auto eager_active_allocation =
        eager_kv_pool_allocator.allocate_sequence(active_state);
    if (!active_allocation ||
        !kv_pool_allocator.reserve(*active_allocation, prefix_tokens + 4) ||
        !eager_active_allocation ||
        !eager_kv_pool_allocator.reserve(*eager_active_allocation, prefix_tokens + 4)) {
      throw std::runtime_error("paged QSA graph test allocation failed");
    }
    const at::Tensor active_prefix =
        at::randn({prefix_tokens, 2560}, bf16) + 0.5;
    const at::Tensor prefix_positions =
        at::arange(prefix_tokens, i64).repeat({3, 1});
    attention.seed_prefix(active_prefix, prefix_positions, active_state);
    eager_attention.seed_prefix(active_prefix, prefix_positions, active_state);
    qvac_grid::QwenQsaIndexer eager_indexer(
        checkpoint, qvac_grid::QwenModelConfig::from_model_directory(checkpoint.model_directory()), "model.language_model.layers.3.self_attn.indexer.", argv[3],
        device, state_slots, capacity);
    eager_indexer.seed_prefix(active_prefix, prefix_positions, active_state);

    at::Tensor hidden = at::randn({1, 2560}, bf16);
    const at::Tensor active_hidden = at::randn({1, 2560}, bf16) + 1.0;
    const at::Tensor positions = at::full({3, 1}, prefix_tokens, i64);
    at::Tensor state = at::zeros({1}, i32);
    const at::Tensor current_position = at::full({1}, prefix_tokens, i64);
    const at::Tensor padding_location =
        kv_pool->locations_for_positions(state, current_position);
    const at::Tensor active_location =
        kv_pool->locations_for_positions(active_state, current_position);
    // Paged QSA retains only the four pending keys per request.  The graph
    // metadata kernel returns this ring location directly; using the former
    // full-sequence layout here indexed beyond the 17 x 4 pending cache and
    // made the replay check itself trigger a device-side assertion.
    const at::Tensor padding_raw_location =
        at::full({1}, prefix_tokens % 4, i64);
    const at::Tensor active_raw_location =
        at::full({1}, active_state * 4 + prefix_tokens % 4, i64);
    const at::Tensor group_start = at::full({1}, prefix_tokens + 1 - 4, i64);
    const at::Tensor padding_compressed_location = at::floor_divide(
        kv_pool->locations_for_positions(state, group_start), 4);
    const at::Tensor active_compressed_location = at::floor_divide(
        kv_pool->locations_for_positions(active_state, group_start), 4);
    const auto previous_stream =
        c10::cuda::getCurrentCUDAStream(device.index());
    if (cudaStreamSynchronize(previous_stream.stream()) != cudaSuccess) {
      throw std::runtime_error("QSA graph setup synchronization failed");
    }
    const auto stream = c10::cuda::getStreamFromPool(false, device.index());
    c10::cuda::setCurrentCUDAStream(stream);
    // Warm up as production capture does (MultiDeviceCudaGraph::capture):
    // under the graph runner's capture mode, the warm-up takes the graph path
    // the capture records, so its run-time compiled kernels are compiled
    // before capture, never inside it. The caches it writes are restored, so
    // capture sees the empty padding row.
    at::cuda::CUDAGraph graph(true);
    at::Tensor output;
    {
      const qvac_grid::ModelCaptureMode capture_mode;
      const std::vector<at::Tensor> caches = {
          attention.key_cache(), attention.value_cache(),
          attention.graph_indexer_raw_key_cache(),
          attention.graph_indexer_rope_position_cache(),
          attention.graph_indexer_compressed_key_cache()};
      std::vector<at::Tensor> saved;
      for (const at::Tensor &cache : caches)
        saved.push_back(cache.clone());
      (void)attention.forward(hidden, positions, state);
      for (std::size_t i = 0; i < caches.size(); ++i)
        at::Tensor(caches[i]).copy_(saved[i]);
      if (cudaStreamSynchronize(stream.stream()) != cudaSuccess) {
        throw std::runtime_error("QSA graph warm-up synchronization failed");
      }
      graph.capture_begin(at::cuda::graph_pool_handle(),
                          cudaStreamCaptureModeThreadLocal);
      output = attention.forward(hidden, positions, state);
      graph.capture_end();
      if (!graph.has_graph_exec()) graph.instantiate();  // LibTorch 2.14 keep_graph
    }
    // Capture sees the unallocated padding row. Replay must follow the changed
    // GPU state tensor to the active row's distinct physical pages.
    const at::Tensor padding_key_before =
        attention.key_cache().index_select(0, padding_location).clone();
    const at::Tensor active_key_before =
        attention.key_cache().index_select(0, active_location).clone();
    const at::Tensor padding_raw_before =
        attention.graph_indexer_raw_key_cache()
            .index_select(0, padding_raw_location)
            .clone();
    const at::Tensor active_raw_before =
        attention.graph_indexer_raw_key_cache()
            .index_select(0, active_raw_location)
            .clone();
    const at::Tensor padding_rope_before =
        attention.graph_indexer_rope_position_cache()
            .index_select(0, padding_raw_location)
            .clone();
    const at::Tensor active_compressed_before =
        attention.graph_indexer_compressed_key_cache()
            .index_select(0, active_compressed_location)
            .clone();
    const at::Tensor padding_compressed_before =
        attention.graph_indexer_compressed_key_cache()
            .index_select(0, padding_compressed_location)
            .clone();
    state.fill_(active_state);
    hidden.copy_(active_hidden);
    graph.replay();
    if (cudaStreamSynchronize(stream.stream()) != cudaSuccess) {
      throw std::runtime_error("QSA active replay synchronization failed");
    }
    c10::cuda::setCurrentCUDAStream(previous_stream);
    const at::Tensor eager_attention_output = eager_attention.forward(
        active_hidden, positions, at::full({1}, active_state, i32));
    torch::cuda::synchronize(device.index());
    const double decode_graph_output_error =
        (output.to(at::kFloat) - eager_attention_output.to(at::kFloat))
            .abs()
            .max()
            .item<double>();
    const bool decode_graph_selection_exact =
        at::equal(attention.last_selected_tokens(),
                  eager_attention.last_selected_tokens());
    const double decode_graph_compressed_error =
        (attention.graph_indexer_compressed_key_cache()
             .index_select(0, active_compressed_location)
             .to(at::kFloat) -
         eager_attention.graph_indexer_compressed_key_cache()
             .index_select(0, active_compressed_location)
             .to(at::kFloat))
            .abs()
            .max()
            .item<double>();

    const std::int64_t valid =
        attention.graph_valid_counts().item<std::int32_t>();
    const at::Tensor selected = attention.last_selected_tokens()
                                    .select(0, 0)
                                    .narrow(0, 0, valid)
                                    .to(at::kLong);
    const at::Tensor selected_locations =
        kv_pool->locations_for_positions(active_state, selected);
    const at::Tensor expected =
        attention.key_cache().index_select(0, selected_locations).unsqueeze(1);
    const at::Tensor packed = attention.graph_packed_key().narrow(0, 0, valid);
    const at::Tensor absolute_error =
        (packed.to(at::kFloat) - expected.to(at::kFloat)).abs();
    const double key_error = absolute_error.max().item<double>();
    const std::int64_t mismatched_rows =
        (std::get<0>(absolute_error.flatten(1).max(1)) != 0)
            .sum()
            .item<std::int64_t>();
    const double packed_max = packed.to(at::kFloat).abs().max().item<double>();
    const double expected_max =
        expected.to(at::kFloat).abs().max().item<double>();
    const at::Tensor selected_sample = selected.narrow(0, 0, 8).to(at::kCPU);
    const at::Tensor packed_sample =
        packed.narrow(0, 0, 8).select(1, 0).select(1, 0).to(at::kCPU);
    const at::Tensor expected_sample =
        expected.narrow(0, 0, 8).select(1, 0).select(1, 0).to(at::kCPU);
    const std::int64_t cu_end =
        attention.graph_cu_key().index({1}).item<std::int32_t>();
    const bool selected_in_range =
        (selected >= 0).all().item<bool>() &&
        (selected < prefix_tokens + 1).all().item<bool>();
    const bool finite = at::isfinite(output).all().item<bool>();
    const at::Tensor eager_selected = eager_indexer.select_decode(
        active_hidden, positions, at::full({1}, active_state, i32));
    const at::Tensor eager_valid =
        eager_selected.masked_select(eager_selected >= 0);
    const std::int64_t expected_valid =
        std::min<std::int64_t>(512, (prefix_tokens + 1) / 4) * 4 +
        (prefix_tokens + 1) % 4;
    const std::int64_t selection_overlap =
        (selected.unsqueeze(1) == eager_valid.unsqueeze(0))
            .any(1)
            .sum()
            .item<std::int64_t>();
    const bool distinct_pages =
        !torch::equal(padding_location, active_location);
    const bool padding_empty =
        padding_key_before.count_nonzero().item<std::int64_t>() == 0;
    const bool padding_unchanged =
        torch::equal(padding_key_before,
                     attention.key_cache().index_select(0, padding_location));
    const bool active_written =
        !torch::equal(active_key_before,
                      attention.key_cache().index_select(0, active_location));
    const bool raw_padding_unchanged =
        torch::equal(padding_raw_before,
                     attention.graph_indexer_raw_key_cache().index_select(
                         0, padding_raw_location));
    const bool raw_active_written = !torch::equal(
        active_raw_before, attention.graph_indexer_raw_key_cache().index_select(
                               0, active_raw_location));
    const bool rope_padding_unchanged =
        torch::equal(padding_rope_before,
                     attention.graph_indexer_rope_position_cache().index_select(
                         0, padding_raw_location));
    const bool rope_active_written =
        torch::equal(attention.graph_indexer_rope_position_cache().index_select(
                         0, active_raw_location),
                     positions.transpose(0, 1));
    const bool compressed_padding_unchanged = torch::equal(
        padding_compressed_before,
        attention.graph_indexer_compressed_key_cache().index_select(
            0, padding_compressed_location));
    const bool compressed_active_written = !torch::equal(
        active_compressed_before,
        attention.graph_indexer_compressed_key_cache().index_select(
            0, active_compressed_location));

    double multi_step_decode_graph_output_error = decode_graph_output_error;
    double multi_step_decode_graph_compressed_error =
        decode_graph_compressed_error;
    bool multi_step_decode_graph_selection_exact = decode_graph_selection_exact;
    for (std::int64_t step = 1; step < 4; ++step) {
      const at::Tensor step_hidden = at::randn({1, 2560}, bf16) + 1.0;
      const at::Tensor step_positions =
          at::full({3, 1}, prefix_tokens + step, i64);
      c10::cuda::setCurrentCUDAStream(stream);
      hidden.copy_(step_hidden);
      positions.copy_(step_positions);
      graph.replay();
      if (cudaStreamSynchronize(stream.stream()) != cudaSuccess) {
        throw std::runtime_error(
            "QSA multi-step graph replay synchronization failed");
      }
      c10::cuda::setCurrentCUDAStream(previous_stream);
      const at::Tensor step_eager_output = eager_attention.forward(
          step_hidden, step_positions, at::full({1}, active_state, i32));
      torch::cuda::synchronize(device.index());
      multi_step_decode_graph_output_error =
          std::max(multi_step_decode_graph_output_error,
                   (output.to(at::kFloat) - step_eager_output.to(at::kFloat))
                       .abs()
                       .max()
                       .item<double>());
      multi_step_decode_graph_selection_exact =
          multi_step_decode_graph_selection_exact &&
          at::equal(attention.last_selected_tokens(),
                    eager_attention.last_selected_tokens());
      const at::Tensor step_group_start =
          at::full({1}, prefix_tokens + step + 1 - 4, i64);
      const at::Tensor step_compressed_location = at::floor_divide(
          kv_pool->locations_for_positions(active_state, step_group_start), 4);
      multi_step_decode_graph_compressed_error =
          std::max(multi_step_decode_graph_compressed_error,
                   (attention.graph_indexer_compressed_key_cache()
                        .index_select(0, step_compressed_location)
                        .to(at::kFloat) -
                    eager_attention.graph_indexer_compressed_key_cache()
                        .index_select(0, step_compressed_location)
                        .to(at::kFloat))
                       .abs()
                       .max()
                       .item<double>());
    }

    // TARGET_VERIFY must match four sequential decode rows when row 2 closes
    // a compression group and row 3 immediately consumes it. This covers the
    // pending-ring wrap at positions [85, 86, 87, 88].
    constexpr std::int64_t verify_prefix_tokens = 85;
    attention.reset_state();
    const at::Tensor verify_prefix =
        at::randn({verify_prefix_tokens, 2560}, bf16) + 0.25;
    const at::Tensor verify_prefix_positions =
        at::arange(verify_prefix_tokens, i64).repeat({3, 1});
    attention.seed_prefix(verify_prefix, verify_prefix_positions, active_state);
    const at::Tensor verify_hidden = at::randn({4, 2560}, bf16) + 0.75;
    const at::Tensor verify_positions =
        at::arange(verify_prefix_tokens, verify_prefix_tokens + 4, i64)
            .repeat({3, 1});
    const at::Tensor verify_request = at::full({1}, active_state, i32);
    qvac_grid::QwenQsaGraphMetadataBuilder verify_builder(kv_pool, device);
    const qvac_grid::QwenQsaDecodeGraphMetadata verify_metadata =
        verify_builder.target_verify(verify_positions, verify_request);
    qvac_grid::MultiDeviceCudaGraph verify_graph({device.index()});
    {
      const qvac_grid::ModelCaptureMode capture_mode;
      verify_graph.capture(
          [&]() {
            return attention.forward(verify_hidden, verify_positions,
                                     verify_metadata.row_request_indices,
                                     &verify_metadata);
          },
          /*warm_up=*/true);
    }
    attention.reset_state();
    attention.seed_prefix(verify_prefix, verify_prefix_positions, active_state);
    verify_graph.replay();
    verify_graph.synchronize();
    const at::Tensor verify_output = verify_graph.output().clone();

    attention.reset_state();
    attention.seed_prefix(verify_prefix, verify_prefix_positions, active_state);
    std::vector<at::Tensor> sequential_rows;
    sequential_rows.reserve(4);
    const at::Tensor sequential_state = at::full({1}, active_state, i32);
    for (std::int64_t row = 0; row < 4; ++row) {
      sequential_rows.push_back(attention.forward(
          verify_hidden.narrow(0, row, 1), verify_positions.narrow(1, row, 1),
          sequential_state));
    }
    const at::Tensor sequential_output = at::cat(sequential_rows, 0);
    const double target_verify_error =
        (verify_output.to(at::kFloat) - sequential_output.to(at::kFloat))
            .abs()
            .max()
            .item<double>();
    const double target_verify_row3_error =
        (verify_output.select(0, 3).to(at::kFloat) -
         sequential_output.select(0, 3).to(at::kFloat))
            .abs()
            .max()
            .item<double>();
    const bool target_verify_matches_sequential = target_verify_error <= 0.125;
    std::cout
        << "component=qsa_attention_graph_pack\n"
        << "active_state=" << active_state << "\n"
        << "distinct_physical_pages=" << (distinct_pages ? "true" : "false")
        << "\n"
        << "padding_row_empty=" << (padding_empty ? "true" : "false") << "\n"
        << "padding_row_unchanged=" << (padding_unchanged ? "true" : "false")
        << "\n"
        << "active_row_written=" << (active_written ? "true" : "false") << "\n"
        << "raw_padding_unchanged="
        << (raw_padding_unchanged ? "true" : "false") << "\n"
        << "raw_active_written=" << (raw_active_written ? "true" : "false")
        << "\n"
        << "rope_padding_unchanged="
        << (rope_padding_unchanged ? "true" : "false") << "\n"
        << "rope_active_written=" << (rope_active_written ? "true" : "false")
        << "\n"
        << "compressed_padding_unchanged="
        << (compressed_padding_unchanged ? "true" : "false") << "\n"
        << "compressed_active_written="
        << (compressed_active_written ? "true" : "false") << "\n"
        << "decode_graph_output_max_abs_error=" << decode_graph_output_error
        << "\n"
        << "decode_graph_selection_exact="
        << (decode_graph_selection_exact ? "true" : "false") << "\n"
        << "decode_graph_compressed_max_abs_error="
        << decode_graph_compressed_error << "\n"
        << "multi_step_decode_graph_output_max_abs_error="
        << multi_step_decode_graph_output_error << "\n"
        << "multi_step_decode_graph_selection_exact="
        << (multi_step_decode_graph_selection_exact ? "true" : "false") << "\n"
        << "multi_step_decode_graph_compressed_max_abs_error="
        << multi_step_decode_graph_compressed_error << "\n"
        << "target_verify_max_abs_error=" << target_verify_error << "\n"
        << "target_verify_row3_max_abs_error=" << target_verify_row3_error
        << "\n"
        << "target_verify_matches_sequential="
        << (target_verify_matches_sequential ? "true" : "false") << "\n"
        << "selection_reference_overlap=" << selection_overlap << "\n"
        << "valid_tokens=" << valid << "\n"
        << "cu_key_end=" << cu_end << "\n"
        << "selected_in_range=" << (selected_in_range ? "true" : "false")
        << "\nkey_max_abs_error=" << key_error
        << "\nmismatched_rows=" << mismatched_rows
        << "\npacked_max_abs=" << packed_max
        << "\nexpected_max_abs=" << expected_max
        << "\nselected_sample=" << selected_sample
        << "\npacked_sample=" << packed_sample
        << "\nexpected_sample=" << expected_sample
        << "\noutput_finite=" << (finite ? "true" : "false") << "\n";
    return distinct_pages && padding_empty && padding_unchanged &&
                   active_written && raw_padding_unchanged &&
                   raw_active_written && rope_padding_unchanged &&
                   rope_active_written && compressed_padding_unchanged &&
                   compressed_active_written &&
                   decode_graph_output_error <= 0.0625 &&
                   decode_graph_selection_exact &&
                   decode_graph_compressed_error <= 0.015625 &&
                   multi_step_decode_graph_output_error <= 0.0625 &&
                   multi_step_decode_graph_selection_exact &&
                   multi_step_decode_graph_compressed_error <= 0.015625 &&
                   target_verify_matches_sequential &&
                   selection_overlap == expected_valid &&
                   valid == expected_valid && eager_valid.numel() == valid &&
                   cu_end == 2051 && selected_in_range && key_error == 0.0 &&
                   finite
               ? 0
               : 3;
  } catch (const std::exception &error) {
    std::cerr << error.what() << "\n";
    return 4;
  }
}
