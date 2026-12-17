#include <ATen/Functions.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <vector>

#include "qvac_grid/model_executor/forward_batch.h"
#include "qvac_grid/utils/host_tensor.h"
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAFunctions.h>
#include <c10/cuda/CUDAStream.h>

namespace {

using qvac_grid::ForwardMode;

bool equals_i64(const at::Tensor &tensor,
                const std::vector<std::int64_t> &expected) {
  if (!tensor.defined() || tensor.scalar_type() != at::kLong ||
      tensor.numel() != static_cast<std::int64_t>(expected.size())) {
    return false;
  }
  const auto cpu = tensor.to(at::kCPU).contiguous();
  const auto *data = cpu.data_ptr<std::int64_t>();
  return std::equal(expected.begin(), expected.end(), data);
}

bool equals_i32(const at::Tensor &tensor,
                const std::vector<std::int32_t> &expected) {
  if (!tensor.defined() || tensor.scalar_type() != at::kInt ||
      tensor.numel() != static_cast<std::int64_t>(expected.size())) {
    return false;
  }
  const auto cpu = tensor.to(at::kCPU).contiguous();
  const auto *data = cpu.data_ptr<std::int32_t>();
  return std::equal(expected.begin(), expected.end(), data);
}

qvac_grid::ScheduleBatch make_extend(ForwardMode mode) {
  qvac_grid::ScheduleBatch batch;
  batch.forward_mode = mode;
  batch.num_prefill_reqs = mode == ForwardMode::MIXED ? 1 : 0;
  batch.input_ids = {31, 32, 33, 41, 42};
  batch.req_pool_indices = {7, 8};
  batch.seq_lens = {5, 8};
  batch.out_cache_loc = {100, 101, 102, 200, 201};
  batch.extend_seq_lens = std::vector<std::int32_t>{3, 2};
  batch.extend_prefix_lens = std::vector<std::int32_t>{2, 6};
  batch.extend_num_tokens = 5;
  return batch;
}

} // namespace

int main() {
  try {
    const at::Device device(at::kCUDA, 0);
    // Exercise staging lifetime on a non-default stream. The upload owns
    // its snapshot even when host vectors and pinned allocator blocks are
    // repeatedly reused before the queued copies have completed.
    bool async_metadata_owned = true;
    {
      const auto stream = c10::cuda::getStreamFromPool(false, device.index());
      const c10::cuda::CUDAStreamGuard guard(stream);
      std::vector<at::Tensor> queued;
      std::vector<at::Tensor> queued_i32;
      for (std::int64_t generation = 0; generation < 32; ++generation) {
        std::vector<std::int64_t> values(4096, generation);
        const auto previous = c10::cuda::warning_state().get_sync_debug_mode();
        c10::cuda::warning_state().set_sync_debug_mode(c10::cuda::SyncDebugMode::L_ERROR);
        try {
          queued.push_back(qvac_grid::host_tensor(values, at::kLong, device));
          queued_i32.push_back(qvac_grid::host_tensor(
              std::vector<std::int32_t>{0, static_cast<std::int32_t>(generation)},
              at::kInt, device));
        } catch (...) {
          c10::cuda::warning_state().set_sync_debug_mode(previous);
          throw;
        }
        c10::cuda::warning_state().set_sync_debug_mode(previous);
        std::fill(values.begin(), values.end(), -1);
      }
      for (std::size_t generation = 0; generation < queued.size(); ++generation) {
        async_metadata_owned &= equals_i64(
            queued[generation], std::vector<std::int64_t>(4096, generation));
        async_metadata_owned &= equals_i32(
            queued_i32[generation], {0, static_cast<std::int32_t>(generation)});
      }
      const auto flags = qvac_grid::host_tensor(
          std::vector<bool>{true, false, true}, at::kBool, device).to(at::kCPU);
      async_metadata_owned &= flags.data_ptr<bool>()[0] &&
                              !flags.data_ptr<bool>()[1] && flags.data_ptr<bool>()[2];
      async_metadata_owned &= qvac_grid::host_tensor(
          std::vector<std::int32_t>{}, at::kInt, device).numel() == 0;
      async_metadata_owned &= equals_i32(qvac_grid::host_tensor(
          std::vector<std::int32_t>{4, 7}, at::kInt, at::Device(at::kCPU)), {4, 7});
    }
    const std::array<ForwardMode, 9> modes = {
        ForwardMode::EXTEND,        ForwardMode::DECODE,
        ForwardMode::MIXED,         ForwardMode::IDLE,
        ForwardMode::TARGET_VERIFY, ForwardMode::DRAFT_EXTEND_V2,
        ForwardMode::PREBUILT,      ForwardMode::SPLIT_PREFILL,
        ForwardMode::DLLM_EXTEND,
    };
    const std::array<std::string_view, 9> expected_names = {
        "EXTEND",   "DECODE",        "MIXED",
        "IDLE",     "TARGET_VERIFY", "DRAFT_EXTEND_V2",
        "PREBUILT", "SPLIT_PREFILL", "DLLM_EXTEND",
    };
    bool numeric_values = true;
    bool names = true;
    for (std::size_t index = 0; index < modes.size(); ++index) {
      numeric_values &= static_cast<std::int32_t>(modes[index]) ==
                        static_cast<std::int32_t>(index + 1);
      names &= qvac_grid::to_string(modes[index]) == expected_names[index];
    }

    const std::array<bool, 9> extend_expected = {
        true, false, true, false, true, false, false, true, true};
    const std::array<bool, 9> context_expected = {
        true, false, true, false, false, false, false, false, false};
    const std::array<bool, 9> extend_or_draft_expected = {
        true, false, true, false, false, false, false, true, false};
    const std::array<bool, 9> cuda_graph_expected = {
        false, true, false, true, true, false, false, false, true};
    const std::array<bool, 9> extend_no_spec_expected = {
        true, false, true, false, false, false, false, true, true};
    bool predicate_parity = true;
    for (std::size_t index = 0; index < modes.size(); ++index) {
      const auto mode = modes[index];
      predicate_parity &=
          qvac_grid::is_prefill(mode) == extend_expected[index] &&
          qvac_grid::is_extend(mode) == extend_expected[index] &&
          qvac_grid::is_prefill(mode, true) ==
              (extend_expected[index] ||
               mode == ForwardMode::DRAFT_EXTEND_V2) &&
          qvac_grid::is_extend(mode, true) ==
              (extend_expected[index] ||
               mode == ForwardMode::DRAFT_EXTEND_V2) &&
          qvac_grid::is_context_parallel_extend(mode) == context_expected[index] &&
          qvac_grid::is_context_parallel_extend(mode, true) ==
              (context_expected[index] ||
               mode == ForwardMode::DRAFT_EXTEND_V2) &&
          qvac_grid::is_extend_or_draft_extend_or_mixed(mode) ==
              extend_or_draft_expected[index] &&
          qvac_grid::is_extend_or_draft_extend_or_mixed(mode, true) ==
              (extend_or_draft_expected[index] ||
               mode == ForwardMode::DRAFT_EXTEND_V2) &&
          qvac_grid::is_cuda_graph(mode) == cuda_graph_expected[index] &&
          qvac_grid::is_cpu_graph(mode) == (mode == ForwardMode::DECODE) &&
          qvac_grid::is_decode(mode) == (mode == ForwardMode::DECODE) &&
          qvac_grid::is_mixed(mode) == (mode == ForwardMode::MIXED) &&
          qvac_grid::is_idle(mode) == (mode == ForwardMode::IDLE) &&
          qvac_grid::is_decode_or_idle(mode) ==
              (mode == ForwardMode::DECODE || mode == ForwardMode::IDLE) &&
          qvac_grid::is_target_verify(mode) == (mode == ForwardMode::TARGET_VERIFY) &&
          qvac_grid::is_draft_extend_v2(mode) ==
              (mode == ForwardMode::DRAFT_EXTEND_V2) &&
          qvac_grid::is_split_prefill(mode) == (mode == ForwardMode::SPLIT_PREFILL) &&
          qvac_grid::is_prebuilt(mode) == (mode == ForwardMode::PREBUILT) &&
          qvac_grid::is_dllm_extend(mode) == (mode == ForwardMode::DLLM_EXTEND) &&
          qvac_grid::is_extend_without_speculative(mode) ==
              extend_no_spec_expected[index];
    }
    predicate_parity &=
        qvac_grid::is_extend(ForwardMode::DRAFT_EXTEND_V2, true) &&
        qvac_grid::is_prefill(ForwardMode::DRAFT_EXTEND_V2, true) &&
        qvac_grid::is_context_parallel_extend(ForwardMode::DRAFT_EXTEND_V2, true) &&
        qvac_grid::is_extend_or_draft_extend_or_mixed(ForwardMode::DRAFT_EXTEND_V2,
                                                true) &&
        qvac_grid::is_decode(ForwardMode::DECODE) &&
        qvac_grid::is_mixed(ForwardMode::MIXED) && qvac_grid::is_idle(ForwardMode::IDLE) &&
        qvac_grid::is_decode_or_idle(ForwardMode::DECODE) &&
        qvac_grid::is_decode_or_idle(ForwardMode::IDLE) &&
        qvac_grid::is_target_verify(ForwardMode::TARGET_VERIFY) &&
        qvac_grid::is_draft_extend_v2(ForwardMode::DRAFT_EXTEND_V2) &&
        qvac_grid::is_split_prefill(ForwardMode::SPLIT_PREFILL) &&
        qvac_grid::is_prebuilt(ForwardMode::PREBUILT) &&
        qvac_grid::is_dllm_extend(ForwardMode::DLLM_EXTEND);

    const bool capture_hidden_parity =
        !qvac_grid::need_capture(qvac_grid::CaptureHiddenMode::NULL_MODE) &&
        qvac_grid::need_capture(qvac_grid::CaptureHiddenMode::LAST) &&
        qvac_grid::is_last(qvac_grid::CaptureHiddenMode::LAST) &&
        qvac_grid::is_full(qvac_grid::CaptureHiddenMode::FULL) &&
        static_cast<std::int32_t>(qvac_grid::CaptureHiddenMode::NULL_MODE) == 0 &&
        static_cast<std::int32_t>(qvac_grid::CaptureHiddenMode::LAST) == 1 &&
        static_cast<std::int32_t>(qvac_grid::CaptureHiddenMode::FULL) == 2;

    qvac_grid::ScheduleBatch decode;
    decode.forward_mode = ForwardMode::DECODE;
    decode.input_ids = {10, 20, 30};
    decode.req_pool_indices = {0, 1, 2};
    decode.seq_lens = {1, 5, 0};
    decode.out_cache_loc = {50, 60, 70};
    decode.orig_seq_lens = std::vector<std::int32_t>{1, 5, 0};
    decode.out_cache_loc_virtual = std::vector<std::int64_t>{500, 600, 700};
    decode.mamba_track_indices = std::vector<std::int64_t>{2, 4, 6};
    decode.mamba_track_mask = std::vector<bool>{true, false, true};
    decode.mamba_track_seqlens = std::vector<std::int64_t>{1, 5, 0};
    decode.mamba_cow_src_indices = std::vector<std::int64_t>{11};
    decode.mamba_cow_dst_indices = std::vector<std::int64_t>{12};
    decode.mamba_clear_indices = std::vector<std::int64_t>{13};
    decode.encoder_lens = std::vector<std::int64_t>{1, 2, 3};
    decode.encoder_out_cache_loc = std::vector<std::int64_t>{8, 9};
    decode.global_num_tokens = std::vector<std::int64_t>{3, 4};
    decode.global_num_tokens_for_logprob = std::vector<std::int64_t>{2, 3};
    decode.global_num_token_non_padded = 7;
    decode.num_token_non_padded = 3;
    decode.return_logprob = true;
    decode.can_run_decode_cuda_graph = true;
    decode.decode_cuda_graph_token_width = 1;
    decode.decode_cuda_graph_bucket_size = 4;
    decode.decode_cuda_graph_generation = 9;
    decode.decode_cuda_graph_captured = true;
    decode.capture_hidden_mode = qvac_grid::CaptureHiddenMode::LAST;
    decode.input_embeds =
        std::make_shared<at::Tensor>(at::ones({3, 4}, at::TensorOptions().dtype(at::kFloat)));

    auto decode_forward = qvac_grid::ForwardBatch::init_new(decode, device);
    const bool decode_positions =
        equals_i64(decode_forward.positions, {0, 4, 0}) &&
        decode_forward.batch_size == 3 && decode_forward.seq_lens_sum == 6;
    const bool optional_metadata =
        equals_i32(decode_forward.orig_seq_lens, {1, 5, 0}) &&
        equals_i64(decode_forward.out_cache_loc_virtual, {500, 600, 700}) &&
        equals_i64(decode_forward.mamba_track_indices, {2, 4, 6}) &&
        decode_forward.mamba_track_mask.scalar_type() == at::kBool &&
        equals_i64(decode_forward.global_num_tokens_gpu, {3, 4}) &&
        decode_forward.global_num_token_non_padded.item<std::int32_t>() == 7 &&
        decode_forward.num_token_non_padded.item<std::int32_t>() == 3 &&
        decode_forward.return_logprob &&
        decode_forward.can_run_decode_cuda_graph &&
        decode_forward.decode_cuda_graph_token_width == 1 &&
        decode_forward.decode_cuda_graph_bucket_size == 4 &&
        decode_forward.decode_cuda_graph_generation == 9 &&
        decode_forward.decode_cuda_graph_captured &&
        decode_forward.capture_hidden_mode == qvac_grid::CaptureHiddenMode::LAST;

    auto extend = make_extend(ForwardMode::EXTEND);
    auto extend_forward = qvac_grid::ForwardBatch::init_new(extend, device);
    const bool extend_positions =
        equals_i64(extend_forward.positions, {2, 3, 4, 6, 7}) &&
        equals_i32(extend_forward.extend_start_loc, {0, 3}) &&
        equals_i32(extend_forward.extend_seq_lens, {3, 2}) &&
        equals_i32(extend_forward.extend_prefix_lens, {2, 6}) &&
        extend_forward.extend_num_tokens == 5 &&
        extend_forward.num_prefill_reqs == 2;

    qvac_grid::ScheduleBatch ragged;
    ragged.forward_mode = ForwardMode::EXTEND;
    ragged.req_pool_indices = {1, 2, 3, 4};
    ragged.seq_lens = {1, 64, 128, 192};
    ragged.extend_seq_lens = std::vector<std::int32_t>{1, 63, 64, 65};
    ragged.extend_prefix_lens = std::vector<std::int32_t>{0, 1, 64, 127};
    ragged.extend_num_tokens = 193;
    std::vector<std::int64_t> ragged_positions;
    for (std::size_t row = 0; row < ragged.extend_seq_lens->size(); ++row) {
      for (std::int32_t token = 0; token < (*ragged.extend_seq_lens)[row];
           ++token) {
        ragged.input_ids.push_back(
            static_cast<std::int64_t>(ragged.input_ids.size() + 1));
        ragged.out_cache_loc.push_back(
            static_cast<std::int64_t>(ragged.out_cache_loc.size() + 1000));
        ragged_positions.push_back((*ragged.extend_prefix_lens)[row] + token);
      }
    }
    const auto ragged_forward = qvac_grid::ForwardBatch::init_new(ragged, device);
    const bool ragged_positions_and_boundaries =
        ragged_forward.batch_size == 4 &&
        ragged_forward.num_prefill_reqs == 4 &&
        equals_i32(ragged_forward.extend_start_loc, {0, 1, 64, 128}) &&
        equals_i32(ragged_forward.extend_cu_seqlens, {0, 1, 64, 128, 193}) &&
        equals_i32(ragged_forward.extend_seq_lens, {1, 63, 64, 65}) &&
        equals_i64(ragged_forward.positions, ragged_positions);

    bool every_mode_constructed = true;
    for (const auto mode : {ForwardMode::MIXED, ForwardMode::DRAFT_EXTEND_V2,
                            ForwardMode::PREBUILT, ForwardMode::SPLIT_PREFILL,
                            ForwardMode::DLLM_EXTEND}) {
      auto batch = make_extend(mode);
      if (mode == ForwardMode::DLLM_EXTEND) {
        batch.positions = std::vector<std::int64_t>{20, 21, 22, 30, 31};
      }
      const auto forward = qvac_grid::ForwardBatch::init_new(batch, device);
      every_mode_constructed &=
          forward.forward_mode == mode && forward.positions.numel() == 5 &&
          (mode != ForwardMode::MIXED || forward.num_prefill_reqs == 1) &&
          forward.all_tensors_on_device();
    }

    qvac_grid::ScheduleBatch verify;
    verify.forward_mode = ForwardMode::TARGET_VERIFY;
    verify.input_ids = {1, 2, 3, 4};
    verify.req_pool_indices = {0, 1};
    verify.seq_lens = {12, 22};
    verify.out_cache_loc = {30, 31, 40, 41};
    verify.positions = std::vector<std::int64_t>{10, 11, 20, 21};
    const auto verify_forward = qvac_grid::ForwardBatch::init_new(verify, device);
    every_mode_constructed &=
        equals_i64(verify_forward.positions, {10, 11, 20, 21});

    qvac_grid::ScheduleBatch idle;
    idle.forward_mode = ForwardMode::IDLE;
    const auto idle_forward = qvac_grid::ForwardBatch::init_new(idle, device);
    const bool idle_metadata = idle_forward.batch_size == 0 &&
                               idle_forward.positions.numel() == 0 &&
                               idle_forward.all_tensors_on_device();

    const bool all_gpu_resident = decode_forward.all_tensors_on_device() &&
                                  extend_forward.all_tensors_on_device() &&
                                  ragged_forward.all_tensors_on_device() &&
                                  decode_forward.input_ids.is_cuda() &&
                                  extend_forward.extend_seq_lens.is_cuda();

    const bool initially_needs_metadata =
        decode_forward.needs_forward_metadata_init();
    decode_forward.mark_forward_metadata_ready();
    const bool fixed_plan_skips = !decode_forward.needs_forward_metadata_init();
    decode_forward.mark_forward_metadata_ready(true);
    decode_forward.batch_size += 1;
    const bool stale_plan_replans =
        decode_forward.needs_forward_metadata_init();
    const bool metadata_state =
        initially_needs_metadata && fixed_plan_skips && stale_plan_replans;

    extend.input_ids[0] = 999;
    const bool snapshot_owned =
        extend_forward.input_ids[0].item<std::int64_t>() == 31;

    bool invalid_rejected = false;
    try {
      auto invalid = make_extend(ForwardMode::EXTEND);
      invalid.extend_num_tokens = 4;
      (void)qvac_grid::ForwardBatch::init_new(invalid, device);
    } catch (const std::invalid_argument &) {
      invalid_rejected = true;
    }
    try {
      qvac_grid::ScheduleBatch invalid_empty_decode;
      invalid_empty_decode.forward_mode = ForwardMode::DECODE;
      (void)qvac_grid::ForwardBatch::init_new(invalid_empty_decode, device);
      invalid_rejected = false;
    } catch (const std::invalid_argument &) {
    }

    std::cout << "component=forward_batch\n"
              << "async_metadata_owned=" << (async_metadata_owned ? "true" : "false") << "\n"
              << "mode_count=" << modes.size()
              << "\nnumeric_values=" << (numeric_values ? "true" : "false")
              << "\nnames=" << (names ? "true" : "false")
              << "\npredicate_parity=" << (predicate_parity ? "true" : "false")
              << "\ncapture_hidden_parity="
              << (capture_hidden_parity ? "true" : "false")
              << "\ndecode_positions=" << (decode_positions ? "true" : "false")
              << "\nextend_positions=" << (extend_positions ? "true" : "false")
              << "\nragged_positions_and_boundaries="
              << (ragged_positions_and_boundaries ? "true" : "false")
              << "\nevery_mode_constructed="
              << (every_mode_constructed ? "true" : "false")
              << "\noptional_metadata="
              << (optional_metadata ? "true" : "false")
              << "\nidle_metadata=" << (idle_metadata ? "true" : "false")
              << "\nall_gpu_resident=" << (all_gpu_resident ? "true" : "false")
              << "\nmetadata_state=" << (metadata_state ? "true" : "false")
              << "\nsnapshot_owned=" << (snapshot_owned ? "true" : "false")
              << "\ninvalid_rejected=" << (invalid_rejected ? "true" : "false")
              << '\n';

    return async_metadata_owned && numeric_values && names && predicate_parity &&
                   capture_hidden_parity && decode_positions &&
                   extend_positions && ragged_positions_and_boundaries &&
                   every_mode_constructed && optional_metadata &&
                   idle_metadata && all_gpu_resident && metadata_state &&
                   snapshot_owned && invalid_rejected
               ? 0
               : 3;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 4;
  }
}
