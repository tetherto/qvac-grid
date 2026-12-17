#include <ATen/Functions.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <torch/cuda.h>

#include "launch_test_ranks.h"
#include "qvac_grid/model_executor/forward_batch.h"
#include "qvac_grid/model_executor/model_runner.h"
#include "qvac_grid/models/qwen4_exp/qwen_executable_model.h"
#include "qvac_grid/models/qwen4_exp/qwen_qsa_attn_backend.h"
#include "qvac_grid/models/qwen4_exp/qwen_package_kernels.h"

namespace {

qvac_grid::ForwardBatch make_extend_batch(
    qvac_grid::ForwardMode mode, const std::vector<std::int64_t>& input_ids,
    const std::vector<std::int64_t>& request_slots,
    const std::vector<std::int32_t>& extend_lens,
    const std::vector<std::int32_t>& prefix_lens, const at::Device& device) {
  if (request_slots.size() != extend_lens.size() ||
      request_slots.size() != prefix_lens.size()) {
    throw std::invalid_argument("invalid model-runner smoke batch");
  }
  qvac_grid::ScheduleBatch batch;
  batch.forward_mode = mode;
  batch.num_prefill_reqs = mode == qvac_grid::ForwardMode::MIXED ? 1 : 0;
  batch.input_ids = input_ids;
  batch.req_pool_indices = request_slots;
  batch.extend_seq_lens = extend_lens;
  batch.extend_prefix_lens = prefix_lens;
  batch.extend_num_tokens = input_ids.size();
  if (mode == qvac_grid::ForwardMode::TARGET_VERIFY) {
    std::vector<std::int64_t> positions;
    positions.reserve(input_ids.size());
    for (std::size_t request = 0; request < request_slots.size(); ++request) {
      for (std::int32_t offset = 0; offset < extend_lens[request]; ++offset) {
        positions.push_back(prefix_lens[request] + offset);
      }
    }
    batch.positions = std::move(positions);
  }
  for (std::size_t request = 0; request < request_slots.size(); ++request) {
    batch.seq_lens.push_back(prefix_lens[request] + extend_lens[request]);
  }
  batch.out_cache_loc.resize(input_ids.size());
  std::iota(batch.out_cache_loc.begin(), batch.out_cache_loc.end(), 0);
  return qvac_grid::ForwardBatch::init_new(batch, device);
}

// A speculative batch carries the input its speculative worker builds (the
// verify or draft input): this rank's positions and request slots.
void attach_speculative_input(qvac_grid::ForwardBatch& batch, int device) {
  auto input = std::make_shared<qvac_grid::QsaMetadataInput>();
  input->draft = batch.forward_mode != qvac_grid::ForwardMode::TARGET_VERIFY;
  input->width = batch.positions.size(0) / batch.batch_size;
  input->positions.push_back(batch.positions.reshape({1, -1}).repeat({3, 1}));
  input->request_indices.push_back(batch.req_pool_indices.to(at::kInt));
  input->devices.push_back(device);
  batch.spec_info = std::move(input);
}

bool valid_logits(const at::Tensor& logits, std::int64_t rows,
                  std::int64_t vocab_size) {
  return logits.defined() && logits.is_cuda() && logits.dim() == 2 &&
         logits.size(0) == rows && logits.size(1) == vocab_size &&
         at::isfinite(logits).all().item<bool>();
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc != 5) {
      std::cerr << "usage: " << argv[0]
                << " MODEL COMMON_OPS QWEN_KERNEL_MANIFEST QSA_SO\n";
      return 2;
    }
    qvac_grid::QwenKernelArtifacts artifacts;
    artifacts.common_ops = argv[2];
    artifacts.qsa_indexer_module = argv[4];
    if (const char* module = std::getenv("QVAC_GRID_FLASH_ATTN_OPS")) {
      artifacts.flash_attention_ops = module;
    }

    constexpr std::int64_t kStateSlots = 8;
    const std::int64_t layer_limit =
        std::getenv("QVAC_GRID_SMOKE_LAYER_LIMIT")
            ? std::stoll(std::getenv("QVAC_GRID_SMOKE_LAYER_LIMIT"))
            : 4;
    // Two TP ranks, one process and CUDA device per rank as the rank
    // workers run them: every rank takes the same steps, rank 0 reports.
    if (!std::getenv("QVAC_GRID_TP_WORLD_SIZE")) {
      if (torch::cuda::device_count() < 2) {
        std::cout << "QVAC_GRID_TEST_SKIPPED: needs two CUDA devices\n";
        return 0;
      }
      return launch_test_ranks(argv);
    }
    const int rank = std::stoi(std::getenv("QVAC_GRID_TP_RANK"));
    const std::vector<int> devices{rank};
    // The layers launch their Triton and CuTe DSL kernels through the
    // Qwen4Exp package named by the manifest, which compiles them at run time.
    (void)qvac_grid::qwen_package_kernels(rank, argv[3]);
    const at::Device device(at::kCUDA, rank);
    const std::unique_ptr<qvac_grid::ModelRunner> runner_owner =
        qvac_grid::make_qwen_model_runner(argv[1], artifacts, devices,
                                          kStateSlots, 2052, layer_limit,
                                          /*max_total_tokens=*/8192,
                                          /*rendezvous=*/nullptr,
                                          /*recurrent_slots=*/kStateSlots - 1,
                                          /*mem_fraction_static=*/0.9,
                                          /*mamba_full_memory_ratio=*/0.9,
                                          /*radix_cache=*/false);
    qvac_grid::ModelRunner &runner = *runner_owner;
    qvac_grid::QwenExecutableModel &model = qvac_grid::qwen_model(runner);
    runner.initialize();
    runner.alloc_memory_pool();
    runner.init_attention_backends();
    runner.init_cuda_graphs();
    const std::int64_t vocab_size = model.config().vocab_size;

    const at::Tensor direct_ids = at::full(
        {3}, 9419, at::TensorOptions().device(device).dtype(at::kLong));
    const at::Tensor direct_positions =
        at::arange(3, at::TensorOptions().device(device).dtype(at::kLong))
            .repeat({3, 1});
    const at::Tensor direct_state =
        at::zeros({1}, at::TensorOptions().device(device).dtype(at::kInt));
    runner.reset_state();
    const at::Tensor direct_logits =
        model.prefill_logits(direct_ids, direct_positions, direct_state);
    const bool independent_state_slot =
        runner.recurrent_state_slot(0) == 1 &&
        runner.mamba_state_capacity() == kStateSlots - 1 &&
        runner.mamba_state_available() == kStateSlots - 2;
    runner.reset_state();
    const bool recurrent_cleanup =
        runner.mamba_state_available() == runner.mamba_state_capacity();
    auto extend = make_extend_batch(qvac_grid::ForwardMode::EXTEND,
                                    {9419, 9419, 9419}, {0}, {3}, {0}, device);
    const auto extend_output = runner.forward(extend);
    const float extend_max_abs_diff =
        (direct_logits.to(at::kFloat) -
         extend_output.logits_output.next_token_logits.to(at::kFloat))
            .abs()
            .max()
            .item<float>();
    const bool extend_parity =
        valid_logits(extend_output.logits_output.next_token_logits, 1,
                     vocab_size) &&
        extend_max_abs_diff <= 0.125F &&
        at::equal(direct_logits.argmax(-1),
                  extend_output.logits_output.next_token_logits.argmax(-1)) &&
        extend_output.state_updated && extend.forward_metadata_ready;

    qvac_grid::ScheduleBatch decode_schedule;
    decode_schedule.forward_mode = qvac_grid::ForwardMode::DECODE;
    decode_schedule.input_ids = {9419};
    decode_schedule.req_pool_indices = {0};
    decode_schedule.seq_lens = {4};
    decode_schedule.out_cache_loc = {3};
    auto decode = qvac_grid::ForwardBatch::init_new(decode_schedule, device);
    const auto decode_output = runner.forward(decode);
    const bool decode_path =
        valid_logits(decode_output.logits_output.next_token_logits, 1,
                     vocab_size) &&
        decode_output.state_updated;
    if (rank == 0) {
      const at::Tensor& logits = decode_output.logits_output.next_token_logits;
      std::cout << "decode_logits_defined=" << (logits.defined() ? 1 : 0);
      if (logits.defined()) {
        std::cout << " shape=" << logits.sizes()
                  << " finite=" << (at::isfinite(logits).all().item<bool>() ? 1 : 0)
                  << " cuda=" << (logits.is_cuda() ? 1 : 0);
      }
      std::cout << " state_updated=" << (decode_output.state_updated ? 1 : 0)
                << "\n";
    }

    runner.reset_state();
    auto mixed = make_extend_batch(qvac_grid::ForwardMode::MIXED, {9419, 9419, 9419},
                                   {1, 2}, {2, 1}, {0, 0}, device);
    const auto mixed_output = runner.forward(mixed);
    runner.copy_recurrent_state(1, 2);
    const bool mixed_path =
        valid_logits(mixed_output.logits_output.next_token_logits, 2,
                     vocab_size) &&
        mixed_output.state_updated;
    if (rank == 0) {
      const at::Tensor& logits = mixed_output.logits_output.next_token_logits;
      std::cout << "mixed_logits_defined=" << (logits.defined() ? 1 : 0);
      if (logits.defined()) {
        std::cout << " shape=" << logits.sizes()
                  << " finite=" << (at::isfinite(logits).all().item<bool>() ? 1 : 0);
      }
      std::cout << " state_updated=" << (mixed_output.state_updated ? 1 : 0)
                << "\n";
    }

    runner.reset_state();
    auto verify_prefix =
        make_extend_batch(qvac_grid::ForwardMode::EXTEND, {9419, 9419, 9419, 9419},
                          {3}, {4}, {0}, device);
    (void)runner.forward(verify_prefix);
    auto verify = make_extend_batch(qvac_grid::ForwardMode::TARGET_VERIFY,
                                    {9419, 9419}, {3}, {2}, {4}, device);
    attach_speculative_input(verify, rank);
    const auto verify_output = runner.forward(verify);
    const bool target_verify_path =
        valid_logits(verify_output.logits_output.next_token_logits, 2,
                     vocab_size) &&
        valid_logits(verify_output.logits_output.input_token_logits, 2,
                     vocab_size);

    runner.reset_state();
    auto draft_prefix =
        make_extend_batch(qvac_grid::ForwardMode::EXTEND, {9419, 9419, 9419, 9419},
                          {4}, {4}, {0}, device);
    (void)runner.forward(draft_prefix);
    auto draft = make_extend_batch(qvac_grid::ForwardMode::DRAFT_EXTEND_V2,
                                   {9419, 9419, 9419}, {4}, {3}, {4}, device);
    attach_speculative_input(draft, rank);
    const auto draft_output = runner.forward(draft);
    const bool draft_extend_path =
        valid_logits(draft_output.logits_output.next_token_logits, 3,
                     vocab_size) &&
        valid_logits(draft_output.logits_output.input_token_logits, 3,
                     vocab_size);

    runner.reset_state();
    auto dllm = make_extend_batch(qvac_grid::ForwardMode::DLLM_EXTEND, {9419, 9419},
                                  {5}, {2}, {0}, device);
    const auto dllm_output = runner.forward(dllm);
    const bool dllm_path = valid_logits(
        dllm_output.logits_output.next_token_logits, 1, vocab_size);

    runner.reset_state();
    auto split = make_extend_batch(qvac_grid::ForwardMode::SPLIT_PREFILL,
                                   {9419, 9419, 9419}, {6}, {3}, {0}, device);
    const auto split_first = runner.forward(split, 2);
    const bool split_first_path =
        !split_first.split_prefill_complete && split.split_index == 2 &&
        split_first.logits_output.hidden_states.defined() &&
        split_first.logits_output.hidden_states.size(0) == 3 &&
        !split_first.logits_output.next_token_logits.defined() &&
        // One continuation per local rank (this process's device).
        split.model_specific_states.size() == runner.devices().size();
    const auto split_final = runner.forward(split, 2);
    const bool split_final_path =
        split_final.split_prefill_complete && split.split_index == 4 &&
        valid_logits(split_final.logits_output.next_token_logits, 1,
                     vocab_size) &&
        split.model_specific_states.empty();

    auto prebuilt = make_extend_batch(qvac_grid::ForwardMode::PREBUILT, {9419}, {7},
                                      {1}, {0}, device);
    const auto prebuilt_output = runner.forward(prebuilt);
    qvac_grid::ScheduleBatch idle_schedule;
    idle_schedule.forward_mode = qvac_grid::ForwardMode::IDLE;
    auto idle = qvac_grid::ForwardBatch::init_new(idle_schedule, device);
    const auto idle_output = runner.forward(idle);
    const bool no_forward_modes =
        prebuilt_output.logits_output.next_token_logits.numel() == 0 &&
        idle_output.logits_output.next_token_logits.numel() == 0 &&
        !prebuilt_output.state_updated && !idle_output.state_updated;

    // An external sequence: the prefix cache owns its KV positions and its
    // recurrent slot, so ModelRunner neither charges nor frees pool pages
    // and gives the slot back without clearing it.
    runner.reset_state();
    const std::int64_t external_pages = runner.kv_available_pages();
    std::vector<std::int32_t> external_locations(64);
    std::iota(external_locations.begin(), external_locations.end(),
              static_cast<std::int32_t>(2 * runner.kv_page_size()));
    runner.begin_external_sequence(1, 3, 0);
    runner.assign_kv_locations(1, 0, external_locations);
    bool external_reservation = runner.reserve_kv_sequence(1, 7);
    runner.truncate_kv_sequence(1, 5);
    external_reservation =
        external_reservation && runner.reserve_kv_sequence(1, 9);
    runner.truncate_kv_sequence(1, 9);
    external_reservation =
        external_reservation &&
        runner.request_token_locations(1).size() == external_locations.size() &&
        runner.reserve_kv_sequence(
            1, static_cast<std::int64_t>(external_locations.size()));
    const at::Tensor external_ids = at::full(
        {64}, 9419, at::TensorOptions().device(device).dtype(at::kLong));
    const at::Tensor external_positions =
        at::arange(64, at::TensorOptions().device(device).dtype(at::kLong))
            .repeat({3, 1});
    const at::Tensor external_state =
        at::ones({1}, at::TensorOptions().device(device).dtype(at::kInt));
    model.advance_prefill(external_ids, external_positions, external_state);
    bool external_sequence_lifecycle =
        external_reservation && runner.recurrent_state_slot(1) == 3 &&
        runner.kv_sequence_length(1) == 64 &&
        runner.kv_available_pages() == external_pages;
    runner.end_kv_sequence(1);
    external_sequence_lifecycle =
        external_sequence_lifecycle && runner.kv_state_slot_cleared(1) &&
        runner.mamba_state_slot_cleared(1) &&
        runner.kv_available_pages() == external_pages &&
        runner.mamba_state_available() == runner.mamba_state_capacity();

    runner.reset_state();
    std::vector<std::int32_t> incremental_locations;
    const std::int64_t initial_pages = runner.kv_available_pages();
    bool incremental_kv =
        runner.begin_kv_sequence(0, 1, &incremental_locations) &&
        runner.begin_kv_sequence(1, 64) &&
        runner.kv_sequence_length(0) == 1 &&
        runner.kv_sequence_length(1) == 64 &&
        runner.kv_available_pages() == initial_pages - 2 &&
        runner.reserve_kv_sequence(0, 65, &incremental_locations) &&
        runner.kv_sequence_length(0) == 65 &&
        incremental_locations.size() == 65 &&
        runner.kv_available_pages() == initial_pages - 3;
    runner.end_kv_sequence(0);
    runner.end_kv_sequence(1);
    incremental_kv =
        incremental_kv && runner.kv_available_pages() == initial_pages &&
        runner.kv_available_tokens() == initial_pages * runner.kv_page_size();

    bool invalid_slot_rejected = false;
    try {
      auto invalid = make_extend_batch(qvac_grid::ForwardMode::EXTEND, {9419},
                                       {kStateSlots}, {1}, {0}, device);
      (void)runner.forward(invalid);
    } catch (const std::out_of_range&) {
      invalid_slot_rejected = true;
    }

    const bool forward_ids =
        runner.forward_pass_id() == 13 && idle_output.forward_pass_id == 12;
    const bool passed =
        extend_parity && decode_path && mixed_path && target_verify_path &&
        draft_extend_path && dllm_path && split_first_path && split_final_path &&
        no_forward_modes && invalid_slot_rejected && independent_state_slot &&
        recurrent_cleanup && external_sequence_lifecycle && incremental_kv &&
        forward_ids;
    // Rank 0 reports; another rank reports only its own failure.
    if (rank == 0 || !passed) {
      std::cout << "component=model_runner\n"
                << "rank=" << rank << '\n'
                << "layers=" << model.layer_count()
                << "\nextend_parity=" << (extend_parity ? "true" : "false")
                << "\nextend_max_abs_diff=" << extend_max_abs_diff
                << "\ndecode_path=" << (decode_path ? "true" : "false")
                << "\nmixed_path=" << (mixed_path ? "true" : "false")
                << "\ntarget_verify_path="
                << (target_verify_path ? "true" : "false")
                << "\ndraft_extend_path="
                << (draft_extend_path ? "true" : "false")
                << "\ndllm_path=" << (dllm_path ? "true" : "false")
                << "\nsplit_first_path=" << (split_first_path ? "true" : "false")
                << "\nsplit_final_path=" << (split_final_path ? "true" : "false")
                << "\nno_forward_modes=" << (no_forward_modes ? "true" : "false")
                << "\ninvalid_slot_rejected="
                << (invalid_slot_rejected ? "true" : "false")
                << "\nindependent_state_slot="
                << (independent_state_slot ? "true" : "false")
                << "\nrecurrent_cleanup="
                << (recurrent_cleanup ? "true" : "false")
                << "\nexternal_sequence_lifecycle="
                << (external_sequence_lifecycle ? "true" : "false")
                << "\nincremental_kv="
                << (incremental_kv ? "true" : "false")
                << "\nforward_ids=" << (forward_ids ? "true" : "false") << '\n';
    }
    return passed ? 0 : 3;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 4;
  }
}
