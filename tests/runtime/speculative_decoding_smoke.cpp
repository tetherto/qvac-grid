#include "qvac_grid/scheduler/scheduler.h"
#include "qvac_grid/model_executor/speculative_decoding.h"
#include "qvac_grid/speculative/speculative_model.h"

#include <iostream>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace {

void require(bool condition, const char *message) {
  if (!condition)
    throw std::runtime_error(message);
}

} // namespace

int main() {
  try {
    // Adjacent request views must retain the packed allocation, while
    // reordered/gapped/noncontiguous or independently allocated rows must not
    // accidentally expose another request's state.
    const auto packed = at::arange(36, at::kFloat).view({12, 3});
    const std::vector<at::Tensor> adjacent = {
        packed.narrow(0, 2, 3), packed.narrow(0, 5, 4)};
    const auto borrowed = qvac_grid::pack_speculative_prefill_rows(adjacent);
    require(borrowed.data_ptr() == adjacent.front().data_ptr() &&
                at::equal(borrowed, packed.narrow(0, 2, 7)),
            "adjacent prefill slices were copied or misaligned");
    for (const auto &slices : std::vector<std::vector<at::Tensor>>{
             {packed.narrow(0, 1, 2), packed.narrow(0, 5, 2)},
             {packed.narrow(0, 5, 2), packed.narrow(0, 1, 2)},
             {packed.narrow(0, 1, 2).clone(), packed.narrow(0, 3, 2).clone()},
             {packed.transpose(0, 1).narrow(0, 0, 1),
              packed.transpose(0, 1).narrow(0, 1, 2)}}) {
      const auto joined = qvac_grid::pack_speculative_prefill_rows(slices);
      require(at::equal(joined, at::cat(slices, 0)) &&
                  joined.data_ptr() != slices.front().data_ptr(),
              "nonadjacent prefill rows exposed unrelated storage");
    }
    static_assert(std::is_abstract_v<qvac_grid::SpeculativeDraftModel>);
    require(qvac_grid::speculative_algorithm_name(qvac_grid::SpeculativeAlgorithm::EAGLE) ==
                    "EAGLE" &&
                qvac_grid::speculative_algorithm_name(
                    qvac_grid::SpeculativeAlgorithm::DSPARK) == "DSPARK" &&
                qvac_grid::speculative_algorithm_name(
                    qvac_grid::SpeculativeAlgorithm::NONE) == "NONE",
            "generic speculative algorithm registry failed");

    const std::vector<std::uint32_t> draft{10, 11, 12};

    const auto full = qvac_grid::resolve_greedy_speculation(
        draft, std::vector<std::uint32_t>{10, 11, 12, 13}, 8);
    require(
        full.emitted_tokens == std::vector<std::uint32_t>({10, 11, 12, 13}) &&
            full.accepted_draft_tokens == 3 && full.committed_input_tokens == 4,
        "full acceptance failed");
    const auto gpu_full = qvac_grid::finalize_greedy_speculation(
        std::vector<std::uint32_t>{10, 11, 12, 13}, 3, 8);
    require(gpu_full.emitted_tokens == full.emitted_tokens &&
                gpu_full.accepted_draft_tokens == full.accepted_draft_tokens &&
                gpu_full.committed_input_tokens == full.committed_input_tokens,
            "GPU full-acceptance finalization failed");

    const auto partial = qvac_grid::resolve_greedy_speculation(
        draft, std::vector<std::uint32_t>{10, 99, 12, 13}, 8);
    require(partial.emitted_tokens == std::vector<std::uint32_t>({10, 99}) &&
                partial.accepted_draft_tokens == 1 &&
                partial.committed_input_tokens == 2,
            "partial rejection failed");
    const auto gpu_partial = qvac_grid::finalize_greedy_speculation(
        std::vector<std::uint32_t>{10, 99}, 1, 8);
    require(gpu_partial.emitted_tokens == partial.emitted_tokens &&
                gpu_partial.accepted_draft_tokens ==
                    partial.accepted_draft_tokens &&
                gpu_partial.committed_input_tokens ==
                    partial.committed_input_tokens,
            "GPU partial-acceptance finalization failed");

    const auto zero = qvac_grid::resolve_greedy_speculation(
        draft, std::vector<std::uint32_t>{99, 11, 12, 13}, 8);
    require(zero.emitted_tokens == std::vector<std::uint32_t>({99}) &&
                zero.accepted_draft_tokens == 0 &&
                zero.committed_input_tokens == 1,
            "zero acceptance failed");

    const std::vector<std::int64_t> eos{11, 77};
    const auto stopped = qvac_grid::resolve_greedy_speculation(
        draft, std::vector<std::uint32_t>{10, 11, 12, 13}, 8, eos, false);
    require(stopped.emitted_tokens == std::vector<std::uint32_t>({10, 11}) &&
                stopped.stopped && stopped.committed_input_tokens == 2,
            "EOS truncation failed");

    const auto ignored = qvac_grid::resolve_greedy_speculation(
        draft, std::vector<std::uint32_t>{10, 11, 12, 13}, 3, eos, true);
    require(ignored.emitted_tokens ==
                    std::vector<std::uint32_t>({10, 11, 12}) &&
                !ignored.stopped && ignored.committed_input_tokens == 3,
            "ignore-EOS or length truncation failed");

    const auto fallback = qvac_grid::resolve_speculative_fallback(42, 1, eos, false);
    require(fallback.emitted_tokens == std::vector<std::uint32_t>({42}) &&
                fallback.used_fallback && fallback.committed_input_tokens == 1,
            "ordinary-decode fallback failed");

    bool invalid_rejected = false;
    try {
      (void)qvac_grid::resolve_greedy_speculation(
          draft, std::vector<std::uint32_t>{10, 11}, 8);
    } catch (const std::invalid_argument &) {
      invalid_rejected = true;
    }
    require(invalid_rejected, "invalid target width was accepted");

    qvac_grid::Scheduler scheduler({});
    auto request = std::make_shared<qvac_grid::Req>(
        "speculative-chain", std::vector<qvac_grid::SchedulerTokenId>{1, 2}, 8);
    request->kv.request_slot_reserved = true;
    request->kv.recurrent_slot_reserved = true;
    request->kv.kv_committed_len = 2;
    qvac_grid::ScheduleBatch decode;
    decode.forward_mode = qvac_grid::ForwardMode::DECODE;
    decode.reqs = {request};
    const qvac_grid::SchedulerOutputBatch scheduler_output =
        scheduler.complete_decode(
            decode, {qvac_grid::DecodeResult{.rid = request->rid,
                                       .rng_advance = 4,
                                       .token_ids = {10, 11, 12, 13}}});
    require(request->output_ids ==
                    std::vector<qvac_grid::SchedulerTokenId>({10, 11, 12, 13}) &&
                request->kv.kv_committed_len == 6 &&
                request->sampling_offset == 4 && !request->finished() &&
                scheduler_output.events.size() == 1 &&
                scheduler_output.events.front().token_ids.size() == 4,
            "scheduler did not commit a speculative token chain atomically");

    std::cout << "full_acceptance=true\n"
              << "partial_rejection=true\n"
              << "zero_acceptance=true\n"
              << "eos=true\n"
              << "draft_failure_fallback=true\n";

    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
