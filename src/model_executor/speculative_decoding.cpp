#include "qvac_grid/model_executor/speculative_decoding.h"

#include "qvac_grid/speculative/speculative_aot_ops.h"

#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/kernels/tvm_ffi_call.h"

#include <c10/cuda/CUDAGuard.h>

#include <algorithm>
#include <cstdlib>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

namespace qvac_grid {
namespace {

bool is_stop(std::uint32_t token,
             std::span<const std::int64_t> stop_token_ids) {
  return std::any_of(stop_token_ids.begin(), stop_token_ids.end(),
                     [token](std::int64_t candidate) {
                       return candidate >= 0 &&
                              static_cast<std::uint64_t>(candidate) == token;
                     });
}

void append_bounded(SpeculativeAcceptance &result, std::uint32_t token,
                    std::size_t remaining_generation_tokens,
                    std::span<const std::int64_t> stop_token_ids,
                    bool ignore_eos, std::size_t generated_tokens_before,
                    std::size_t min_new_tokens) {
  if (result.emitted_tokens.size() >= remaining_generation_tokens)
    return;
  result.emitted_tokens.push_back(token);
  if (!ignore_eos &&
      generated_tokens_before + result.emitted_tokens.size() >=
          min_new_tokens &&
      is_stop(token, stop_token_ids))
    result.stopped = true;
}

} // namespace

SpeculativeAotOps::SpeculativeAotOps(const PackageKernels &kernels)
    : kernels_(kernels), verify_tree_greedy_(
          kernels.tvm_function("speculative_tree", "verify_tree_greedy")) {}

EagleCommitOutputs SpeculativeAotOps::prepare_verify_commit_outputs(
    const at::Tensor& predict, const at::Tensor& accept_index,
    const at::Tensor& accept_lens, const at::Tensor& seq_lens,
    std::int64_t draft_width, std::int64_t track_interval) const {
  const auto bs = accept_lens.numel();
  if (predict.dim() != 1 || accept_lens.dim() != 1 || seq_lens.dim() != 1 ||
      accept_index.dim() != 2 || accept_index.size(0) != bs ||
      seq_lens.numel() != bs || draft_width <= 0 ||
      predict.numel() != bs * draft_width || track_interval < 0 ||
      !predict.is_cuda() || accept_index.device() != predict.device() ||
      accept_lens.device() != predict.device() || seq_lens.device() != predict.device() ||
      (predict.scalar_type() != at::kInt && predict.scalar_type() != at::kLong) ||
      (accept_index.scalar_type() != at::kInt && accept_index.scalar_type() != at::kLong) ||
      (accept_lens.scalar_type() != at::kInt && accept_lens.scalar_type() != at::kLong) ||
      (seq_lens.scalar_type() != at::kInt && seq_lens.scalar_type() != at::kLong))
    throw std::invalid_argument("invalid EAGLE commit-output inputs");
  const auto i64 = predict.options().dtype(at::kLong);
  EagleCommitOutputs out;
  out.seq_lens = at::empty({bs}, seq_lens.options().dtype(
      at::promoteTypes(seq_lens.scalar_type(), accept_lens.scalar_type())));
  out.bonus_tokens = at::empty({bs}, i64);
  out.last_steps = at::empty({bs}, i64);
  if (track_interval) out.track_steps = at::empty({bs}, i64);
  out.correct_drafts = at::empty({bs}, accept_lens.options());
  out.select_index = at::empty({bs}, i64);
  out.input_ids = at::empty({predict.numel()}, i64);
  if (!bs) return out;
  c10::cuda::CUDAGuard guard(predict.device());
  TritonLaunchArgs args;
  args.pointer(predict).pointer(accept_index).pointer(accept_lens).pointer(seq_lens)
      .pointer(out.seq_lens).pointer(out.bonus_tokens)
      .integer(bs).integer(predict.numel())
      .constexpr_int(predict.stride(0)).constexpr_int(accept_index.stride(0))
      .constexpr_int(accept_index.stride(1)).constexpr_int(accept_lens.stride(0))
      .constexpr_int(seq_lens.stride(0)).constexpr_int(128)
      .pointer(out.last_steps).pointer(track_interval ? out.track_steps : out.last_steps)
      .pointer(out.correct_drafts).pointer(out.select_index).pointer(out.input_ids)
      .constexpr_int(draft_width).constexpr_int(track_interval);
  kernels_.launch_triton("_verify_commit_outputs_kernel", args,
      "{'debug': False, 'instrumentation_mode': ''}",
      {static_cast<std::uint32_t>((std::max(bs, predict.numel()) + 127) / 128), 1, 1},
      reinterpret_cast<CUstream>(c10::cuda::getCurrentCUDAStream(predict.device().index()).stream()));
  return out;
}

void SpeculativeAotOps::verify_tree_greedy(
    at::Tensor &predicts, at::Tensor &accept_index,
    at::Tensor &accept_token_num, const at::Tensor &candidates,
    const at::Tensor &retrieve_index, const at::Tensor &retrieve_next_token,
    const at::Tensor &retrieve_next_sibling,
    const at::Tensor &target_predict) const {
  // Arguments in the verify_tree_greedy kernel's order.
  c10::cuda::CUDAGuard device_guard(candidates.device());
  tvm_ffi_call(verify_tree_greedy_, candidates.device(), predicts, accept_index,
               accept_token_num, candidates, retrieve_index,
               retrieve_next_token, retrieve_next_sibling, target_predict);
}

void SpeculativeAotOps::sample_target_only(
    at::Tensor &predicts, at::Tensor &accept_index, at::Tensor &accept_token_num,
    const at::Tensor &candidates, const at::Tensor &retrieve_index,
    const at::Tensor &retrieve_next_token, const at::Tensor &retrieve_next_sibling,
    const at::Tensor &coins, const at::Tensor &final_coins,
    const at::Tensor &target_probs) const {
  const auto vec = std::gcd(std::int64_t{4}, target_probs.size(-1));
  const auto module = "speculative_sampling_" + std::to_string(vec) + "_True";
  c10::cuda::CUDAGuard guard(candidates.device());
  tvm_ffi_call(kernels_.tvm_function(module, "sample"), candidates.device(),
               predicts, accept_index, accept_token_num, candidates, retrieve_index,
               retrieve_next_token, retrieve_next_sibling, coins, final_coins,
               target_probs, at::zeros_like(target_probs), 1.0, 1.0);
}

SpeculativeAcceptance
resolve_greedy_speculation(std::span<const std::uint32_t> draft_tokens,
                           std::span<const std::uint32_t> target_tokens,
                           std::size_t remaining_generation_tokens,
                           std::span<const std::int64_t> stop_token_ids,
                           bool ignore_eos, std::size_t generated_tokens_before,
                           std::size_t min_new_tokens) {
  if (target_tokens.size() != draft_tokens.size() + 1) {
    throw std::invalid_argument(
        "speculative verification requires one target bonus token");
  }
  SpeculativeAcceptance result;
  if (remaining_generation_tokens == 0)
    return result;

  std::size_t accepted = 0;
  while (accepted < draft_tokens.size() &&
         draft_tokens[accepted] == target_tokens[accepted]) {
    append_bounded(result, draft_tokens[accepted], remaining_generation_tokens,
                   stop_token_ids, ignore_eos, generated_tokens_before,
                   min_new_tokens);
    if (result.stopped ||
        result.emitted_tokens.size() == remaining_generation_tokens) {
      result.accepted_draft_tokens = accepted + 1;
      result.committed_input_tokens = result.emitted_tokens.size();
      return result;
    }
    ++accepted;
  }
  result.accepted_draft_tokens = accepted;
  append_bounded(result, target_tokens[accepted], remaining_generation_tokens,
                 stop_token_ids, ignore_eos, generated_tokens_before,
                 min_new_tokens);
  // The old bonus token plus every accepted draft token are the target-model
  // inputs corresponding to the emitted sequence.  This is also the exact
  // number by which target and draft committed lengths advance.
  result.committed_input_tokens = result.emitted_tokens.size();
  return result;
}

SpeculativeAcceptance finalize_greedy_speculation(
    std::span<const std::uint32_t> verified_tokens,
    std::size_t accepted_draft_tokens, std::size_t remaining_generation_tokens,
    std::span<const std::int64_t> stop_token_ids, bool ignore_eos,
    std::size_t generated_tokens_before, std::size_t min_new_tokens) {
  if (verified_tokens.size() != accepted_draft_tokens + 1) {
    throw std::invalid_argument(
        "GPU speculative result must contain accepted drafts plus one target "
        "token");
  }
  SpeculativeAcceptance result;
  for (std::uint32_t token : verified_tokens) {
    append_bounded(result, token, remaining_generation_tokens, stop_token_ids,
                   ignore_eos, generated_tokens_before, min_new_tokens);
    if (result.stopped ||
        result.emitted_tokens.size() == remaining_generation_tokens)
      break;
  }
  result.accepted_draft_tokens =
      std::min(accepted_draft_tokens, result.emitted_tokens.size());
  result.committed_input_tokens = result.emitted_tokens.size();
  return result;
}

SpeculativeAcceptance resolve_speculative_fallback(
    std::uint32_t target_token, std::size_t remaining_generation_tokens,
    std::span<const std::int64_t> stop_token_ids, bool ignore_eos,
    std::size_t generated_tokens_before, std::size_t min_new_tokens) {
  SpeculativeAcceptance result;
  result.used_fallback = true;
  append_bounded(result, target_token, remaining_generation_tokens,
                 stop_token_ids, ignore_eos, generated_tokens_before,
                 min_new_tokens);
  result.committed_input_tokens = result.emitted_tokens.size();
  return result;
}

} // namespace qvac_grid
