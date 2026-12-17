#pragma once

#include "qvac_grid/model_loader/generation_config.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/sampling/sampling_backend.h"
#include "qvac_grid/sampling/sampling_batch_info.h"
#include "qvac_grid/sampling/topk.h"

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAEvent.h>

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace qvac_grid {

class AsyncD2HCopyWorker;
class HostCopyDone;

// Inputs of the speculative verify target probabilities. Tensor and metadata
// lifetimes belong to the caller; radix scratch belongs to the sampler. Host
// top-k metadata avoids a device read during capture.
struct SpeculativeVerifySamplingInfo {
  at::Tensor temperatures, top_ks, top_ps;
  bool need_top_k = true, need_top_p = false;
  bool has_sampling_seed = false;
  bool use_sparse_topk = true;
  std::optional<std::int64_t> max_top_k, uniform_top_k_value;
};

struct SampledToken {
  std::uint32_t token_id = 0;
  std::optional<float> logprob;
  std::vector<std::pair<std::uint32_t, float>> top_logprobs;
  // Per-request XGrammar rejection; never discard the other batch rows.
  std::optional<std::string> grammar_error;
};

// The shared Sampler, the logits -> token path:
//  1. SamplingBatchInfo.apply_logits_bias: penalties, the grammar vocab mask,
//     logit_bias;
//  2. all-greedy batch: argmax of the processed logits, logprobs =
//     log_softmax(processed);
//     otherwise: logits /= temperature (greedy rows use 1.0), probs =
//     softmax, then
//     - no top-k/top-p/min-p anywhere: Gumbel argmax(probs / Exp(1)), or
//       with seeds (deterministic inference) multinomial_with_seed;
//     - sampling_backend=flashinfer: no min-p -> FlashInfer
//       top_k_top_p_sampling_from_probs (joint, deterministic); some min-p ->
//       top_p_renorm, top_k_renorm, min_p_sampling_from_probs;
//     - sampling_backend=pytorch: top_k_top_p_min_p_sampling_from_probs_torch
//       (sorted top-k, top-p and min-p masks, then torch.multinomial, or
//       multinomial_with_seed with seeds);
//     logprobs = log(probs) before renormalisation, or under deterministic
//     inference log_softmax of the temperature-scaled logits.
// Renormalization is deterministic for TP>1 and deterministic inference.
// FlashInfer draws and torch's own (exponential_, multinomial) share one
// Philox generator whose offset advances on every call (next_seed_and_offset
// on the global CUDA generator).
// multinomial_with_seed hashes (seed, position, token) with the murmur_hash32
// Triton kernel instead, so its draws do not depend on the batch.
class Sampler final {
 public:
  // sync_token_ids: the MIN all-reduce of a batch's tokens over the TP
  // group, run when the batch has a grammar (empty: a single sampling rank).
  Sampler(const PackageKernels& kernels, const at::Device& device, std::uint64_t seed,
          SamplingBackend backend, std::function<void(at::Tensor&)> sync_token_ids = {});
  ~Sampler();

  // One batch's sampling, enqueued on the current stream without waiting for
  // the GPU (host inputs go through pinned memory); its tokens and logprobs
  // are copied to host memory behind `ready` or the async worker receipt.
  struct Pending {
    at::Tensor token_ids;  // int64 [B] on the device (inputs of the next step)
    at::Tensor host_ids, host_logprobs, host_top_values, host_top_indices;
    std::vector<bool> return_logprobs;
    std::vector<std::int64_t> top_logprobs;
    std::vector<TokenConstraint*> constraints;
    at::cuda::CUDAEvent ready;
    at::cuda::CUDAEvent produced;
    // Points at `ready`, or at a caller-owned event whose lifetime covers
    // collection.  Overlapped model runners use the latter with their
    // double-buffered decode state so the hot path does not create a CUDA
    // event for every token.
    at::cuda::CUDAEvent* ready_event = nullptr;
    // Set instead of ready_event when an AsyncD2HCopyWorker runs the copies
    // (under Confidential Computing).
    std::shared_ptr<HostCopyDone> copy_done;
  };

  // logits: fp32 [B, V], modified in place.
  // reusable_host_ids, when defined, is CPU int64 [B], pinned when
  // is_pin_memory_available(device). reusable_ready
  // has the same lifetime requirement as reusable_host_ids. They let an
  // overlapped runner reuse resources belonging to an in-flight step buffer.
  // async_d2h, when set, issues the host copies from its worker thread.
  [[nodiscard]] std::unique_ptr<Pending> launch(at::Tensor& logits,
                                                const SamplingBatchInfo& info,
                                                at::Tensor reusable_host_ids = at::Tensor(),
                                                at::cuda::CUDAEvent* reusable_ready = nullptr,
                                                AsyncD2HCopyWorker* async_d2h = nullptr);
  // Waits for a launched batch and returns its tokens; grammar constraints
  // accept them here.
  [[nodiscard]] std::vector<SampledToken> collect(Pending& pending);
  [[nodiscard]] std::vector<SampledToken> sample(at::Tensor& logits,
                                                 const SamplingBatchInfo& info) {
    auto pending = launch(logits, info);
    return collect(*pending);
  }

  // EAGLE verify (non-greedy batch): the target distribution of each of the
  // `draft_tokens` verify rows per request, softmax(logits / temperature) then
  // top-k and top-p renormalisation when any request needs them. logits: fp32
  // [B * draft_tokens, V].
  [[nodiscard]] at::Tensor speculative_target_probs(
      const at::Tensor& logits, const std::vector<const ResolvedSamplingParameters*>& rows,
      std::int64_t draft_tokens);
  // FlashInfer's fused temperature softmax for the plain (no top-k/top-p)
  // verify branch.
  // Temperatures have one value per request; output is [B, draft_tokens, V].
  [[nodiscard]] at::Tensor speculative_plain_target_probs(
      const at::Tensor& logits, const at::Tensor& temperatures,
      std::int64_t draft_tokens);
  [[nodiscard]] at::Tensor build_speculative_verify_target_probs(
      const at::Tensor& logits, const SpeculativeVerifySamplingInfo&,
      std::int64_t draft_tokens);
  // torch.rand on the shared generator.
  [[nodiscard]] at::Tensor uniform(at::IntArrayRef sizes);
  // Seeded MurmurHash32(seed, seq_len, column), including the fallback column,
  // or two draws from the shared generator.
  [[nodiscard]] std::pair<at::Tensor, at::Tensor> speculative_verify_coins(
      const at::Tensor& seeds, const at::Tensor& seq_lens, std::int64_t rows,
      std::int64_t draft_tokens);

 private:
  std::pair<std::uint64_t, std::uint64_t> next_seed_and_offset(std::uint64_t increment);
  // multinomial_with_seed: the index of each row's Gumbel-max over logprobs,
  // with the noise hashed from (seed, position, token); i64 [B, 1].
  [[nodiscard]] at::Tensor multinomial_with_seed(const at::Tensor& logprobs,
                                                 const at::Tensor& seeds,
                                                 const at::Tensor& positions) const;
  // top_k_top_p_min_p_sampling_from_probs_torch: i64 [B].
  [[nodiscard]] at::Tensor sample_top_k_top_p_min_p_torch(const at::Tensor& probs,
                                                          const SamplingBatchInfo& info);

  const PackageKernels& kernels_;
  at::Device device_;
  SamplingBackend backend_;
  std::function<void(at::Tensor&)> sync_token_ids_;
  // The default CUDA generator, seeded with --random-seed.
  at::Generator generator_;
  // The FlashInfer softmax workspace, scoped to this sampler.
  at::Tensor softmax_workspace_;
  RadixTopK speculative_topk_;
  // The stream of the result copy to the CPU: a leaf stream, never a
  // dependency of the following forward. Device token publication stays on
  // its producer.
  c10::cuda::CUDAStream copy_stream_;
};

}  // namespace qvac_grid
