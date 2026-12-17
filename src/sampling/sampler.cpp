#include "qvac_grid/kernels/batch_invariant_ops.h"
#include "qvac_grid/sampling/sampler.h"
#include "qvac_grid/sampling/argmax.h"
#include "qvac_grid/sampling/renorm.h"
#include "qvac_grid/kernels/cuda_kernel_capabilities.h"
#include "qvac_grid/model_executor/runtime_options.h"
#include "qvac_grid/utils/confidential_compute.h"
#include "qvac_grid/managers/async_d2h_copy_worker.h"
#include "qvac_grid/sampling/grammar_accept.h"

#include "qvac_grid/sampling/torch_sampling.h"

#include "qvac_grid/kernels/triton_specialization.h"
#include "qvac_grid/kernels/tvm_ffi_call.h"

#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/CUDAGeneratorImpl.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>
#include <tvm/ffi/optional.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace qvac_grid {
namespace {

constexpr std::int64_t kTopKAll = std::int64_t{1} << 30;  // sampling_params TOP_K_ALL

// is_all_greedy: top_k <= 1 after normalization turned "all" (-1) into
// TOP_K_ALL.
bool row_greedy(const ResolvedSamplingParameters& p) { return p.top_k == 1; }

std::int64_t top_k_of(const ResolvedSamplingParameters& p) {
  return p.top_k <= 0 ? kTopKAll : p.top_k;
}

}  // namespace

SamplingBackend resolve_sampling_backend(std::string_view flag,
                                         bool enable_deterministic_inference) {
  if (!flag.empty() && flag != "flashinfer" && flag != "pytorch")
    throw std::invalid_argument("--sampling-backend " + std::string(flag) +
                                " is not supported (flashinfer, pytorch)");
  // Deterministic inference samples with pytorch whatever the flag says.
  if (enable_deterministic_inference || flag == "pytorch") return SamplingBackend::kPyTorch;
  return SamplingBackend::kFlashInfer;
}

Sampler::Sampler(const PackageKernels& kernels, const at::Device& device, std::uint64_t seed,
                 SamplingBackend backend, std::function<void(at::Tensor&)> sync_token_ids)
    : kernels_(kernels),
      device_(device),
      backend_(backend),
      sync_token_ids_(std::move(sync_token_ids)),
      generator_(at::cuda::detail::createCUDAGenerator(device.index())),
      speculative_topk_(kernels),
      copy_stream_(c10::cuda::getStreamFromPool(false, device.index())) {
  generator_.set_current_seed(seed);
}

Sampler::~Sampler() {
  try { copy_stream_.synchronize(); } catch (...) {}
}

std::pair<std::uint64_t, std::uint64_t> Sampler::next_seed_and_offset(std::uint64_t increment) {
  // FlashInfer 0.7.4 reserves the current range; older recipes draw from
  // the post-increment offset. The package declares this Python-wrapper
  // contract alongside its compiled sampling recipe.
  auto* impl = at::check_generator<at::CUDAGeneratorImpl>(generator_);
  std::lock_guard<std::mutex> lock(impl->mutex_);
  const auto& selectors = kernels_.manifest().flashinfer_module("sampling").selectors;
  const auto policy = selectors.find("rng_offset");
  if (policy != selectors.end() && policy->second != "pre_increment" &&
      policy->second != "post_increment")
    throw std::runtime_error("sampling recipe has an unsupported rng_offset policy");
  const std::uint64_t offset = impl->philox_offset_per_thread();
  const std::uint64_t next = offset + (increment + 3) / 4 * 4;
  impl->set_philox_offset_per_thread(next);
  return {impl->current_seed(), policy != selectors.end() && policy->second == "pre_increment"
                                   ? offset : next};
}

std::unique_ptr<Sampler::Pending> Sampler::launch(
    at::Tensor& logits, const SamplingBatchInfo& info,
    at::Tensor reusable_host_ids, at::cuda::CUDAEvent* reusable_ready,
    AsyncD2HCopyWorker* async_d2h) {
  const std::int64_t batch = logits.size(0);
  const std::int64_t vocab = logits.size(1);
  if (info.size() != batch)
    throw std::invalid_argument("sampling batch does not match the logits batch");

  // 1. Penalties, the grammar vocabulary mask, logit_bias.
  info.apply_logits_bias(logits, kernels_);

  at::Tensor token_ids;
  at::Tensor logprobs;
  const bool want_logprobs = std::any_of(info.params.begin(), info.params.end(),
                                         [](const auto* p) { return p->return_logprobs; });
  if (info.is_all_greedy) {
    token_ids = sampling_argmax(kernels_, logits);
    if (want_logprobs)
      logprobs = batch_invariant::log_softmax(logits, -1, &kernels_).clamp_(std::numeric_limits<float>::lowest());
  } else {
    logits.div_(info.temperatures);
    // Deterministic inference derives the returned logprobs from
    // log_softmax, the kernel prefill rescoring uses, not log(softmax(x)).
    const bool seeded = info.sampling_seed.defined();
    if (want_logprobs && seeded)
      logprobs = batch_invariant::log_softmax(logits, -1, &kernels_).clamp_(std::numeric_limits<float>::lowest());
    at::Tensor probs = at::softmax(logits, -1);
    if (want_logprobs && !seeded)
      logprobs = at::log(probs).clamp_(std::numeric_limits<float>::lowest());
    if (!info.need_top_k_sampling && !info.need_top_p_sampling &&
        !info.need_min_p_sampling) {
      if (seeded) {
        // sampling_from_probs_torch with a seed.
        token_ids = multinomial_with_seed(at::log(probs), info.sampling_seed, info.positions)
                        .view(-1);
      } else {
        // SGLANG_OPT_USE_GUMBEL_SAMPLE: argmax(probs / Exp(1)).
        at::Tensor q = at::empty_like(probs);
        q.exponential_(1.0, generator_);
        q.clamp_min_(std::numeric_limits<float>::min());
        token_ids = (probs / q).argmax(-1);
      }
    } else if (backend_ == SamplingBackend::kPyTorch) {
      token_ids = sample_top_k_top_p_min_p_torch(probs, info);
    } else {
      if (seeded)
        throw std::logic_error("Sampling seed is not supported for flashinfer backend");
      const at::Tensor& k_arr = info.top_ks;
      const at::Tensor& p_arr = info.top_ps;
      at::Tensor samples = at::empty({batch}, logits.options().dtype(at::kInt));
      at::Tensor valid = at::empty({batch}, logits.options().dtype(at::kBool));
      const tvm::ffi::Optional<tvm::ffi::Tensor> none;
      if (!info.need_min_p_sampling) {
        const auto [seed, offset] = next_seed_and_offset(static_cast<std::uint64_t>(batch) * 32);
        tvm_ffi_call(kernels_.tvm_function("sampling", "top_k_top_p_sampling_from_probs"),
                     device_, probs.contiguous(), samples, valid, none, OwnedTensor{k_arr}, 0.0,
                     OwnedTensor{p_arr}, 0.0, /*deterministic=*/true, none,
                     static_cast<std::int64_t>(seed), none, static_cast<std::int64_t>(offset));
      } else {
        const bool deterministic = sampling_renorm_deterministic(
            sync_token_ids_ ? 2 : 1, deterministic_inference());
        // Preserve the original nucleus before applying top-k.
        auto p_renorm = sampling_top_p_renorm(kernels_, probs, p_arr, deterministic);
        auto k_renorm = sampling_top_k_renorm(kernels_, p_renorm, k_arr, deterministic);
        const auto [seed, offset] = next_seed_and_offset(static_cast<std::uint64_t>(batch));
        tvm_ffi_call(kernels_.tvm_function("sampling", "min_p_sampling_from_probs"), device_,
                     k_renorm, samples, valid, none, OwnedTensor{info.min_ps}, 0.0,
                     /*deterministic=*/true, none, static_cast<std::int64_t>(seed), none,
                     static_cast<std::int64_t>(offset));
      }
      token_ids = samples.to(at::kLong);
    }
  }
  // Logprobs of the sampled tokens, then the TP token sync: with a grammar,
  // ranks agree on the smallest token of each row (a rank-divergent token
  // would desynchronize them).
  at::Tensor chosen_logprobs;
  if (want_logprobs) chosen_logprobs = logprobs.gather(1, token_ids.view({batch, 1}));
  if (sync_token_ids_ && std::any_of(info.grammars.begin(), info.grammars.end(),
                                     [](const TokenConstraint* g) { return g != nullptr; })) {
    token_ids = token_ids.contiguous();
    sync_token_ids_(token_ids);
  }
  auto pending = std::make_unique<Pending>();
  pending->token_ids = token_ids;
  // (host destination, device source) of each result readback.
  std::vector<std::pair<at::Tensor, at::Tensor>> copies;
  const bool pin = is_pin_memory_available(device_);
  auto host_copy = [&copies, pin](at::Tensor& host, const at::Tensor& device_tensor) {
    host = at::empty(device_tensor.sizes(),
                     device_tensor.options().device(at::kCPU).pinned_memory(pin));
    copies.emplace_back(host, device_tensor);
  };
  if (reusable_host_ids.defined()) {
    // The owner allocates it pinned when is_pin_memory_available (pageable
    // under Confidential Computing), so Tensor::is_pinned() is not checked.
    if (!reusable_host_ids.device().is_cpu() ||
        reusable_host_ids.scalar_type() != at::kLong ||
        reusable_host_ids.sizes() != token_ids.sizes()) {
      throw std::invalid_argument(
          "reusable sampler token output must be CPU int64 with the token shape");
    }
    pending->host_ids = std::move(reusable_host_ids);
    copies.emplace_back(pending->host_ids, token_ids);
  } else {
    host_copy(pending->host_ids, token_ids);
  }
  std::int64_t max_top = 0;
  for (std::size_t row = 0; row < info.params.size(); ++row) {
    const auto& p = *info.params[row];
    pending->return_logprobs.push_back(p.return_logprobs);
    pending->top_logprobs.push_back(p.return_logprobs ? p.top_logprobs : 0);
    pending->constraints.push_back(info.grammars[row]);
    if (p.return_logprobs) max_top = std::max<std::int64_t>(max_top, p.top_logprobs);
  }
  at::Tensor top_values, top_indices;
  if (max_top > 0) {
    auto top = logprobs.topk(max_top, -1);
    top_values = std::get<0>(top);
    top_indices = std::get<1>(top);
  }
  if (want_logprobs) {
    host_copy(pending->host_logprobs, chosen_logprobs);
    if (max_top > 0) {
      host_copy(pending->host_top_values, top_values);
      host_copy(pending->host_top_indices, top_indices);
    }
  }
  if (async_d2h != nullptr) {
    // The async D2H worker waits for this stream's work, then copies on its
    // own stream.
    pending->copy_done = async_d2h->submit([copies = std::move(copies)]() mutable {
      for (auto& [host, device_tensor] : copies) host.copy_(device_tensor, /*non_blocking=*/true);
    });
    return pending;
  }
  // Sampling and top-k stay on the producer; host readbacks are a leaf
  // dependency of that producer only.
  pending->produced.record(at::cuda::getCurrentCUDAStream(device_.index()));
  pending->produced.block(copy_stream_);
  c10::cuda::CUDAStreamGuard copy_guard(copy_stream_);
  for (auto& [host, device_tensor] : copies) {
    c10::cuda::CUDACachingAllocator::recordStream(
        device_tensor.storage().data_ptr(), copy_stream_);
    host.copy_(device_tensor, /*non_blocking=*/true);
  }
  pending->ready_event = reusable_ready == nullptr ? &pending->ready : reusable_ready;
  pending->ready_event->record(at::cuda::getCurrentCUDAStream(device_.index()));
  return pending;
}

at::Tensor Sampler::multinomial_with_seed(const at::Tensor& logprobs, const at::Tensor& seeds,
                                          const at::Tensor& positions) const {
  const std::int64_t rows = logprobs.size(0);
  const std::int64_t columns = logprobs.size(1);
  if (seeds.size(0) != rows || positions.size(0) != rows)
    throw std::invalid_argument("multinomial_with_seed needs one seed and position per row");
  // murmur_hash32(seed, positions, arange(m)): the Triton kernel,
  // BLOCK_SIZE 1024, grid (n, cdiv(m, 1024)), Triton's default launch.
  constexpr std::int64_t kBlock = 1024;
  const at::Tensor columns_index =
      at::arange(columns, logprobs.options().dtype(at::kLong));
  at::Tensor hashed = at::empty({rows, columns}, logprobs.options().dtype(at::kUInt32));
  TritonLaunchArgs args;
  args.pointer(seeds).pointer(positions).pointer(columns_index).pointer(hashed)
      .integer(rows).integer(columns).constexpr_int(kBlock);
  kernels_.launch_triton(
      "murmur_hash32_kernel", args,
      "{'num_warps': 4, 'num_stages': 3, 'debug': False, 'instrumentation_mode': ''}",
      {static_cast<std::uint32_t>(rows),
       static_cast<std::uint32_t>((columns + kBlock - 1) / kBlock), 1},
      reinterpret_cast<CUstream>(at::cuda::getCurrentCUDAStream(device_.index()).stream()));
  // The rest of the torch.compile'd function, as Inductor computes it in
  // float64: x = hash * (1 / uint32 max), then -log(-log(x)) with both ends
  // clamped (the upper end at the hash spacing), plus the logprobs, and the
  // first index of each row's maximum.
  at::Tensor noise =
      hashed.to(at::kDouble).mul_(1.0 / static_cast<double>(std::numeric_limits<std::uint32_t>::max()));
  noise.log_().clamp_(std::numeric_limits<double>::lowest(), -std::ldexp(1.0, -32)).neg_();
  noise.log_().neg_();
  noise.add_(logprobs.to(at::kDouble));
  return noise.argmax(1, /*keepdim=*/true);
}

at::Tensor Sampler::sample_top_k_top_p_min_p_torch(const at::Tensor& probs,
                                                   const SamplingBatchInfo& info) {
  const bool seeded = info.sampling_seed.defined();
  auto [probs_sort, probs_idx] = torch_sampling_weights(
      probs, info.top_ks, info.top_ps, info.min_ps,
      info.need_min_p_sampling, seeded, info.max_top_k);
  const at::Tensor sampled =
      seeded ? multinomial_with_seed(probs_sort.to(at::kDouble).log_(), info.sampling_seed,
                                     info.positions)
             : at::multinomial(probs_sort, 1, /*replacement=*/false, generator_);
  return probs_idx.to(at::kInt).gather(1, sampled).view(-1).to(at::kLong);
}

std::vector<SampledToken> Sampler::collect(Pending& pending) {
  if (pending.copy_done) {
    pending.copy_done->synchronize();
  } else {
    if (pending.ready_event == nullptr)
      throw std::logic_error("sampler result has no completion event");
    pending.ready_event->synchronize();
  }
  const std::size_t batch = pending.return_logprobs.size();
  std::vector<SampledToken> out(batch);
  const auto* ids = pending.host_ids.data_ptr<std::int64_t>();
  for (std::size_t row = 0; row < batch; ++row) {
    auto& result = out[row];
    result.token_id = static_cast<std::uint32_t>(ids[row]);
    if (pending.return_logprobs[row]) {
      const auto row_index = static_cast<std::int64_t>(row);
      result.logprob = pending.host_logprobs[row_index][0].item<float>();
      for (std::int64_t i = 0; i < pending.top_logprobs[row]; ++i)
        result.top_logprobs.emplace_back(
            static_cast<std::uint32_t>(pending.host_top_indices[row_index][i].item<std::int64_t>()),
            pending.host_top_values[row_index][i].item<float>());
    }
    if (auto* constraint = pending.constraints[row])
      if (!constraint->terminated())
        result.grammar_error = accept_grammar_token(*constraint, result.token_id);
  }
  return out;
}

at::Tensor Sampler::speculative_plain_target_probs(
    const at::Tensor& logits, const at::Tensor& temperatures,
    std::int64_t draft_tokens) {
  TORCH_CHECK(logits.dim() == 2 && logits.size(0) > 0 && logits.size(1) > 0 &&
      draft_tokens > 0 && logits.size(0) % draft_tokens == 0 &&
      temperatures.numel() == logits.size(0) / draft_tokens &&
      logits.device() == device_ && temperatures.device() == device_ && device_.is_cuda(),
      "plain speculative probabilities require device-local logits and one temperature per request");
  const c10::cuda::CUDAGuard guard(device_);
  const auto bs = logits.size(0) / draft_tokens;
  auto row_temperatures = temperatures.reshape({bs}).to(at::kFloat)
      .repeat_interleave(draft_tokens, 0).contiguous();
  auto input = logits.to(at::kFloat).contiguous();
  auto output = at::empty_like(input);
  if (!softmax_workspace_.defined())
    softmax_workspace_ = at::empty({1024 * 1024}, input.options().dtype(at::kByte));
  tvm_ffi_call(kernels_.tvm_function("sampling", "softmax"), device_,
      softmax_workspace_, input, output, OwnedTensor{row_temperatures}, 0.0,
      cuda_arch_supports_pdl(device_.index()));
  return output.view({bs, draft_tokens, logits.size(1)});
}

at::Tensor Sampler::build_speculative_verify_target_probs(
    const at::Tensor& logits, const SpeculativeVerifySamplingInfo& info,
    std::int64_t draft_tokens) {
  TORCH_CHECK(logits.dim() == 2 && logits.size(0) > 0 && logits.size(1) > 0 &&
      draft_tokens > 0 && logits.size(0) % draft_tokens == 0 &&
      logits.device() == device_ && info.temperatures.device() == device_ &&
      info.temperatures.numel() == logits.size(0) / draft_tokens,
      "speculative verify probabilities require device-local logits and per-request temperatures");
  const c10::cuda::CUDAGuard guard(device_);
  const auto bs = logits.size(0) / draft_tokens, vocab = logits.size(1);
  auto temperatures = info.temperatures.reshape({bs, 1}).repeat_interleave(draft_tokens, 0);
  const bool deterministic = sampling_renorm_deterministic(
      sync_token_ids_ ? 2 : 1, deterministic_inference());
  auto repeat = [&](const at::Tensor& values) {
    TORCH_CHECK(values.defined() && values.device() == device_ && values.numel() == bs,
        "speculative verify filtering requires one device-local parameter per request");
    return values.reshape({bs}).repeat_interleave(draft_tokens, 0);
  };
  if (info.use_sparse_topk && info.need_top_k) {
    auto ks = repeat(info.top_ks).to(at::kLong).clamp_(1, vocab);
    auto k = info.max_top_k ? *info.max_top_k : ks.max().item<std::int64_t>();
    k = std::clamp<std::int64_t>(k, 1, vocab);
    if (k < vocab) {
      auto [selected, ids] = speculative_topk_(logits, k);
      auto scaled = selected / temperatures;
      if (!info.uniform_top_k_value || *info.uniform_top_k_value != k) {
        auto ranks = at::arange(k, ks.options()).unsqueeze(0);
        scaled = scaled.masked_fill(ranks >= ks.unsqueeze(1), -INFINITY);
      }
      auto probs = at::softmax(scaled, -1);
      if (info.need_top_p) {
        auto ps = repeat(info.top_ps);
        auto full = logits / temperatures;
        at::Tensor adjusted;
        if (!info.has_sampling_seed) {
          adjusted = kernels_.inductor_operation("speculative_retained_mass",
              {scaled, full, ps.unsqueeze(1)}).squeeze(-1);
        } else {
          auto mass = at::exp(at::logsumexp(scaled, {-1}) - at::logsumexp(full, {-1}));
          adjusted = at::clamp_max(ps / mass, 1.0);
        }
        probs = sampling_top_p_renorm(kernels_, probs, adjusted, deterministic);
      }
      return at::zeros(logits.sizes(), probs.options()).scatter_(1, ids, probs)
          .view({bs, draft_tokens, vocab}).contiguous();
    }
  }
  auto probs = at::softmax(logits / temperatures, -1);
  // Joint dense filtering is top-p then top-k.
  if (info.need_top_p)
    probs = sampling_top_p_renorm(kernels_, probs, repeat(info.top_ps), deterministic);
  if (info.need_top_k)
    probs = sampling_top_k_renorm(kernels_, probs, repeat(info.top_ks), deterministic);
  return probs.view({bs, draft_tokens, vocab}).contiguous();
}

at::Tensor Sampler::speculative_target_probs(
    const at::Tensor& logits, const std::vector<const ResolvedSamplingParameters*>& rows,
    std::int64_t draft_tokens) {
  const auto batch = static_cast<std::int64_t>(rows.size());
  if (logits.size(0) != batch * draft_tokens)
    throw std::invalid_argument("verify logits do not match the batch and draft tokens");
  std::vector<float> temperatures, top_ps;
  std::vector<std::int32_t> top_ks;
  bool need_top_k = false, need_top_p = false;
  for (const auto* p : rows) {
    const bool greedy = row_greedy(*p);
    const std::int64_t k = greedy ? 1 : top_k_of(*p);
    for (std::int64_t t = 0; t < draft_tokens; ++t) {
      temperatures.push_back(greedy ? 1.0F : p->temperature);
      top_ks.push_back(static_cast<std::int32_t>(k));
      top_ps.push_back(p->top_p);
    }
    need_top_k |= k != kTopKAll;
    need_top_p |= p->top_p != 1.0F;
  }
  const std::int64_t n = batch * draft_tokens;
  const std::int64_t vocab = logits.size(1);
  at::Tensor probs = at::softmax(
      logits / at::tensor(temperatures, at::kFloat).to(device_).view({n, 1}), -1);
  const bool deterministic = sampling_renorm_deterministic(
      sync_token_ids_ ? 2 : 1, deterministic_inference());
  // Truncate the original distribution by top-p before applying top-k.
  if (need_top_p)
    probs = sampling_top_p_renorm(kernels_, probs,
        at::tensor(top_ps, at::kFloat).to(device_), deterministic);
  if (need_top_k)
    probs = sampling_top_k_renorm(kernels_, probs,
        at::tensor(top_ks, at::kInt).to(device_), deterministic);
  return probs.view({batch, draft_tokens, vocab});
}

std::pair<at::Tensor, at::Tensor> Sampler::speculative_verify_coins(
    const at::Tensor& seeds, const at::Tensor& seq_lens, std::int64_t rows,
    std::int64_t draft_tokens) {
  if (!seeds.defined()) return {uniform({rows, draft_tokens}), uniform({rows})};
  if (rows <= 0 || draft_tokens <= 0 || seeds.dim() != 1 || seq_lens.dim() != 1 ||
      seeds.size(0) != rows || seq_lens.size(0) != rows)
    throw std::invalid_argument("verify coins need one seed and sequence length per request");
  const auto columns = draft_tokens + 1;
  const auto indices = at::arange(columns, seeds.options().dtype(at::kLong));
  const auto positions = seq_lens.to(at::kUInt64);
  auto hashed = at::empty({rows, columns}, seeds.options().dtype(at::kUInt32));
  constexpr std::int64_t kBlock = 1024;
  TritonLaunchArgs args;
  args.pointer(seeds).pointer(positions).pointer(indices).pointer(hashed)
      .integer(rows).integer(columns).constexpr_int(kBlock);
  kernels_.launch_triton(
      "murmur_hash32_kernel", args,
      "{'num_warps': 4, 'num_stages': 3, 'debug': False, 'instrumentation_mode': ''}",
      {static_cast<std::uint32_t>(rows),
       static_cast<std::uint32_t>((columns + kBlock - 1) / kBlock), 1},
      reinterpret_cast<CUstream>(at::cuda::getCurrentCUDAStream(device_.index()).stream()));
  // Keep the float64 division, float32 cast, and half-open clamp.
  const auto uniforms = hashed.to(at::kDouble).div_(
      static_cast<double>(std::numeric_limits<std::uint32_t>::max())).to(at::kFloat);
  auto coins = uniforms.narrow(1, 0, draft_tokens).clamp_max(1.0 - std::ldexp(1.0, -24)).contiguous();
  auto final_coins = uniforms.select(1, draft_tokens).clamp_max(1.0 - std::ldexp(1.0, -24)).contiguous();
  return {coins, final_coins};
}

at::Tensor Sampler::uniform(at::IntArrayRef sizes) {
  return at::empty(sizes, at::TensorOptions().device(device_).dtype(at::kFloat))
      .uniform_(0.0, 1.0, generator_);
}

}  // namespace qvac_grid
