#include "qvac_grid/kernels/aot_kernel_package.h"
#include "qvac_grid/layers/moe/marlin_runner.h"
#include "qvac_grid/kernels/grammar_ops.h"
#include "qvac_grid/layers/quantization/fp8.h"
#include "qvac_grid/layers/norm/rms_norm.h"
#include "qvac_grid/models/deepseek_v4/deepseek_aot_ops.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_cache_layout.h"
#include "qvac_grid/model_loader/kernel_manifest.h"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime_api.h>

#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

void require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc != 4) {
      throw std::runtime_error(
          "usage: deepseek_aot_ops_smoke MANIFEST ARTIFACT_DIR DEVICE");
    }
    const char* ptx_jit = std::getenv("CUDA_DISABLE_PTX_JIT");
    require(ptx_jit != nullptr && std::string(ptx_jit) == "1",
            "CUDA_DISABLE_PTX_JIT=1 is required");
    const int device = std::stoi(argv[3]);
    c10::cuda::CUDAGuard guard(device);
    qvac_grid::AotKernelPackage package(
        qvac_grid::KernelManifest::from_file(argv[1]), argv[2]);
    package.preflight("DeepseekV4ForCausalLM", "sm90", 4);
    qvac_grid::DeepseekAotOps ops(package, device);
    // The shared Marlin MoE launchers bound to this package.
    const auto marlin_kernels = qvac_grid::make_marlin_moe_kernels(ops.kernels());

    // Triton emits distinct ABI variants when the top-k width is
    // specialized to one. Alternating widths must never reuse a cubin whose
    // constexpr shape or argument layout belongs to a previous request.
    const auto i32 = at::TensorOptions()
        .device(at::kCUDA, device).dtype(at::kInt);
    const at::Tensor query_starts = at::tensor({0, 128}, i32);
    const at::Tensor seq_lens = at::tensor({128}, i32);
    const at::Tensor gather_lens = at::tensor({0}, i32);
    const at::Tensor bases = at::tensor({0}, i32);
    for (const std::int64_t width : {64, 1, 4096, 64, 1}) {
      const at::Tensor indices = at::zeros({128, width}, i32);
      const at::Tensor active_seq_lens = width == 4096
          ? at::tensor({524288}, i32)
          : seq_lens;
      // Each row's absolute position: the last 128 of the sequence.
      const std::int64_t length = width == 4096 ? 524288 : 128;
      const at::Tensor query_pos = at::arange(length - 128, length, i32);
      const auto [combined, lengths] = ops.combine_topk_swa_indices(
          indices, query_starts, query_pos, active_seq_lens, gather_lens,
          bases, bases, 128);
      const std::int64_t expected_width = width == 4096 ? 4224 : 256;
      require(combined.sizes() == at::IntArrayRef({128, expected_width}) &&
                  lengths.sizes() == at::IntArrayRef({128}),
              "upstream sparse-prefill shape dispatch returned invalid metadata");
      if (width == 4096) {
        require(lengths.min().item<std::int32_t>() == 4223 &&
                    lengths.max().item<std::int32_t>() == 4224,
                "upstream C128 sparse-prefill full-context lengths are invalid");
      }
      const auto status = cudaDeviceSynchronize();
      require(status == cudaSuccess,
              "upstream sparse-prefill shape dispatch failed on the GPU");
    }

    at::manual_seed(23);
    const auto options =
        at::TensorOptions().device(at::kCUDA, device).dtype(at::kBFloat16);
    // The attention prepare and the KV-to-cache store consume slices of fused
    // wqkv_a without materializing them. Check both kernel entry points
    // against contiguous inputs, including partial pages and shuffled stores.
    for (const std::int64_t rows : {3, 64, 257}) {
      const auto qkv = at::randn({rows + 2, 1536}, options).narrow(0, 1, rows);
      const auto q = qkv.narrow(1, 0, 1024);
      const auto kv = qkv.narrow(1, 1024, 512);
      const auto q_weight = at::randn({1024}, options);
      const auto kv_weight = at::randn({512}, options);
      require(!q.is_contiguous() && !kv.is_contiguous(),
              "fused projection test must exercise strided inputs");
      require(at::equal(qvac_grid::rms_norm(ops.kernels(), q, q_weight, 1e-6),
                        qvac_grid::rms_norm(ops.kernels(), q.contiguous(), q_weight, 1e-6)),
              "strided fused-projection RMSNorm changed output values");
      require(at::equal(qvac_grid::rms_norm(ops.kernels(), kv, kv_weight, 1e-6),
                        qvac_grid::rms_norm(ops.kernels(), kv.contiguous(), kv_weight, 1e-6)),
              "strided standalone KV RMSNorm changed output values");
      const auto positions = at::arange(rows, options.dtype(at::kLong));
      const auto locations =
          at::arange(rows, options.dtype(at::kInt)).flip({0}).mul(3);
      const auto freqs = at::randn({rows, 64}, options.dtype(at::kFloat));
      const auto page_bytes = qvac_grid::DeepseekV4CacheLayout::packaged_defaults()
                                  .kv_bytes_per_page_padded;
      auto strided_cache = at::zeros({(rows * 3 + 255) / 256, page_bytes},
                                    options.dtype(at::kByte));
      auto contiguous_cache = at::zeros_like(strided_cache);
      ops.kv_norm_rope_store(kv, kv_weight, freqs, positions, locations,
                            strided_cache, 1e-6);
      ops.kv_norm_rope_store(kv.contiguous(), kv_weight, freqs, positions,
                            locations, contiguous_cache, 1e-6);
      require(at::equal(strided_cache, contiguous_cache),
              "strided fused-projection KV store changed cache bytes");
    }
    // MarkovSampleStep at step temperature 0: the step logits are
    // fp32(base) + fp32(bias) over the bias width (base alone past it) and
    // the token is their argmax.  The SGLang differential
    // (qvac_grid_deepseek_dspark_markov_differential) checks sampled rows.
    {
      const at::Tensor bias = at::randn({3, 3000}, options);
      const at::Tensor base = at::randn({3, 3072}, options);
      const at::Tensor kept = at::empty({3, 3072}, options.dtype(at::kFloat));
      qvac_grid::DeepseekAotOps::MarkovSampleStepArgs args;
      args.base_logits = base;
      args.bias = bias;
      args.temperatures = at::zeros({3}, options.dtype(at::kFloat));
      args.key = 7;
      args.offset = at::zeros({1}, options.dtype(at::kLong));
      args.step = 2;
      args.logits_out = kept;
      const at::Tensor token = ops.markov_sample_step(args);
      at::Tensor expected = base.to(at::kFloat);
      expected.narrow(1, 0, 3000).add_(bias.to(at::kFloat));
      require(at::equal(kept, expected),
              "MarkovSampleStep step logits differ from fp32(base) + fp32(bias)");
      require(at::equal(token, expected.argmax(-1)),
              "MarkovSampleStep greedy rows differ from argmax");
    }
    // Sharded draft step (stacked candidate gather, kept logits on the
    // shard) against the whole-vocabulary step: same tokens for greedy and
    // sampled rows, same kept values. Four simulated ranks of 2500 columns
    // (partial last block), ties planted across shards.
    {
      constexpr std::int64_t world = 4, rows = 5, shard = 2500;
      at::Tensor base = at::randn({rows, world * shard}, options);
      at::Tensor bias = at::randn({rows, world * shard}, options);
      base.select(0, 1).fill_(0);
      bias.select(0, 1).fill_(0);
      base.select(0, 1).select(0, 3 * shard + 7).fill_(4);
      base.select(0, 1).select(0, shard + 11).fill_(4);  // lower id wins
      const at::Tensor temperatures =
          at::tensor({0.0F, 0.0F, 0.7F, 1.3F, 0.0F}, options.dtype(at::kFloat));
      const at::Tensor offset = at::full({1}, 5, options.dtype(at::kLong));
      qvac_grid::DeepseekAotOps::MarkovSampleStepArgs whole;
      whole.base_logits = base;
      whole.bias = bias;
      whole.temperatures = temperatures;
      whole.key = 11;
      whole.offset = offset;
      whole.step = 3;
      whole.logits_out = at::empty({rows, world * shard}, options.dtype(at::kFloat));
      const at::Tensor expected = ops.markov_sample_step(whole);
      require(expected.select(0, 1).item<std::int64_t>() == shard + 11,
              "whole-vocabulary Markov step tie did not take the lowest id");
      std::vector<at::Tensor> partials, kept;
      at::Tensor token;
      for (std::int64_t rank = 0; rank < world; ++rank) {
        const auto local_base = base.narrow(1, rank * shard, shard).contiguous();
        const auto local_bias = bias.narrow(1, rank * shard, shard).contiguous();
        kept.push_back(at::empty({rows, shard}, options.dtype(at::kFloat)));
        if (rank + 1 < world) {
          partials.push_back(ops.markov_sample_partial(
              local_base, local_bias, shard, kept.back(), temperatures, whole.key,
              offset, whole.step, at::kFloat, true, rank * shard, true));
          continue;
        }
        qvac_grid::DeepseekAotOps::MarkovSampleStepArgs sharded = whole;
        sharded.base_logits = local_base;
        sharded.bias = local_bias;
        sharded.vocab_start = rank * shard;
        sharded.logits_out = kept.back();
        sharded.gather_stacked = [&](const at::Tensor& local) {
          auto all = partials;
          all.push_back(local);
          return at::cat(all, 0);
        };
        token = ops.markov_sample_step(sharded);
      }
      require(at::equal(token, expected),
              "sharded Markov step picked different tokens than the whole vocabulary");
      require(at::equal(at::cat(kept, 1), whole.logits_out),
              "sharded Markov step kept different step logits");
    }

    // The xgrammar bitmask kernel is packaged for speculative
    // verification; clear token 42 only in the first row.
    const std::int64_t grammar_vocab = 129280;
    at::Tensor grammar_mask_host = at::full(
        {2, (grammar_vocab + 31) / 32}, -1,
        at::TensorOptions().dtype(at::kInt).device(at::kCPU));
    grammar_mask_host.data_ptr<std::int32_t>()[42 / 32] &=
        ~static_cast<std::int32_t>(1U << (42 % 32));
    at::Tensor grammar_logits = at::ones(
        {2, grammar_vocab}, options);
    qvac_grid::apply_token_bitmask_inplace(grammar_logits,
                              grammar_mask_host.to(grammar_logits.device()), ops.kernels());
    require(at::isinf(grammar_logits.select(0, 0).select(0, 42)).item<bool>() &&
                grammar_logits.select(0, 0).select(0, 43).item<float>() == 1.0F &&
                grammar_logits.select(0, 1).select(0, 42).item<float>() == 1.0F,
            "upstream grammar bitmask AOT variant masked the wrong row");
    at::Tensor grammar_logits_fp32 = at::ones(
        {2, grammar_vocab}, options.dtype(at::kFloat));
    qvac_grid::apply_token_bitmask_inplace(
        grammar_logits_fp32,
        grammar_mask_host.to(grammar_logits_fp32.device()), ops.kernels());
    require(at::isinf(grammar_logits_fp32.select(0, 0).select(0, 42)).item<bool>() &&
                grammar_logits_fp32.select(0, 0).select(0, 43).item<float>() == 1.0F &&
                grammar_logits_fp32.select(0, 1).select(0, 42).item<float>() == 1.0F,
            "upstream FP32 grammar bitmask AOT variant masked the wrong row");

    // SoftmaxTemp is the DSpark Triton kernel, compiled at run time.
    const at::Tensor draft_logits = at::randn(
        {2, 129280}, options.dtype(at::kFloat)).contiguous();
    const at::Tensor temperatures = at::tensor(
        {0.7F, 1.2F}, options.dtype(at::kFloat));
    const at::Tensor greedy_mask = at::ones(
        {2}, options.dtype(at::kInt));
    const at::Tensor target_logits = draft_logits.to(at::kBFloat16);
    const at::Tensor target_probs = ops.dspark_softmax_temp(
        target_logits, temperatures, 1);
    const at::Tensor draft_probs = ops.dspark_softmax_temp(
        draft_logits, temperatures, 1);
    require(at::allclose(
                target_probs,
                at::softmax(target_logits.to(at::kFloat) /
                                temperatures.unsqueeze(1), -1),
                0.0001, 0.000001) &&
            at::allclose(
                draft_probs,
                at::softmax(draft_logits /
                                temperatures.unsqueeze(1), -1),
                0.0001, 0.000001),
            "upstream SoftmaxTemp AOT variant differs from its reference");

    // Deterministic full-accept and zero-accept cases exercise the
    // classic rejection kernel, bonus gather, and selected-state lengths.
    const at::Tensor sampled_candidates = at::tensor(
        {10, 11, 12, 13, 14, 15, 30, 31, 32, 33, 34, 35},
        options.dtype(at::kLong)).view({2, 6}).contiguous();
    const at::Tensor target_winners = at::tensor(
        {11, 12, 13, 14, 15, 20, 99, 31, 32, 33, 34, 35},
        options.dtype(at::kLong)).view({-1, 1});
    const at::Tensor draft_winners = at::tensor(
        {11, 12, 13, 14, 15, 31, 32, 33, 34, 35},
        options.dtype(at::kLong)).view({-1, 1});
    at::Tensor sampled_target_probs = at::zeros(
        {12, 129280}, options.dtype(at::kFloat));
    sampled_target_probs.scatter_(
        1, target_winners,
        at::ones({12, 1}, options.dtype(at::kFloat)));
    at::Tensor sampled_draft_probs = at::zeros(
        {10, 129280}, options.dtype(at::kFloat));
    sampled_draft_probs.scatter_(
        1, draft_winners,
        at::ones({10, 1}, options.dtype(at::kFloat)));
    int synchronized_accept_fields = 0;
    const auto sampled_verify = ops.dspark_verify_sampled_probs(
        sampled_candidates, sampled_target_probs.view({2, 6, 129280}),
        sampled_draft_probs.view({2, 5, 129280}),
        at::tensor({100, 200}, options.dtype(at::kLong)),
        at::full({2, 5}, 0.5, options.dtype(at::kFloat)),
        at::full({2}, 0.5, options.dtype(at::kFloat)),
        [&](at::Tensor&) { ++synchronized_accept_fields; });
    require(synchronized_accept_fields == 3 && at::equal(
                sampled_verify.correct_len.cpu(),
                at::tensor({5, 0}, at::TensorOptions().dtype(at::kInt))) &&
            at::equal(
                sampled_verify.commit_lens.cpu(),
                at::tensor({6, 1}, at::TensorOptions().dtype(at::kInt))) &&
            at::equal(
                sampled_verify.bonus.cpu(),
                at::tensor({20, 99}, at::TensorOptions().dtype(at::kLong))) &&
            sampled_verify.out_tokens[0][0].item<std::int64_t>() == 11 &&
            sampled_verify.out_tokens[1][0].item<std::int64_t>() == 99,
            "upstream sampled DSpark acceptance differs from its reference");

    // The first row would fully accept under sampling but reject under the
    // greedy target logits. The mixed-accept select must choose the greedy
    // result for that row and the sampled result for the second row.
    const at::Tensor mixed_greedy_winners = at::tensor(
        {99, 12, 13, 14, 15, 20, 31, 32, 33, 34, 35, 20},
        options.dtype(at::kLong)).view({-1, 1});
    at::Tensor mixed_target_logits = at::full(
        {12, 129280}, -1000.0, options.dtype(at::kFloat));
    mixed_target_logits.scatter_(
        1, mixed_greedy_winners,
        at::full({12, 1}, 1000.0, options.dtype(at::kFloat)));
    synchronized_accept_fields = 0;
    const auto mixed_verify = ops.dspark_verify_mixed_probs(
        sampled_candidates, mixed_target_logits,
        sampled_target_probs.view({2, 6, 129280}),
        sampled_draft_probs.view({2, 5, 129280}),
        at::tensor({100, 200}, options.dtype(at::kLong)),
        at::tensor({1, 0}, options.dtype(at::kInt)).to(at::kBool),
        at::full({2, 5}, 0.5, options.dtype(at::kFloat)),
        at::full({2}, 0.5, options.dtype(at::kFloat)),
        [&](at::Tensor&) { ++synchronized_accept_fields; });
    require(synchronized_accept_fields == 3 && at::equal(
                mixed_verify.correct_len.cpu(),
                at::tensor({0, 0}, at::TensorOptions().dtype(at::kInt))) &&
            at::equal(
                mixed_verify.commit_lens.cpu(),
                at::tensor({1, 1}, at::TensorOptions().dtype(at::kInt))) &&
            at::equal(
                mixed_verify.bonus.cpu(),
                at::tensor({99, 99}, at::TensorOptions().dtype(at::kLong))) &&
            mixed_verify.out_tokens[0][0].item<std::int64_t>() == 99 &&
            mixed_verify.out_tokens[1][0].item<std::int64_t>() == 99,
            "upstream mixed DSpark selection differs from its reference");

    const at::Tensor expert_rows = at::randn({5, 16, 256}, options);
    const at::Tensor reduced = marlin_kernels.topk_sum(expert_rows);
    require(at::allclose(
                reduced, expert_rows.to(at::kFloat).sum(1).to(at::kBFloat16),
                0.0, 0.0),
            "TVM-FFI topk_sum differs from pinned upstream semantics");

    const at::Tensor activations = at::randn({5, 4096}, options);
    const auto [activation_fp8, activation_scale] =
        qvac_grid::per_token_group_quant_fp8(ops.kernels(), activations, 128);
    require(activation_fp8.sizes() == activations.sizes() &&
                activation_fp8.scalar_type() == at::kFloat8_e4m3fn &&
                activation_scale.sizes() == at::IntArrayRef({5, 32}) &&
                activation_scale.scalar_type() == at::kFloat &&
                activation_scale.stride(0) == 1 &&
                activation_scale.stride(1) == 8,
            "DeepGEMM activation quantizer returned the wrong ABI layout");
    const at::Tensor activation_reference =
        activation_fp8.to(at::kFloat) *
        activation_scale.repeat_interleave(128, 1);
    require(at::allclose(
                activation_reference, activations.to(at::kFloat),
                0.06, 0.06),
            "DeepGEMM activation quantization exceeds FP8 tolerance");

    const at::Tensor gate_up = at::randn({7, 512}, options) * 4.0;
    constexpr double kLimit = 7.0;
    const at::Tensor swiglu = ops.silu_and_mul_clamp(gate_up.contiguous(), kLimit);
    const auto halves = gate_up.to(at::kFloat).chunk(2, 1);
    const at::Tensor swiglu_reference =
        (at::silu(halves[0].clamp_max(kLimit)) *
         halves[1].clamp(-kLimit, kLimit)).to(at::kBFloat16);
    require(at::allclose(swiglu, swiglu_reference, 0.02, 0.02),
            "DeepSeek AOT clamped SwiGLU differs from upstream semantics");

    const at::Tensor hc_residual =
        at::sin(at::arange(3 * 4 * 4096,
                           options.dtype(at::kFloat)) * 0.0001)
            .to(at::kBFloat16)
            .reshape({3, 4, 4096})
            .contiguous();
    const at::Tensor hc_fn =
        (at::cos(at::arange(4 * 4 * 4096,
                            options.dtype(at::kFloat)) * 0.00007) * 0.01)
            .reshape({4, 4 * 4096})
            .contiguous();
    const at::Tensor hc_scale = at::tensor(
        {0.75}, options.dtype(at::kFloat));
    const at::Tensor hc_base = at::tensor(
        {-0.2, -0.1, 0.1, 0.2}, options.dtype(at::kFloat));
    const at::Tensor head =
        ops.hc_head(hc_residual, hc_fn, hc_scale, hc_base, 1e-6, 1e-6);
    const at::Tensor flat = hc_residual.flatten(1).to(at::kFloat);
    const at::Tensor mix = at::matmul(flat, hc_fn.t()) *
        at::rsqrt(flat.square().mean(-1, true) + 1e-6);
    const at::Tensor pre =
        at::sigmoid(mix * hc_scale + hc_base) + 1e-6;
    const at::Tensor head_reference =
        (pre.unsqueeze(-1) * hc_residual.to(at::kFloat))
            .sum(1)
            .to(at::kBFloat16);
    require(at::allclose(head, head_reference, 0.02, 0.02),
            "packaged upstream fused MHC head differs from its reference");

    const at::Tensor verify_lens = at::tensor(
        {6, 4, 2}, options.dtype(at::kLong));
    const at::Tensor compact_candidates = at::tensor(
        {10, 11, 12, 13, 14, 15,
         30, 31, 32, 33,
         50, 51}, options.dtype(at::kLong));
    const at::Tensor desired_predict = at::tensor(
        {11, 12, 13, 14, 15, 20,
         31, 32, 33, 0,
         51, 0}, options.dtype(at::kLong));
    at::Tensor compact_logits = at::full(
        {compact_candidates.numel(), 128}, -10.0, options);
    compact_logits.scatter_(
        1, desired_predict.view({-1, 1}),
        at::full({compact_candidates.numel(), 1}, 10.0, options));
    const auto strided_verify = ops.dspark_verify_greedy_strided(
        compact_candidates, compact_logits,
        at::tensor({100, 200, 300}, options.dtype(at::kLong)),
        verify_lens, 6);
    const at::Tensor correct_cpu = strided_verify.correct_len.cpu();
    const at::Tensor trim_cpu = strided_verify.cap_trim_lens.cpu();
    const at::Tensor commit_cpu = strided_verify.commit_lens.cpu();
    const at::Tensor bonus_cpu = strided_verify.bonus.cpu();
    const bool strided_matches =
        at::equal(
                correct_cpu,
                at::tensor({5, 3, 1}, at::TensorOptions().dtype(at::kInt))) &&
                at::equal(
                    trim_cpu,
                    at::tensor({0, 2, 4},
                               at::TensorOptions().dtype(at::kInt))) &&
                at::equal(
                    commit_cpu,
                    at::tensor({6, 4, 2},
                               at::TensorOptions().dtype(at::kInt))) &&
                at::equal(
                    bonus_cpu,
                    at::tensor({20, 0, 0},
                               at::TensorOptions().dtype(at::kLong)));
    if (!strided_matches) {
      std::cerr << "strided correct=" << correct_cpu
                << " trim=" << trim_cpu
                << " commit=" << commit_cpu
                << " bonus=" << bonus_cpu << '\n';
    }
    require(strided_matches,
            "upstream ragged DSpark verification differs from its reference");

    constexpr std::int64_t kM = 1;
    constexpr std::int64_t kN = 128;
    constexpr std::int64_t kK = 128;
    at::Tensor packed_fp4 = at::full(
        {kN, kK / 2}, 0x22,
        options.dtype(at::kChar));
    at::Tensor qweight =
        packed_fp4.view(at::kInt).transpose(0, 1).contiguous();
    at::Tensor marlin_weight = marlin_kernels.marlin_repack(qweight, kK, kN).unsqueeze(0);
    at::Tensor scale_bytes = at::full(
        {1, kK / 32, kN}, 127,
        options.dtype(at::kByte));
    at::Tensor marlin_scales = scale_bytes.view(at::kFloat8_e8m0fnu);
    at::Tensor empty_bf16 = at::empty({0}, options);
    at::Tensor empty_i32 = at::empty({0}, options.dtype(at::kInt));
    at::Tensor marlin_output = at::empty({kM, kN}, options);
    at::Tensor sorted = at::full({8}, 1, options.dtype(at::kInt));
    sorted.index_put_({0}, 0);
    qvac_grid::MarlinMoeGemmCall marlin{
        .a = at::ones({kM, kK}, options),
        .c = marlin_output,
        .b_q_weight = marlin_weight,
        .b_bias = empty_bf16,
        .b_scales = marlin_scales,
        .global_scale = empty_bf16,
        .b_zeros = empty_bf16,
        .g_idx = empty_i32,
        .perm = empty_i32,
        .workspace = at::zeros({132 * 4}, options.dtype(at::kInt)),
        .sorted_token_ids = sorted,
        .expert_ids = at::zeros({1}, options.dtype(at::kInt)),
        // int32 {padded tokens, inactive prefix blocks}.
        .num_tokens_post_padded = at::tensor({8, 0}, options.dtype(at::kInt)),
        .topk_weights = at::ones({1, 1}, options.dtype(at::kFloat)),
        .a_tmp = empty_bf16,
        .c_tmp = at::empty({kN * 8}, options.dtype(at::kFloat)),
        .moe_block_size = 8,
        .top_k = 1,
        .mul_topk_weights = false,
        .size_m = kM,
        .size_n = kN,
        .size_k = kK,
        .num_groups = kK / 32,
        .group_size = 32,
        .use_atomic_add = false,
        .use_fp32_reduce = true,
    };
    marlin_kernels.marlin_moe_gemm(marlin);
    require(at::allclose(
                marlin_output, at::full_like(marlin_output, 128.0),
                0.0, 0.0),
            "MXFP4 Marlin repack/GEMM differs from the FP4 unit reference");
    require(cudaDeviceSynchronize() == cudaSuccess,
            "DeepSeek executable AOT operator launch failed");
    std::cout << "deepseek_aot_ops_smoke: PASS triton=markov_sample_step,hc_head,"
                 "dspark_strided_verify"
              << " tvm_ffi=topk_sum,activation_fp8,swiglu,marlin_mxfp4\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "deepseek_aot_ops_smoke: FAIL: " << error.what() << '\n';
    return 1;
  }
}
