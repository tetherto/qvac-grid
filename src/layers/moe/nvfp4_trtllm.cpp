#include "qvac_grid/layers/moe/quant_methods.h"
#include "qvac_grid/layers/moe/trtllm_moe_common.h"
#include "qvac_grid/kernels/tvm_ffi_call.h"

#include <ATen/DLConvertor.h>
#include <tvm/ffi/container/array.h>

#include <algorithm>
#include <array>
#include <stdexcept>
#include <vector>

namespace qvac_grid {
namespace {
// trtllm_shuffle_row_indices; the block scales also need 128-row tiles.
at::Tensor row_indices(int64_t rows, bool gated, const at::Device& device) {
  if (rows % 128)
    throw std::invalid_argument("TRT-LLM NVFP4 block scales require rows divisible by 128");
  return trtllm_shuffle_row_indices(rows, gated, device);
}

// nvfp4_block_scale_interleave: 128-row, four-column scale tiles. Use the
// same ATen view/transpose operation as the existing linear preparation.
at::Tensor interleave(const at::Tensor& scales) {
  const auto e = scales.size(0), rows = scales.size(1), cols = scales.size(2);
  const auto padded_cols = (cols + 3) / 4 * 4;
  auto padded = at::zeros({e, rows, padded_cols}, scales.options().dtype(at::kByte));
  padded.narrow(2, 0, cols).copy_(scales.view(at::kByte));
  return padded.reshape({e, rows / 128, 4, 32, padded_cols / 4, 4})
      .permute({0, 1, 4, 3, 2, 5}).contiguous().view(at::kFloat8_e4m3fn)
      .reshape({e, rows, padded_cols});
}
}  // namespace

ModelOptNvFp4TrtllmMoEMethod::ModelOptNvFp4TrtllmMoEMethod(
    Nvfp4MoeWeights weights, const PackageKernels& kernels)
    : weights_(std::move(weights)), kernels_(&kernels) {}

void ModelOptNvFp4TrtllmMoEMethod::create_weights(FusedMoE& layer) {
  if (!kernels_) {
    const auto& b = layer.method_config();
    if (!b.kernels)
      throw std::invalid_argument("TRT-LLM NVFP4 MoE requires a kernel package");
    weights_ = b.nvfp4;
    if (b.precomputed_routing) routing_ = TopKOutputFormat::Standard;
    kernels_ = b.kernels;
  }
  const auto& c = layer.config();
  if (c.num_fused_shared_experts)
    throw std::invalid_argument("flashinfer_trtllm does not support shared-expert fusion");
  if (c.activation != "silu" || !c.is_gated || c.apply_router_weight_on_input ||
      c.silu_mul_keep_fp32 ||
      c.hidden_size % 128 || c.intermediate_size_per_partition % 64 ||
      (c.swiglu_limit && *c.swiglu_limit <= 0))
    throw std::invalid_argument("TRT-LLM NVFP4: unsupported activation, partition or tile dimensions");
  // Under expert parallelism the weights are this rank's experts only.
  const auto e = c.num_local_experts, h = c.hidden_size, i = c.intermediate_size_per_partition;
  const auto device = weights_.w13.device();
  const auto check = [&](const at::Tensor& t, at::ScalarType dtype, at::IntArrayRef shape) {
    if (!t.defined() || t.scalar_type() != dtype || t.sizes() != shape ||
        t.device() != device || !t.is_contiguous())
      throw std::invalid_argument("TRT-LLM NVFP4: invalid checkpoint expert storage");
  };
  check(weights_.w13, at::kByte, {e, 2*i, h/2});
  check(weights_.w2, at::kByte, {e, h, i/2});
  check(weights_.s13, at::kFloat8_e4m3fn, {e, 2*i, h/16});
  check(weights_.s2, at::kFloat8_e4m3fn, {e, h, i/16});
  check(weights_.g2, at::kFloat, {e});
  if (weights_.g13.dim() == 2) check(weights_.g13, at::kFloat, {e, 2});
  else check(weights_.g13, at::kFloat, {e});
  check(weights_.input13, at::kFloat, {e, 2});
  check(weights_.input2, at::kFloat, {e});
  layer.w13_weight = weights_.w13; layer.w2_weight = weights_.w2;
  layer.w13_weight_scale = weights_.s13; layer.w2_weight_scale = weights_.s2;
  layer.w13_weight_scale_2 = weights_.g13; layer.w2_weight_scale_2 = weights_.g2;
  layer.w13_input_scale = weights_.input13; layer.w2_input_scale = weights_.input2;
  weights_ = {};
  quantize_ = std::make_unique<FlashinferNvfp4Quantizer>(*kernels_, device, h,
      Nvfp4ScaleLayout::Linear);
  function_ = kernels_->tvm_function("trtllm_fused_moe", "trtllm_fp4_block_scale_moe");
  // SGLANG_ENABLE_MOE_DEFERRED_FINALIZE (default on) for ModelOpt NVFP4 on
  // the TRT-LLM runner: the finalize kernel ships in the package and is
  // resolved here, before CUDA graph capture.
  // Precomputed routing never defers, so its package need not ship the kernel.
  if (supports_deferred_finalize())
    finalize_ = std::make_unique<TrtllmMoEFinalize>(*kernels_, c.top_k, "TRT-LLM NVFP4 MoE");
  const auto& files = kernels_->manifest().data_files();
  if (std::any_of(files.begin(), files.end(), [](const auto& f) { return f.name == "tuning"; }))
    tuning_ = std::make_unique<AutotuneTable>(
        kernels_->data("tuning"), std::vector<int>{static_cast<int>(device.index())});
  tuned_shape_ = {h, i, c.num_experts, c.num_local_experts, c.top_k};
}

std::vector<at::Tensor> ModelOptNvFp4TrtllmMoEMethod::prequantize_rows(const at::Tensor& x) const {
  // Linear scales and one per-layer input scale: each row quantizes alone.
  auto a = (*quantize_)(x.contiguous(), input_scale_inv_);
  return {a.values, a.scales};
}

void ModelOptNvFp4TrtllmMoEMethod::set_prequant_input_scale(const at::Tensor& a1_in) {
  if (!a1_.defined()) throw std::logic_error("TRT-LLM NVFP4: input scale set before loading");
  const auto a1 = a1_in.to(a1_.device(), at::kFloat).reshape({1});
  // In place: captured graphs keep reading these buffers.
  a1_.copy_(a1);
  input_scale_inv_.copy_(1 / a1);
  g1_alpha_.copy_(a1 * gate_global_);
  g1_scale_c_.copy_((1 / a2_) * (a1 * up_global_));
  if (swiglu_limit_ && clamp_.defined()) clamp_.copy_(*swiglu_limit_ / g1_alpha_);
}

void ModelOptNvFp4TrtllmMoEMethod::process_weights_after_loading(FusedMoE& layer) {
  // GEMM1 alphas and TRT-LLM scale processing.
  const auto a1 = layer.w13_input_scale.max().to(at::kFloat);
  const auto a2 = layer.w2_input_scale.max().to(at::kFloat);
  const auto globals = layer.w13_weight_scale_2;
  g1_alpha_ = (a1 * (globals.dim() == 2 ? globals.select(1, 0) : globals)).contiguous();
  const auto alpha_up = a1 * (globals.dim() == 2 ? globals.select(1, 1) : globals);
  g1_scale_c_ = ((1 / a2) * alpha_up).to(at::kFloat).contiguous();
  g2_alpha_ = (a2 * layer.w2_weight_scale_2).to(at::kFloat).contiguous();
  input_scale_inv_ = (1 / a1).to(at::kFloat).reshape({1});
  if (layer.config().swiglu_limit)
    clamp_ = (*layer.config().swiglu_limit / g1_alpha_).to(at::kFloat).contiguous();
  a1_ = a1.reshape({1}).contiguous(); a2_ = a2;
  gate_global_ = globals.dim() == 2 ? globals.select(1, 0) : globals;
  up_global_ = globals.dim() == 2 ? globals.select(1, 1) : globals;
  if (layer.config().swiglu_limit) swiglu_limit_ = *layer.config().swiglu_limit;
  const auto first = row_indices(layer.w13_weight.size(1), true, layer.w13_weight.device());
  const auto second = row_indices(layer.w2_weight.size(1), false, layer.w2_weight.device());
  layer.w13_weight = layer.w13_weight.index_select(1, first);
  layer.w2_weight = layer.w2_weight.index_select(1, second);
  layer.w13_weight_scale = interleave(layer.w13_weight_scale.index_select(1, first));
  layer.w2_weight_scale = interleave(layer.w2_weight_scale.index_select(1, second));
}

void ModelOptNvFp4TrtllmMoEMethod::create_moe_runner(FusedMoE& layer,
    const MoeRunnerConfig& config) {
  MoeRunnerFunctions functions;
  functions.fused = [this, &layer](const StandardDispatchOutput& input, const MoeQuantInfo&,
      const MoeRunnerConfig& c) {
    const auto& x = input.hidden_states;
    Nvfp4Activation a;
    at::Tensor given;
    if (auto& staged = prequantized_moe_rows(); staged.input && staged.input == x.data_ptr() &&
        staged.rows == x.size(0) && staged.parts.size() == 2) {
      a = {staged.parts[0], staged.parts[1]};
      given = staged.output;
      staged = {};
    } else {
      a = (*quantize_)(x, input_scale_inv_);
    }
    // alloc_trtllm_moe_output: do_finalize=False passes a zero-width
    // placeholder, which is also the output shape in the autotuner key.
    const bool defer = input.defer_finalize;
    if (given.defined() && (defer || given.sizes() != x.sizes() || given.scalar_type() != x.scalar_type() || !given.is_contiguous()))
      throw std::invalid_argument("TRT-LLM NVFP4: the given output does not match the rows");
    auto output = defer ? at::empty({x.size(0), 0}, x.options()) : given.defined() ? given : at::empty_like(x);
    const auto* bypassed = std::get_if<BypassedTopKOutput>(&input.topk_output);
    at::Tensor logits, ids, scores, bias;
    int64_t groups = 0, topk_groups = 0, routing_method = 1;
    tvm::ffi::Any scale, shared;
    bool renormalize = true;
    if (bypassed) {
      const auto& routing = bypassed->topk_config;
      logits = bypassed->router_logits;
      // The Python FlashInfer wrapper allocates these routing outputs before
      // entering the same native ABI; the fused router writes BF16 weights.
      ids = at::empty({x.size(0), c.top_k}, x.options().dtype(at::kInt));
      scores = at::empty({x.size(0), c.top_k}, x.options().dtype(at::kBFloat16));
      bias = routing.correction_bias;
      groups = routing.num_expert_group.value_or(0);
      topk_groups = routing.topk_group.value_or(0);
      routing_method = c.routing_method_type;
      if (c.routed_scaling_factor) scale = *c.routed_scaling_factor;
      shared = c.num_fused_shared_experts;
      renormalize = routing.renormalize;
      if ((logits.scalar_type() != at::kFloat && logits.scalar_type() != at::kBFloat16) ||
          !logits.is_contiguous() || (bias.defined() &&
          (bias.device() != x.device() || bias.dim() != 1 || bias.numel() != logits.size(1) ||
           (bias.scalar_type() != at::kFloat && bias.scalar_type() != at::kBFloat16))))
        throw std::invalid_argument("TRT-LLM NVFP4: invalid bypassed router logits or correction bias");
    } else {
      ids = input.global_topk_ids.contiguous();
      scores = std::get<StandardTopKOutput>(input.topk_output).topk_weights.contiguous();
      if (scores.scalar_type() != at::kFloat && scores.scalar_type() != at::kBFloat16)
        throw std::invalid_argument("TRT-LLM NVFP4: routing weights must be FP32 or BF16");
    }
    const auto optional_tensor = [](const at::Tensor& t) {
      return t.defined() ? tvm::ffi::Optional<tvm::ffi::Tensor>(tvm_bridge::owning_tensor(t))
                        : tvm::ffi::Optional<tvm::ffi::Tensor>();
    };
    const auto none = nullptr;
    // The recorded [tile_N, config] for hybrid_bucket(rows), or the untuned
    // [-1,-1] that lets the module select its FC1/FC2 configs from the actual
    // device and call.
    const auto tactic = tuning_ ? tuning_->trtllm_moe_tactic(tuned_shape_, x.size(0), output.size(1),
                                                        AutotuneTable::kTrtllmNvfp4MoeFormats)
                                : std::array<std::int64_t, 2>{-1, -1};
    // RoutingInputMode.FromLogits=0 / UnpackedPrecomputed=2;
    // ActivationType.Swiglu=3. Default serving keeps the fused router.
    const auto launch = [&](const auto& clamp) {
      return tvm_ffi_call(function_, x.device(), int64_t{bypassed ? 0 : 2},
        optional_tensor(logits), optional_tensor(ids), optional_tensor(scores), optional_tensor(bias),
        a.values, a.scales.view(at::kFloat8_e4m3fn), layer.w13_weight,
        layer.w13_weight_scale, none, none, none, none,
        clamp,
        layer.w2_weight, layer.w2_weight_scale, none, g1_scale_c_, g1_alpha_, g2_alpha_, none,
        c.num_experts, c.top_k, shared, groups, topk_groups,
        c.intermediate_size_per_partition, c.local_expert_offset, c.num_local_experts, scale,
        routing_method, !defer, x.size(0) <= 8192, int64_t{3}, output,
        tvm::ffi::Array<int64_t>{tactic[0], tactic[1]}, renormalize, none,
        tvm::ffi::Array<tvm::ffi::Tensor>{}, tvm::ffi::Array<tvm::ffi::Tensor>{}, false, none, none,
        /*workspace_buffer=*/none, /*query_workspace_size=*/false,
        /*nvfp4_4over6_code=*/int64_t{-1});  // FROM_ENV, the default
    };
    auto result = clamp_.defined() ? launch(clamp_) : launch(none);
    if (!defer) return StandardCombineInput{output};
    // unpack_trtllm_moe_output(do_finalize=False): [gemm2_output,
    // expert_weights (the caller's buffer when one was passed),
    // expanded_idx_to_permuted_idx].
    if (!bypassed)
      throw std::invalid_argument("TRT-LLM NVFP4 deferred finalize requires bypassed routing");
    const auto values = result.cast<tvm::ffi::Array<tvm::ffi::Tensor>>();
    if (values.size() < 3)
      throw std::runtime_error("TRT-LLM NVFP4: deferred finalize returned fewer than three tensors");
    DeferredFinalizeOutput deferred{at::fromDLPack(values[0].ToDLPack()), scores,
        at::fromDLPack(values[2].ToDLPack()), c.top_k};
    // Deferred finalize output ABI checks.
    if (deferred.gemm2_out.scalar_type() != at::kBFloat16 ||
        deferred.expanded_idx_to_permuted_idx.scalar_type() != at::kInt ||
        (deferred.expert_weights.scalar_type() != at::kBFloat16 &&
         deferred.expert_weights.scalar_type() != at::kFloat))
      throw std::runtime_error("TRT-LLM NVFP4: unexpected deferred finalize dtypes");
    return StandardCombineInput{{}, std::move(deferred)};
  };
  runner_ = std::make_unique<MoeRunner>("flashinfer_trtllm", config, std::move(functions));
}

at::Tensor ModelOptNvFp4TrtllmMoEMethod::finalize_deferred(const DeferredFinalizeOutput& deferred,
    const at::Tensor& shared) {
  if (!finalize_) throw std::runtime_error("TRT-LLM NVFP4: precomputed routing does not support deferred finalize");
  return finalize_->forward(deferred, shared);
}

StandardCombineInput ModelOptNvFp4TrtllmMoEMethod::apply(FusedMoE&,
    const StandardDispatchOutput& input) {
  return runner_->run(input, quant_);
}
}  // namespace qvac_grid
