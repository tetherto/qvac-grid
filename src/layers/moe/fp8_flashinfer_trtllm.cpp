#include "qvac_grid/layers/moe/fp8_flashinfer_trtllm.h"
#include "qvac_grid/kernels/tvm_ffi_call.h"

#include <c10/cuda/CUDAGuard.h>
#include <tvm/ffi/container/array.h>
#include <tvm/ffi/optional.h>

#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>

namespace qvac_grid {
namespace {
// flashinfer.tllm_enums: RoutingInputMode.FromLogits, WeightLayout.MajorK,
// Fp8QuantizationType.DeepSeekFp8, ActivationType.Swiglu.
constexpr std::int64_t kFromLogits = 0;
constexpr std::int64_t kUnpackedPrecomputed = 2;
// RoutingMethodType.Renormalize: unused by precomputed routing.
constexpr std::int64_t kRoutingRenormalize = 1;
// WeightLayout.BlockMajorK with use_shuffled_weight for the experts' FP8
// weights. It gives the same bits as the row-major layout, and its kernels are
// faster at decode sizes.
constexpr std::int64_t kBlockMajorK = 2;
constexpr bool kShuffledWeights = true;
// flashinfer.utils.get_shuffle_matrix_a_row_indices(w, epilogue_tile_m=64)
// (16-row blocks, srcToDstBlk16RowMap) followed by convert_to_block_layout
// (block_k 128 bytes): [E, M, K] FP8 rewritten in place, returned as the
// [E, K/128, M, 128] view the kernel reads with use_shuffled_weight.
at::Tensor fp8_block_major_k(at::Tensor weight) {
  constexpr std::int64_t kBlock = 128, kShuffle = 16;
  const auto experts = weight.size(0), rows = weight.size(1), cols = weight.size(2);
  if (weight.dim() != 3 || weight.scalar_type() != at::kFloat8_e4m3fn || !weight.is_contiguous() ||
      rows % kShuffle || cols % kBlock)
    throw std::invalid_argument("flashinfer_trtllm FP8 MoE: BlockMajorK needs contiguous [E, M, K] FP8, M % 16, K % 128");
  std::vector<std::int64_t> indices(rows);
  for (std::int64_t old = 0; old < rows; ++old) {
    const auto lane = old % kShuffle;
    indices[(old / kShuffle) * kShuffle + (lane % 2) * 8 + lane / 2] = old;
  }
  const auto permutation = at::tensor(indices, at::TensorOptions().dtype(at::kLong)).to(weight.device());
  for (std::int64_t e = 0; e < experts; ++e) {
    auto expert = weight.select(0, e).view(at::kByte);
    auto tile = expert.index_select(0, permutation).view({rows, cols / kBlock, kBlock}).permute({1, 0, 2}).contiguous();
    expert.copy_(tile.view({rows, cols}));
  }
  return weight.view({experts, cols / kBlock, rows, kBlock});
}
constexpr std::int64_t kFp8BlockScale128 = 1;  // Fp8QuantizationType.DeepSeekFp8
constexpr std::int64_t kSwiglu = 3;
constexpr std::string_view kOp = "flashinfer::trtllm_fp8_block_scale_moe";

tvm::ffi::Optional<tvm::ffi::Tensor> optional_tensor(const at::Tensor& t) {
  return t.defined() ? tvm::ffi::Optional<tvm::ffi::Tensor>(tvm_bridge::owning_tensor(t))
                     : tvm::ffi::Optional<tvm::ffi::Tensor>();
}
}  // namespace

Fp8BlockFlashinferTrtllmMoEMethod::Fp8BlockFlashinferTrtllmMoEMethod(
    std::array<std::int64_t, 2> block) : block_k_(block[1]) {
  // fused_experts_none_to_flashinfer_trtllm_fp8 (DeepSeekFp8) takes
  // weight_block_k = weight_block_size[1]; the TRT-LLM-Gen kernels and the
  // [E, N/128, K/128] scale shapes are 128x128 blocks.
  if (block != std::array<std::int64_t, 2>{128, 128})
    throw std::invalid_argument("flashinfer_trtllm FP8 MoE: the 128x128 block-scale quantization type needs weight_block_size "
        "[128, 128], got [" + std::to_string(block[0]) + ", " + std::to_string(block[1]) + "]");
}

std::string Fp8BlockFlashinferTrtllmMoEMethod::activation_quant_module(std::int64_t group,
                                                                       bool pdl) {
  // per_token_group_quant._jit_module: bf16 -> fp8 e4m3, the group, no UE8M0,
  // column-major (row_major=false) fp32 scales (aligned=true for fp32), no
  // fused SiLU, PDL, flat layout.
  return "per_token_group_quant_bf16_t_fp8_e4m3_t_" + std::to_string(group) +
         "_false_false_true_false_" + (pdl ? "true" : "false") + "_flat";
}

void Fp8BlockFlashinferTrtllmMoEMethod::create_weights(FusedMoE& layer) {
  const auto& b = layer.method_config();
  if (!b.kernels || !b.device.is_cuda())
    throw std::invalid_argument("flashinfer_trtllm FP8 MoE requires a kernel package and a CUDA device");
  kernels_ = b.kernels;
  device_ = b.device;
  const auto& c = layer.config();
  // fused_experts_none_to_flashinfer_trtllm_fp8: gated SiLU only, no
  // no_combine. FusedMoE's 128-padding of intermediate_size_per_partition
  // is not ported. Under expert parallelism the weights are this rank's
  // contiguous block of experts, starting at local_expert_offset.
  if (c.activation != "silu" || !c.is_gated || c.apply_router_weight_on_input || c.no_combine ||
      c.silu_mul_keep_fp32)
    throw std::invalid_argument("flashinfer_trtllm FP8 MoE: the 128x128 block-scale quantization type supports gated SiLU "
                                "(Swiglu) with output-side router weights only");
  if (c.num_fused_shared_experts)
    throw std::invalid_argument("flashinfer_trtllm FP8 MoE: fused shared experts are not ported");
  if (c.local_expert_offset < 0 || c.local_expert_offset + c.num_local_experts > c.num_experts ||
      (c.num_experts != c.num_local_experts && !layer.local_expert_mapping().defined()))
    throw std::invalid_argument("flashinfer_trtllm FP8 MoE: invalid local expert block");
  const auto e = c.num_local_experts, h = c.hidden_size, i = c.intermediate_size_per_partition;
  if (h % block_k_ || i % 128)
    throw std::invalid_argument("flashinfer_trtllm FP8 MoE requires hidden_size % 128 == 0 and "
        "intermediate_size_per_partition % 128 == 0 (FusedMoE's padding is not ported); got hidden=" +
        std::to_string(h) + ", intermediate=" + std::to_string(i));
  const auto fp8 = at::TensorOptions().device(device_).dtype(at::kFloat8_e4m3fn);
  const auto fp32 = fp8.dtype(at::kFloat);
  layer.w13_weight = at::empty({e, 2 * i, h}, fp8);
  layer.w2_weight = at::empty({e, h, i}, fp8);
  layer.w13_weight_scale = at::empty({e, 2 * i / 128, h / block_k_}, fp32);
  layer.w2_weight_scale = at::empty({e, h / 128, i / block_k_}, fp32);
  // Both modules resolve here, before any capture.
  pdl_ = device_capability(device_) >= 90;
  function_ = kernels_->tvm_function("trtllm_fused_moe", "trtllm_fp8_block_scale_moe");
  const auto module = activation_quant_module(block_k_, pdl_);
  const auto operation = kernels_->has_module(module) ? module : "sgl_kernel_jit_" + module;
  if (!kernels_->has_module(operation))
    throw std::invalid_argument("flashinfer_trtllm FP8 MoE: kernel package " +
        kernels_->manifest().manifest_id() + " lacks " + module +
        " (per_token_group_quant_fp8 activation quantization)");
  quantize_ = kernels_->tvm_function(operation, "per_token_group_quant");
  const auto& files = kernels_->manifest().data_files();
  if (std::any_of(files.begin(), files.end(), [](const auto& f) { return f.name == "tuning"; }))
    tuning_ = std::make_unique<AutotuneTable>(
        kernels_->data("tuning"), std::vector<int>{static_cast<int>(device_.index())});
  tuned_shape_ = {h, i, c.num_experts, c.num_local_experts, c.top_k};
}

void Fp8BlockFlashinferTrtllmMoEMethod::process_weights_after_loading(FusedMoE& layer) {
  const auto& c = layer.config();
  const auto check = [&](const at::Tensor& t, at::ScalarType dtype, std::int64_t rows,
                         std::int64_t cols) {
    if (!t.defined() || t.scalar_type() != dtype || t.dim() != 3 ||
        t.sizes() != at::IntArrayRef{c.num_local_experts, rows, cols} || t.device() != device_ ||
        !t.is_contiguous())
      throw std::invalid_argument("flashinfer_trtllm FP8 MoE: invalid expert storage after loading");
  };
  const auto h = c.hidden_size, i = c.intermediate_size_per_partition;
  check(layer.w13_weight, at::kFloat8_e4m3fn, 2 * i, h);
  check(layer.w2_weight, at::kFloat8_e4m3fn, h, i);
  check(layer.w13_weight_scale, at::kFloat, 2 * i / 128, h / block_k_);
  check(layer.w2_weight_scale, at::kFloat, h / 128, i / block_k_);
  // _prepare_flashinfer_trtllm_activation_params: gemm1_clamp_limit from the
  // swiglu limit (no gemm1 alpha/beta on this model family).
  if (c.swiglu_limit)
    gemm1_clamp_limit_ = at::full({c.num_local_experts}, *c.swiglu_limit,
                                  at::TensorOptions().device(device_).dtype(at::kFloat));
  layer.w13_weight = fp8_block_major_k(layer.w13_weight);
  layer.w2_weight = fp8_block_major_k(layer.w2_weight);
}

void Fp8BlockFlashinferTrtllmMoEMethod::create_moe_runner(FusedMoE& layer,
                                                          const MoeRunnerConfig& config) {
  MoeRunnerFunctions functions;
  functions.fused = [this, &layer](const StandardDispatchOutput& input, const MoeQuantInfo&,
                                   const MoeRunnerConfig& c) { return run(layer, input, c); };
  runner_ = std::make_unique<MoeRunner>("flashinfer_trtllm", config, std::move(functions));
}

StandardCombineInput Fp8BlockFlashinferTrtllmMoEMethod::apply(FusedMoE&,
    const StandardDispatchOutput& input) {
  return runner_->run(input, quant_);
}

StandardCombineInput Fp8BlockFlashinferTrtllmMoEMethod::run(FusedMoE& layer,
    const StandardDispatchOutput& input, const MoeRunnerConfig& c) {
  const auto& x = input.hidden_states;
  const auto* bypassed = std::get_if<BypassedTopKOutput>(&input.topk_output);
  if (!bypassed)
    throw std::invalid_argument("flashinfer_trtllm FP8 MoE: materialized top-k selects "
                                "trtllm_fp8_block_scale_routed_moe (flashinfer_trtllm_routed), "
                                "which is not ported");
  if (input.defer_finalize)
    throw std::invalid_argument("flashinfer_trtllm FP8 MoE: deferred finalize is not offered");
  if (x.dim() != 2 || x.scalar_type() != at::kBFloat16 || !x.is_contiguous() ||
      x.device() != device_ || x.size(1) != c.hidden_size)
    throw std::invalid_argument("flashinfer_trtllm FP8 MoE requires contiguous BF16 [tokens, hidden] "
                                "input on its device");
  const auto& routing = bypassed->topk_config;
  const auto& logits = bypassed->router_logits;
  const auto& bias = routing.correction_bias;
  // The kernel runs with its default norm_topk_prob=True.
  if (!routing.renormalize)
    throw std::invalid_argument("flashinfer_trtllm FP8 MoE: the fused router renormalizes; "
                                "unnormalized top-k is not supported");
  if ((logits.scalar_type() != at::kFloat && logits.scalar_type() != at::kBFloat16) ||
      !logits.is_contiguous() || logits.dim() != 2 || logits.size(0) != x.size(0) ||
      logits.size(1) != c.num_experts ||
      (bias.defined() && (bias.device() != x.device() || bias.dim() != 1 ||
                          bias.numel() != c.num_experts ||
                          (bias.scalar_type() != at::kFloat && bias.scalar_type() != at::kBFloat16))))
    throw std::invalid_argument("flashinfer_trtllm FP8 MoE: invalid bypassed router logits or "
                                "correction bias");
  const c10::cuda::CUDAGuard guard(device_);
  const auto rows = x.size(0), groups = x.size(1) / block_k_;
  // per_token_group_quant_fp8(column_major_scales=True): the scales are a
  // [groups, rows] buffer viewed [rows, groups]; the kernel takes a_sf.t().
  auto a_q = at::empty(x.sizes(), x.options().dtype(at::kFloat8_e4m3fn));
  auto a_sf_t = at::empty({groups, rows}, x.options().dtype(at::kFloat));
  tvm_ffi_call(quantize_, x.device(), x, a_q, a_sf_t.t());
  auto output = at::empty_like(x);
  // The wrapper's empty routing outputs when given logits.
  const auto ids = at::empty({0}, x.options().dtype(at::kInt));
  const auto weights = at::empty({0}, logits.options());
  // AutoTuner.choose_one: a packaged winner for hybrid_bucket(rows), or the
  // untuned [-1, -1] that lets the module choose its tile and config.
  const auto tactic = tuning_ ? tuning_->trtllm_moe_tactic(tuned_shape_, rows, output.size(1),
                                                      AutotuneTable::kTrtllmFp8MoeFormats, kOp)
                              : std::array<std::int64_t, 2>{-1, -1};
  tvm::ffi::Any groups_arg, topk_groups_arg;
  if (routing.num_expert_group) groups_arg = *routing.num_expert_group;
  if (routing.topk_group) topk_groups_arg = *routing.topk_group;
  const double scale = c.routed_scaling_factor.value_or(1.0);
  // _device_support_moe_pdl: device_support_pdl except SM107.
  const bool pdl = pdl_ && device_capability(device_) != 107;
  const auto none = nullptr;
  const auto clamp = optional_tensor(gemm1_clamp_limit_);
  tvm_ffi_call(function_, x.device(), kFromLogits, optional_tensor(logits), ids, weights,
      optional_tensor(bias), a_q, a_sf_t, layer.w13_weight, layer.w13_weight_scale,
      none, none, none, none, clamp, layer.w2_weight, layer.w2_weight_scale, none, output,
      c.num_experts, routing.top_k, std::int64_t{0}, groups_arg, topk_groups_arg,
      c.intermediate_size_per_partition, c.local_expert_offset, c.num_local_experts, scale,
      c.routing_method_type, kShuffledWeights, kBlockMajorK, true, pdl,
      tvm::ffi::Array<std::int64_t>{tactic[0], tactic[1]}, kFp8BlockScale128, kSwiglu, true, none,
      tvm::ffi::Array<tvm::ffi::Tensor>{}, tvm::ffi::Array<tvm::ffi::Tensor>{}, false, none, none,
      none, false);  // FlashInfer 0.7.4: workspace_buffer, query_workspace_size
  return StandardCombineInput{output};
}

std::pair<at::Tensor, at::Tensor> Fp8BlockFlashinferTrtllmMoEMethod::quantize_rows(const at::Tensor& x,
    bool by_group) const {
  if (x.dim() != 2 || x.scalar_type() != at::kBFloat16 || !x.is_contiguous() || x.device() != device_ ||
      x.size(1) % block_k_)
    throw std::invalid_argument("flashinfer_trtllm FP8 MoE: quantize_rows needs contiguous BF16 [rows, hidden]");
  const c10::cuda::CUDAGuard guard(device_);
  auto a_q = at::empty(x.sizes(), x.options().dtype(at::kFloat8_e4m3fn));
  auto a_sf_t = at::empty({x.size(1) / block_k_, x.size(0)}, x.options().dtype(at::kFloat));
  if (x.size(0)) tvm_ffi_call(quantize_, x.device(), x, a_q, a_sf_t.t());
  return {a_q, by_group ? a_sf_t : a_sf_t.t().contiguous()};
}

at::Tensor Fp8BlockFlashinferTrtllmMoEMethod::run_prequantized(FusedMoE& layer, const at::Tensor& a_q,
    const at::Tensor& a_sf_rows, const at::Tensor& logits, const TopKConfig& routing) {
  const auto& c = layer.config();
  const auto rows = a_q.size(0), groups = c.hidden_size / block_k_;
  const auto& bias = routing.correction_bias;
  if (a_q.dim() != 2 || a_q.scalar_type() != at::kFloat8_e4m3fn || a_q.size(1) != c.hidden_size ||
      a_q.device() != device_ || !a_q.is_contiguous() || a_sf_rows.sizes() != at::IntArrayRef{rows, groups} ||
      a_sf_rows.scalar_type() != at::kFloat || logits.sizes() != at::IntArrayRef{rows, c.num_experts} ||
      (logits.scalar_type() != at::kFloat && logits.scalar_type() != at::kBFloat16) || !logits.is_contiguous() ||
      !routing.renormalize)
    throw std::invalid_argument("flashinfer_trtllm FP8 MoE: invalid prequantized rows, logits or routing");
  const c10::cuda::CUDAGuard guard(device_);
  const auto a_sf_t = a_sf_rows.t().contiguous();
  auto output = at::empty({rows, c.hidden_size}, a_q.options().dtype(at::kBFloat16));
  const auto ids = at::empty({0}, a_q.options().dtype(at::kInt));
  const auto weights = at::empty({0}, logits.options());
  const auto tactic = tuning_ ? tuning_->trtllm_moe_tactic(tuned_shape_, rows, output.size(1),
                                                      AutotuneTable::kTrtllmFp8MoeFormats, kOp)
                              : std::array<std::int64_t, 2>{-1, -1};
  tvm::ffi::Any groups_arg, topk_groups_arg;
  if (routing.num_expert_group) groups_arg = *routing.num_expert_group;
  if (routing.topk_group) topk_groups_arg = *routing.topk_group;
  const double scale = c.routed_scaling_factor.value_or(1.0);
  const bool pdl = pdl_ && device_capability(device_) != 107;
  const auto none = nullptr;
  const auto clamp = optional_tensor(gemm1_clamp_limit_);
  tvm_ffi_call(function_, a_q.device(), kFromLogits, optional_tensor(logits), ids, weights,
      optional_tensor(bias), a_q, a_sf_t, layer.w13_weight, layer.w13_weight_scale,
      none, none, none, none, clamp, layer.w2_weight, layer.w2_weight_scale, none, output,
      c.num_experts, routing.top_k, std::int64_t{0}, groups_arg, topk_groups_arg,
      c.intermediate_size_per_partition, c.local_expert_offset, c.num_local_experts, scale,
      c.routing_method_type, kShuffledWeights, kBlockMajorK, true, pdl,
      tvm::ffi::Array<std::int64_t>{tactic[0], tactic[1]}, kFp8BlockScale128, kSwiglu, true, none,
      tvm::ffi::Array<tvm::ffi::Tensor>{}, tvm::ffi::Array<tvm::ffi::Tensor>{}, false, none, none,
      none, false);
  return output;
}

at::Tensor Fp8BlockFlashinferTrtllmMoEMethod::run_routed_rows(FusedMoE& layer, const at::Tensor& x,
    const at::Tensor& ids, const at::Tensor& weights) {
  const auto& c = layer.config();
  const auto rows = x.size(0), groups = c.hidden_size / block_k_;
  if (x.dim() != 2 || x.scalar_type() != at::kBFloat16 || !x.is_contiguous() || x.device() != device_ ||
      x.size(1) != c.hidden_size || ids.dim() != 2 || ids.size(0) != rows || ids.scalar_type() != at::kInt ||
      !ids.is_contiguous() || weights.sizes() != ids.sizes() ||
      (weights.scalar_type() != at::kBFloat16 && weights.scalar_type() != at::kFloat) || !weights.is_contiguous())
    throw std::invalid_argument("flashinfer_trtllm FP8 routed MoE: invalid rows or routing");
  const c10::cuda::CUDAGuard guard(device_);
  auto a_q = at::empty(x.sizes(), x.options().dtype(at::kFloat8_e4m3fn));
  auto a_sf_t = at::empty({groups, rows}, x.options().dtype(at::kFloat));
  tvm_ffi_call(quantize_, x.device(), x, a_q, a_sf_t.t());
  return launch_routed(layer, a_q, a_sf_t, ids, weights);
}

at::Tensor Fp8BlockFlashinferTrtllmMoEMethod::run_routed_prequantized(FusedMoE& layer, const at::Tensor& a_q,
    const at::Tensor& a_sf, const at::Tensor& ids, const at::Tensor& weights, const at::Tensor& given, bool by_group) {
  const auto& c = layer.config();
  const auto rows = a_q.size(0), groups = c.hidden_size / block_k_;
  if (a_q.dim() != 2 || a_q.scalar_type() != at::kFloat8_e4m3fn || a_q.size(1) != c.hidden_size ||
      a_q.device() != device_ || !a_q.is_contiguous() || a_sf.dim() != 2 || a_sf.size(by_group ? 1 : 0) != rows || a_sf.size(by_group ? 0 : 1) != groups ||
      a_sf.scalar_type() != at::kFloat || (by_group && !a_sf.is_contiguous()) || ids.dim() != 2 || ids.size(0) != rows ||
      ids.scalar_type() != at::kInt || !ids.is_contiguous() || weights.sizes() != ids.sizes() ||
      (weights.scalar_type() != at::kBFloat16 && weights.scalar_type() != at::kFloat) || !weights.is_contiguous())
    throw std::invalid_argument("flashinfer_trtllm FP8 routed MoE: invalid prequantized rows or routing");
  const c10::cuda::CUDAGuard guard(device_);
  return launch_routed(layer, a_q, by_group ? a_sf : a_sf.t().contiguous(), ids, weights, given);
}

at::Tensor Fp8BlockFlashinferTrtllmMoEMethod::launch_routed(FusedMoE& layer, const at::Tensor& a_q,
    const at::Tensor& a_sf_t, const at::Tensor& ids, const at::Tensor& weights, const at::Tensor& given) {
  const auto& c = layer.config();
  const auto rows = a_q.size(0);
  if (given.defined() && (given.sizes() != at::IntArrayRef{rows, c.hidden_size} ||
                          given.scalar_type() != at::kBFloat16 || !given.is_contiguous()))
    throw std::invalid_argument("flashinfer_trtllm FP8 routed MoE: the given output does not match the rows");
  auto output = given.defined() ? given : at::empty({rows, c.hidden_size}, a_q.options().dtype(at::kBFloat16));
  const auto tactic = tuning_ ? tuning_->trtllm_moe_tactic(tuned_shape_, rows, output.size(1),
                                                      AutotuneTable::kTrtllmFp8MoeFormats, kOp)
                              : std::array<std::int64_t, 2>{-1, -1};
  const bool pdl = pdl_ && device_capability(device_) != 107;
  const auto none = nullptr;
  const auto clamp = optional_tensor(gemm1_clamp_limit_);
  tvm_ffi_call(function_, a_q.device(), kUnpackedPrecomputed, none, ids, weights, none, a_q, a_sf_t, layer.w13_weight,
      layer.w13_weight_scale, none, none, none, none, clamp, layer.w2_weight, layer.w2_weight_scale, none,
      output, c.num_experts, ids.size(1), std::int64_t{0}, none, none, c.intermediate_size_per_partition,
      c.local_expert_offset, c.num_local_experts, none, kRoutingRenormalize, kShuffledWeights, kBlockMajorK, true, pdl,
      tvm::ffi::Array<std::int64_t>{tactic[0], tactic[1]}, kFp8BlockScale128, kSwiglu, true, none,
      tvm::ffi::Array<tvm::ffi::Tensor>{}, tvm::ffi::Array<tvm::ffi::Tensor>{}, false, none, none,
      none, false);
  return output;
}
}  // namespace qvac_grid
