#include "qvac_grid/layers/moe/mxfp4_flashinfer_trtllm.h"
#include "qvac_grid/kernels/tvm_ffi_call.h"

#include <ATen/DLConvertor.h>
#include <c10/cuda/CUDAGuard.h>
#include <tvm/ffi/container/array.h>
#include <tvm/ffi/optional.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace qvac_grid {
namespace {
constexpr std::int64_t kFp4BlockK = 32;          // fp4_block_k (E8M0 group size)
constexpr std::int64_t kEpilogueTileM = 128;     // epilogue_tile_m
constexpr std::uint8_t kE8m0One = 127;           // E8M0 encoding of 1.0
// flashinfer.tllm_enums: RoutingInputMode.UnpackedPrecomputed,
// RoutingMethodType.TopK, ActivationType.Swiglu.
constexpr std::int64_t kUnpackedPrecomputed = 2;
constexpr std::int64_t kRoutingTopK = 5;
constexpr std::int64_t kSwiglu = 3;
// Largest batch that enables PDL for the TRT-LLM MoE launch.
constexpr std::int64_t kPdlMaxTokens = 8192;

std::int64_t round_up(std::int64_t x, std::int64_t multiple) {
  return (x + multiple - 1) / multiple * multiple;
}

// flashinfer block_scale_interleave uses 128x4 tiles. Expert scales are
// already padded to that shape.
at::Tensor block_scale_interleave(const at::Tensor& scales) {
  const auto rows = scales.size(0), cols = scales.size(1);
  return scales.reshape({rows / 128, 4, 32, cols / 4, 4})
      .permute({0, 3, 2, 1, 4}).contiguous().reshape({rows, cols});
}

// Padding gives gate and up separate zero tails with unit scales.
void pad_intermediate_size(FusedMoE& layer, std::int64_t intermediate, std::int64_t padded) {
  auto pad_rows = [&](const at::Tensor& source, std::uint8_t fill) {
    auto result = at::full({source.size(0), 2 * padded, source.size(2)}, fill,
                           source.options().dtype(at::kByte));
    result.narrow(1, 0, intermediate).copy_(source.narrow(1, 0, intermediate));
    result.narrow(1, padded, intermediate).copy_(source.narrow(1, intermediate, intermediate));
    return result;
  };
  auto pad_columns = [&](const at::Tensor& source, std::int64_t columns, std::uint8_t fill) {
    auto result = at::full({source.size(0), source.size(1), columns}, fill,
                           source.options().dtype(at::kByte));
    result.narrow(2, 0, source.size(2)).copy_(source);
    return result;
  };
  layer.w13_weight = pad_rows(layer.w13_weight, 0);
  layer.w13_weight_scale = pad_rows(layer.w13_weight_scale, kE8m0One);
  layer.w2_weight = pad_columns(layer.w2_weight, padded / 2, 0);
  layer.w2_weight_scale = pad_columns(layer.w2_weight_scale, padded / kFp4BlockK, kE8m0One);
  static std::atomic_flag warned;  // C++20: clear
  if (!warned.test_and_set())
    std::cerr << "flashinfer_mxfp4 MoE padded the local intermediate size from " << intermediate
              << " to " << padded << " for 128-element kernel alignment after TP weight "
                 "loading. Padding adds unused channels and may waste compute and memory.\n";
}
}  // namespace

Mxfp4FlashinferTrtllmMoEMethod::Mxfp4FlashinferTrtllmMoEMethod(
    Mxfp4MoeWeights weights, const PackageKernels& kernels)
    : weights_(std::move(weights)), kernels_(&kernels) {}

void Mxfp4FlashinferTrtllmMoEMethod::create_weights(FusedMoE& layer) {
  if (!kernels_) {
    const auto& b = layer.method_config();
    if (!b.kernels)
      throw std::invalid_argument("Mxfp4FlashinferTrtllmMoEMethod requires a kernel package");
    weights_ = b.mxfp4;
    kernels_ = b.kernels;
  }
  const auto& c = layer.config();
  if (c.activation != "silu" || !c.is_gated || c.apply_router_weight_on_input ||
      c.silu_mul_keep_fp32 || c.num_fused_shared_experts || c.routed_scaling_factor ||
      (c.swiglu_limit && *c.swiglu_limit <= 0))
    throw std::invalid_argument("flashinfer_mxfp4 TRT-LLM MoE: unsupported activation, "
                                "routed scaling or fused shared experts");
  // Under expert parallelism the weights are this rank's experts only.
  const auto e = c.num_local_experts, h = c.hidden_size, i = c.intermediate_size_per_partition;
  if (h % 128 || i % kFp4BlockK)
    throw std::invalid_argument("flashinfer_mxfp4 TRT-LLM MoE requires hidden_size % 128 == 0 and "
                                "intermediate_size_per_partition % 32 == 0 (got hidden=" +
                                std::to_string(h) + ", intermediate=" + std::to_string(i) + ")");
  // View packed E2M1 bytes as uint8 without changing their bits.
  auto bytes = [](const at::Tensor& t) {
    return t.defined() && t.scalar_type() == at::kChar ? t.view(at::kByte) : t;
  };
  const auto w13 = bytes(weights_.w13), w2 = bytes(weights_.w2);
  const auto device = w13.defined() ? w13.device() : at::Device(at::kCPU);
  const auto check = [&](const at::Tensor& t, at::ScalarType dtype, at::IntArrayRef shape) {
    if (!t.defined() || t.scalar_type() != dtype || t.sizes() != shape ||
        t.device() != device || !t.is_cuda() || !t.is_contiguous())
      throw std::invalid_argument("flashinfer_mxfp4 TRT-LLM MoE: invalid MXFP4 expert storage");
  };
  check(w13, at::kByte, {e, 2 * i, h / 2});
  check(w2, at::kByte, {e, h, i / 2});
  check(weights_.s13, at::kFloat8_e8m0fnu, {e, 2 * i, h / kFp4BlockK});
  check(weights_.s2, at::kFloat8_e8m0fnu, {e, h, i / kFp4BlockK});
  layer.w13_weight = w13; layer.w2_weight = w2;
  layer.w13_weight_scale = weights_.s13.view(at::kByte);
  layer.w2_weight_scale = weights_.s2.view(at::kByte);
  weights_ = {};
  // uint8 weights hold two FP4 values per byte.
  quantize_ = std::make_unique<FlashinferMxfp8Quantizer>(*kernels_, device, h,
                                                         Mxfp8ScaleLayout::Linear);
  function_ = kernels_->tvm_function("trtllm_fused_moe", "trtllm_fp4_block_scale_moe");
  // Standalone finalize goes through the method; a fused all-reduce consumes
  // the deferred triple directly.
  try {
    finalize_ = std::make_unique<TrtllmMoEFinalize>(*kernels_, c.top_k, "flashinfer_mxfp4 TRT-LLM MoE");
  } catch (const std::invalid_argument&) {
    finalize_.reset();
  }
  const auto& files = kernels_->manifest().data_files();
  if (std::any_of(files.begin(), files.end(), [](const auto& f) { return f.name == "tuning"; }))
    tuning_ = std::make_unique<AutotuneTable>(
        kernels_->data("tuning"), std::vector<int>{static_cast<int>(device.index())});
}

void Mxfp4FlashinferTrtllmMoEMethod::create_moe_runner(FusedMoE& layer,
    const MoeRunnerConfig& config) {
  const auto options = layer.w13_weight.options().dtype(at::kFloat);
  if (config.swiglu_limit)
    gemm1_clamp_limit_ = at::full({config.num_local_experts}, *config.swiglu_limit, options);
  MoeRunnerFunctions functions;
  functions.fused = [this, &layer](const StandardDispatchOutput& input, const MoeQuantInfo&,
      const MoeRunnerConfig& c) {
    const auto& x = input.hidden_states;
    if (x.dim() != 2 || x.scalar_type() != at::kBFloat16 || !x.is_contiguous() ||
        x.device() != layer.w13_weight.device())
      throw std::invalid_argument("flashinfer_mxfp4 TRT-LLM MoE: expected contiguous device BF16 input");
    const auto* standard = std::get_if<StandardTopKOutput>(&input.topk_output);
    if (!standard)
      throw std::invalid_argument("MxFP4 bypassed routing is not configured");
    const auto rows = x.size(0);
    c10::cuda::CUDAGuard guard(x.device());
    // trtllm_fp4_block_scale_routed_moe consumes top-k weights in their dtype.
    // The kernel takes global ids and keeps this rank's experts.
    const auto ids = input.global_topk_ids.contiguous();
    const auto scores = standard->topk_weights.contiguous();
    const auto top_k = ids.size(1);
    if (ids.scalar_type() != at::kInt ||
        (scores.scalar_type() != at::kFloat && scores.scalar_type() != at::kBFloat16))
      throw std::invalid_argument("flashinfer_mxfp4 TRT-LLM MoE: routing ids must be int32 and "
                                  "weights FP32 or BF16");
    const auto a = quantize_routed_input(x);
    const auto hidden = layer.w13_weight.size(2) * 2;
    const bool defer = input.defer_finalize;
    // For 97-384 rows, deferred finalize passes the final shape. Otherwise
    // FlashInfer uses the do_finalize=False placeholder in its tactic key.
    const bool full_shape = !defer || (rows > 96 && rows <= 384);
    auto output = at::empty({rows, full_shape ? hidden : 0}, x.options());
    const auto tactic = tuning_ ? tuning_->trtllm_moe_tactic(tuned_shape_, rows, output.size(1),
                                                        AutotuneTable::kTrtllmMxfp4MoeFormats)
                                : std::array<std::int64_t, 2>{-1, -1};
    const auto owned = [](const at::Tensor& t) {
      return tvm::ffi::Optional<tvm::ffi::Tensor>(tvm_bridge::owning_tensor(t));
    };
    const auto none = nullptr;
    const auto launch = [&](const auto& clamp) {
      return tvm_ffi_call(function_, x.device(), kUnpackedPrecomputed,
          none, owned(ids), owned(scores), none,
          a.values, a.scales.view(at::kFloat8_e4m3fn).reshape({rows, hidden / kFp4BlockK}),
          layer.w13_weight, layer.w13_weight_scale, none, none, none, none, clamp,
          layer.w2_weight, layer.w2_weight_scale, none,
          output1_scale_scalar_, output1_scale_gate_scalar_, output2_scale_scalar_, none,
          c.num_experts, top_k, int64_t{0}, int64_t{1}, int64_t{1},
          intermediate_size_, c.local_expert_offset, c.num_local_experts, 1.0,
          kRoutingTopK, !defer, rows <= kPdlMaxTokens, kSwiglu, output,
          tvm::ffi::Array<int64_t>{tactic[0], tactic[1]}, true, none,
          tvm::ffi::Array<tvm::ffi::Tensor>{}, tvm::ffi::Array<tvm::ffi::Tensor>{}, false,
          none, none, none, false, int64_t{-1});
    };
    auto result = gemm1_clamp_limit_.defined() ? launch(gemm1_clamp_limit_) : launch(none);
    if (!defer) return StandardCombineInput{output};
    // The deferred output keeps the caller's expert weights.
    const auto values = result.cast<tvm::ffi::Array<tvm::ffi::Tensor>>();
    if (values.size() < 3)
      throw std::runtime_error("flashinfer_mxfp4 TRT-LLM MoE: deferred finalize returned fewer than three tensors");
    DeferredFinalizeOutput deferred{at::fromDLPack(values[0].ToDLPack()), scores,
        at::fromDLPack(values[2].ToDLPack()), top_k};
    if (deferred.gemm2_out.scalar_type() != at::kBFloat16 ||
        deferred.expanded_idx_to_permuted_idx.scalar_type() != at::kInt)
      throw std::runtime_error("flashinfer_mxfp4 TRT-LLM MoE: unexpected deferred finalize dtypes");
    return StandardCombineInput{{}, std::move(deferred)};
  };
  runner_ = std::make_unique<MoeRunner>("flashinfer_mxfp4", config, std::move(functions));
}

void Mxfp4FlashinferTrtllmMoEMethod::process_weights_after_loading(FusedMoE& layer) {
  const auto device = layer.w13_weight.device();
  c10::cuda::CUDAGuard guard(device);
  const auto& c = layer.config();
  const auto experts = layer.w13_weight.size(0);
  const auto intermediate = layer.w13_weight.size(1) / 2;
  const auto padded = round_up(intermediate, 128);
  if (padded != intermediate) pad_intermediate_size(layer, intermediate, padded);
  const auto hidden = layer.w2_weight.size(1);
  if (hidden % kEpilogueTileM || (hidden / kFp4BlockK) % 4 || (padded / kFp4BlockK) % 4)
    throw std::invalid_argument("flashinfer_mxfp4 TRT-LLM MoE: block scales need 128-row, "
                                "4-column tiles");
  // Swap w1/w3, then apply gated interleave and the 128-row shuffle;
  // get_shuffle_matrix_sf_a_row_indices permutes scales the same way. Each
  // expert is rewritten in place.
  const auto shuffled = trtllm_shuffle_row_indices(2 * padded, true, device);
  const auto first = at::remainder(shuffled + padded, 2 * padded);
  const auto second = trtllm_shuffle_row_indices(hidden, false, device);
  for (std::int64_t e = 0; e < experts; ++e) {
    auto w13 = layer.w13_weight.select(0, e), s13 = layer.w13_weight_scale.select(0, e);
    auto w2 = layer.w2_weight.select(0, e), s2 = layer.w2_weight_scale.select(0, e);
    w13.copy_(w13.index_select(0, first));
    s13.copy_(block_scale_interleave(s13.index_select(0, first)));
    w2.copy_(w2.index_select(0, second));
    s2.copy_(block_scale_interleave(s2.index_select(0, second)));
  }
  layer.w13_weight_scale = layer.w13_weight_scale.view(at::kFloat8_e4m3fn);
  layer.w2_weight_scale = layer.w2_weight_scale.view(at::kFloat8_e4m3fn);
  // Unit FP32 output scales, one per local expert.
  const auto ones = at::ones({c.num_local_experts}, layer.w13_weight.options().dtype(at::kFloat));
  output1_scale_scalar_ = ones;
  output1_scale_gate_scalar_ = ones.clone();
  output2_scale_scalar_ = ones.clone();
  intermediate_size_ = padded;
  tuned_shape_ = {hidden, padded, c.num_experts, c.num_local_experts, c.top_k};
}

Mxfp8Activation Mxfp4FlashinferTrtllmMoEMethod::quantize_routed_input(
    const at::Tensor& hidden_states) const {
  auto& staged = mxfp8_moe_staged();
  if (staged.input && staged.input == hidden_states.data_ptr() && staged.rows == hidden_states.size(0) &&
      staged.k == hidden_states.size(1)) {
    auto activation = staged.activation;
    staged = {};
    return activation;
  }
  return (*quantize_)(hidden_states);
}

at::Tensor Mxfp4FlashinferTrtllmMoEMethod::finalize_deferred(
    const DeferredFinalizeOutput& deferred, const at::Tensor& shared) {
  if (!finalize_)
    throw std::invalid_argument("flashinfer_mxfp4 TRT-LLM MoE: kernel package " +
        kernels_->manifest().manifest_id() + " has no standalone MoE finalize "
        "(moe_finalize_fuse_shared or a moe_finalize specialization)");
  return finalize_->forward(deferred, shared);
}

StandardCombineInput Mxfp4FlashinferTrtllmMoEMethod::apply(FusedMoE&,
    const StandardDispatchOutput& input) {
  return runner_->run(input, quant_);
}
}  // namespace qvac_grid
