#include "qvac_grid/layers/moe/topk_triton.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/kernels/triton_specialization.h"
#include "qvac_grid/kernels/tvm_ffi_call.h"
#include <tvm/ffi/optional.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <algorithm>
#include <cstdint>
#include <cmath>
#include <limits>
#include <map>
#include <vector>
#include <stdexcept>

namespace qvac_grid {
namespace {
std::int64_t next_power_of_two(std::int64_t value) {
  std::int64_t power = 1;
  while (power < value) power <<= 1;
  return power;
}
}  // namespace

TopKKernel make_topk_kernel(const TopKConfig& config, PackageKernels& package,
                           const at::Device& device) {
  if (config.output_format == TopKOutputFormat::Bypassed) return {};
  return make_triton_topk_kernel(config, package, device);
}

TopKKernel make_triton_topk_kernel(const TopKConfig& config,
                                  PackageKernels& package,
                                  const at::Device& device) {
  if (!device.is_cuda() || config.top_k <= 0 || (config.scoring_func != "softmax" && config.scoring_func != "sigmoid") ||
      (config.use_grouped_topk && (config.num_expert_group != 1 || config.topk_group != 1)) ||
      config.shared_experts.use_waterfill ||
      config.fused_shared_experts_scaling_factor)
    throw std::invalid_argument("Triton TopK kernel requires softmax or single-group sigmoid routing");
  if (config.scoring_func == "softmax" && (config.correction_bias.defined() ||
      config.num_shared_topk_slots() || config.routed_scaling_factor))
    throw std::invalid_argument("softmax Triton TopK does not support bias or fused shared slots");
  int major = 0;
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device.index()));
  const bool pdl = major >= 9;
  struct WarpRoute {
    int64_t experts, k;
    std::string scoring;
    std::map<std::string, TVMFFISafeCallType> functions;
  };
  std::vector<WarpRoute> warp_routes;
  for (const auto& artifact : package.manifest().artifacts()) {
    const auto& s = artifact.selectors;
    if (!s.contains("operation_family") || s.at("operation_family") != "moe_route_warp") continue;
    WarpRoute route{std::stoll(s.at("experts")), std::stoll(s.at("routed_top_k")), s.at("scoring"), {}};
    for (const auto& dtype : {"fp32_t", "bf16_t"})
      for (const auto& bias : {"none", "fp32_t", "bf16_t"}) {
        if (std::string_view(bias) == "none" && route.scoring != "softmax") continue;
        const auto name = std::string(dtype) + "_" + bias;
        route.functions[name] = package.tvm_function(artifact.operation, name);
      }
    warp_routes.push_back(std::move(route));
  }
  return [config, kernels = &package, pdl, device, warp_routes = std::move(warp_routes)](
      const at::Tensor& hidden_states, const at::Tensor& logits,
      const TopKConfig&, const std::optional<int64_t>& non_padded) -> StandardTopKOutput {
    if (non_padded && config.scoring_func == "softmax")
      throw std::invalid_argument("softmax router does not accept a padding bound");
    if (logits.device() != device)
      throw std::invalid_argument("Triton TopK kernel device mismatch");
    const auto rows = hidden_states.size(0);
    if (config.correction_bias.defined() && (config.correction_bias.device() != logits.device() ||
        config.correction_bias.dim() != 1 || config.correction_bias.numel() != logits.size(1)))
      throw std::invalid_argument("Triton TopK requires one correction bias per expert");
    // Outputs are allocated for this invocation. Graph capture owns those
    // outputs; construction must not add persistent routing scratch to the
    // pre-load memory profile or alias successive eager results.
    const auto weights = at::empty({rows, config.top_k}, logits.options().dtype(at::kFloat));
    const auto indices = at::empty({rows, config.top_k}, logits.options().dtype(at::kInt));
    c10::cuda::CUDAGuard guard(logits.device());
    {  // moe_fused_gate: the CUDA warp router serves every covered configuration.
      const auto dtype = logits.scalar_type() == at::kFloat ? "fp32_t" :
          logits.scalar_type() == at::kBFloat16 ? "bf16_t" : "";
      auto bias = config.correction_bias;
      // fused_topk supplies an FP32 zero correction for unbiased sigmoid.
      if (!bias.defined() && config.scoring_func == "sigmoid")
        bias = at::zeros({logits.size(1)}, logits.options().dtype(at::kFloat));
      const bool bias_layout = !bias.defined() ||
          (bias.is_cuda() && bias.is_contiguous() && reinterpret_cast<std::uintptr_t>(bias.data_ptr()) % 16 == 0);
      const auto experts = logits.size(1);
      // This adapter already limits grouping to one group. Other score
      // dtypes/layouts keep the Triton path.
      if (*dtype && experts % 32 == 0 && experts >= 128 && experts <= 512 &&
          config.top_k <= 32 && bias_layout) {
        const auto bias_dtype = !bias.defined() ? "none" :
            bias.scalar_type() == at::kFloat ? "fp32_t" :
            bias.scalar_type() == at::kBFloat16 ? "bf16_t" : "";
        const WarpRoute* selected = nullptr;
        for (const auto& route : warp_routes)
          if (route.experts == experts && route.k == config.top_k - config.num_shared_topk_slots() &&
              route.scoring == config.scoring_func) {
            if (selected) throw std::runtime_error("ambiguous CUDA warp router package specialization");
            selected = &route;
          }
        if (!selected || !*bias_dtype)
          throw std::invalid_argument("missing CUDA warp router package specialization for experts=" +
              std::to_string(experts) + " top-k=" + std::to_string(config.top_k) + " scoring=" + config.scoring_func);
        const tvm::ffi::Optional<tvm::ffi::Tensor> none;
        const auto bias_arg = bias.defined() ? tvm::ffi::Optional<tvm::ffi::Tensor>(tvm_bridge::owning_tensor(bias)) : none;
        const auto live = non_padded ? at::full({}, *non_padded, indices.options()) : at::Tensor{};
        const auto live_arg = live.defined() ? tvm::ffi::Optional<tvm::ffi::Tensor>(tvm_bridge::owning_tensor(live)) : none;
        tvm_ffi_call(selected->functions.at(std::string(dtype) + "_" + bias_dtype), device,
            logits, bias_arg, weights, indices, none, live_arg, config.num_shared_topk_slots(),
            config.routed_scaling_factor.value_or(1.0), 0.0, config.renormalize,
            config.apply_routed_scaling_factor_on_output, 1.0, none, none, none, 0);
        return {weights, indices, logits};
      }
    }
    // _router_triton_kernel: softmax scoring (SCORING_FUNC 2), no bias (scores
    // passed in its place), one expert group, renormalized, unscaled. BLOCK_N
    // next_power_of_2(N), BLOCK_K next_power_of_2(K),
    // BLOCK_M max(1, min(4, 256 // BLOCK_N)),
    // num_warps 1 up to BLOCK_N 512 else 4, grid cdiv(M, BLOCK_M), USE_PDL
    // and launch_pdl when is_arch_support_pdl(). No token bias, padding bound
    // (sqrtsoftplus only) or packed ids; out_packed_ptr gets a one-int32
    // placeholder.
    const std::int64_t experts = logits.size(1);
    const std::int64_t block_n = next_power_of_two(experts);
    const std::int64_t block_m =
        std::max<std::int64_t>(1, std::min<std::int64_t>(4, 256 / block_n));
    if (rows == 0) return {weights, indices, logits};
    const at::Tensor unused_i32 = at::empty({1}, indices.options());
    TritonLaunchArgs args;
    args.pointer(logits).pointer(config.correction_bias.defined() ? config.correction_bias : logits)
        .none()                // bias_alt_ptr
        .none()                // input_ids_ptr
        .none()                // num_token_non_padded_ptr
        .pointer(weights).pointer(indices)
        .pointer(unused_i32)   // out_packed_ptr
        .integer(rows).float32(static_cast<float>(config.routed_scaling_factor.value_or(1.0))).float32(0.0F)
        .constexpr_int(experts).constexpr_int(config.top_k)
        .constexpr_int(config.top_k - config.num_shared_topk_slots()).constexpr_int(block_m)
        .constexpr_int(block_n).constexpr_int(next_power_of_two(config.top_k))
        .constexpr_int(1).constexpr_int(1).constexpr_int(experts).constexpr_int(1)
        .constexpr_int(config.scoring_func == "softmax" ? 2 : 0)
        .constexpr_bool(false)     // SQRTSOFTPLUS_LOG1P
        .constexpr_bool(false)     // HAS_SOFTCAP
        .constexpr_bool(config.renormalize) // RENORMALIZE
        .constexpr_bool(config.apply_routed_scaling_factor_on_output) // APPLY_SCALE
        .constexpr_bool(config.correction_bias.defined()) // HAS_BIAS
        .constexpr_bool(false)     // HAS_TOKEN_BIAS
        .constexpr_none()          // BIAS_ALT_TOKEN_ID
        .constexpr_bool(false)     // HAS_PADDING
        .constexpr_bool(false)     // HAS_PACKED
        .constexpr_float(0.0)      // RENORMALIZE_EPSILON
        .constexpr_bool(pdl)  // USE_PDL
        .integer(config.correction_bias.defined() ? config.correction_bias.stride(0) : 0).integer(0).integer(0)  // stride_bias, stride_bias_alt, stride_input_ids
        .integer(logits.stride(0)).integer(logits.stride(1))
        .integer(weights.stride(0)).integer(weights.stride(1))
        .integer(indices.stride(0)).integer(indices.stride(1))
        .integer(0).integer(0);            // stride_pm, stride_pk
    const auto stream = c10::cuda::getCurrentCUDAStream(logits.get_device());
    kernels->launch_triton(
        "_router_triton_kernel", args,
        std::string("{'num_warps': ") + (block_n <= 512 ? "1" : "4") +
            (pdl ? ", 'launch_pdl': True" : "") +
            ", 'debug': False, 'instrumentation_mode': ''}",
        {static_cast<std::uint32_t>((rows + block_m - 1) / block_m), 1, 1},
        reinterpret_cast<CUstream>(stream.stream()));
    if (non_padded) indices.slice(0, *non_padded).fill_(-1);
    return {weights, indices, logits};
  };
}
std::pair<at::Tensor, at::Tensor> sqrtsoftplus_topk(
    const PackageKernels& package,
    const at::Tensor& router_logits, const at::Tensor& correction_bias,
    std::int64_t topk, double routed_scaling_factor, bool sqrtsoftplus_log1p,
    const at::Tensor& correction_bias_alt,const at::Tensor& input_ids,
    std::optional<std::int64_t> bias_alt_token_id,double renormalize_epsilon,
    bool apply_scale) {
  const std::int64_t kExperts = router_logits.dim() == 2 ? router_logits.size(1) : 0;
  if (!router_logits.is_cuda() || router_logits.get_device() != package.device_index() ||
      router_logits.scalar_type() != at::kFloat || router_logits.dim() != 2 ||
      router_logits.size(1) != kExperts || !router_logits.is_contiguous() ||
      !correction_bias.is_cuda() ||
      correction_bias.device() != router_logits.device() ||
      (correction_bias.scalar_type() != at::kBFloat16 &&
       correction_bias.scalar_type() != at::kFloat) ||
      correction_bias.sizes() != at::IntArrayRef({kExperts}) ||
      kExperts <= 0 || topk <= 0 || topk > kExperts || !std::isfinite(routed_scaling_factor) ||
      routed_scaling_factor <= 0.0 || router_logits.size(0) <= 0 ||
      router_logits.size(0) > std::numeric_limits<std::int32_t>::max()) {
    throw std::invalid_argument("invalid sqrtsoftplus router input");
  }
  c10::cuda::CUDAGuard guard(router_logits.device());
  int major = 0;
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor,
                                      package.device_index()));
  const bool pdl = major >= 9;
  const std::int64_t rows = router_logits.size(0);
  if(!std::isfinite(renormalize_epsilon) || renormalize_epsilon<0)
    throw std::invalid_argument("invalid router normalization epsilon");
  const bool token_bias=correction_bias_alt.defined();
  if(token_bias && (!bias_alt_token_id || !input_ids.defined() ||
      correction_bias_alt.device()!=router_logits.device() || !correction_bias_alt.is_contiguous() ||
      correction_bias_alt.sizes()!=correction_bias.sizes() ||
      (correction_bias_alt.scalar_type()!=at::kFloat && correction_bias_alt.scalar_type()!=at::kBFloat16) ||
      input_ids.device()!=router_logits.device() || !input_ids.is_contiguous() ||
      input_ids.sizes()!=at::IntArrayRef({rows}) ||
      (input_ids.scalar_type()!=at::kLong && input_ids.scalar_type()!=at::kInt)))
    throw std::invalid_argument("invalid token-specific sqrtsoftplus correction bias");
  if(!token_bias && (input_ids.defined() || bias_alt_token_id))
    throw std::invalid_argument("token-specific routing requires an alternate bias");
  at::Tensor weights = at::empty(
      {rows, topk}, router_logits.options().dtype(at::kFloat));
  at::Tensor ids = at::empty(
      {rows, topk}, router_logits.options().dtype(at::kInt));
  // moe_fused_gate chooses the CUDA warp router before its Triton path. Package
  // data supplies shapes and exports.
  const KernelArtifactRecord* selected = nullptr;
  for (const auto& artifact : package.manifest().artifacts()) {
    const auto& selectors = artifact.selectors;
    if (!selectors.contains("operation_family") ||
        selectors.at("operation_family") != "moe_route_warp" ||
        selectors.at("scoring") != "sqrtsoftplus") continue;
    if (std::stoll(selectors.at("experts")) == kExperts &&
        std::stoll(selectors.at("routed_top_k")) == topk) {
      if (selected) throw std::runtime_error("ambiguous sqrtsoftplus warp router specialization");
      selected = &artifact;
    }
  }
  const auto bias_layout_ok = [](const at::Tensor& bias) {
    return !bias.defined() || (bias.is_cuda() && bias.is_contiguous() &&
        reinterpret_cast<std::uintptr_t>(bias.data_ptr()) % 16 == 0);
  };
  if (major >= 8 && kExperts >= 128 && kExperts <= 512 &&
      kExperts % 32 == 0 && topk <= 32 && bias_layout_ok(correction_bias) &&
      bias_layout_ok(correction_bias_alt)) {
    if (!selected)
      throw std::invalid_argument("missing sqrtsoftplus warp router specialization for experts=" +
          std::to_string(kExperts) + " top-k=" + std::to_string(topk));
    const auto entry = std::string("fp32_t_") +
        (correction_bias.scalar_type() == at::kFloat ? "fp32_t" : "bf16_t") +
        (token_bias ? "_token_bias" : "");
    const tvm::ffi::Optional<tvm::ffi::Tensor> none;
    const auto optional = [&none](const at::Tensor& value) {
      return value.defined() ? tvm::ffi::Optional<tvm::ffi::Tensor>(tvm_bridge::owning_tensor(value)) : none;
    };
    tvm_ffi_call(package.tvm_function(selected->operation, entry), router_logits.device(),
        router_logits, optional(correction_bias), weights, ids, none, none,
        0, routed_scaling_factor, renormalize_epsilon, true, apply_scale, 1.0, none,
        optional(input_ids), optional(correction_bias_alt), bias_alt_token_id.value_or(0));
    return {std::move(weights), std::move(ids)};
  }
  // moe_fused_gate._router_triton_kernel for DeepSeek V4's sqrtsoftplus gate
  // (SCORING_FUNC 1), one expert group, renormalized and scaled, with the
  // correction bias: BLOCK_N next_power_of_2(N), BLOCK_K next_power_of_2(K),
  // BLOCK_M max(1, min(4, 256 // BLOCK_N)), one warp up to BLOCK_N 512;
  // USE_PDL and launch_pdl when is_arch_support_pdl(). No token-specific
  // correction or packed ids; out_packed_ptr gets a one-int32 placeholder.
  // num_token_non_padded is not passed (HAS_PADDING off): the padded graph rows
  // are routed like real ones.
  const std::int64_t block_n = next_power_of_two(kExperts);
  const std::int64_t block_m = std::max<std::int64_t>(1, std::min<std::int64_t>(4, 256 / block_n));
  const at::Tensor unused_i32 = at::empty({1}, ids.options());
  TritonLaunchArgs args;
  args.pointer(router_logits).pointer(correction_bias);
  if(token_bias)args.pointer(correction_bias_alt).pointer(input_ids);
  else args.none().none();
  args.none()                // num_token_non_padded_ptr
      .pointer(weights).pointer(ids)
      .pointer(unused_i32)   // out_packed_ptr
      .integer(rows).float32(static_cast<float>(routed_scaling_factor)).float32(0.0F)
      .constexpr_int(kExperts).constexpr_int(topk).constexpr_int(topk)
      .constexpr_int(block_m).constexpr_int(block_n).constexpr_int(next_power_of_two(topk))
      .constexpr_int(1).constexpr_int(1).constexpr_int(kExperts).constexpr_int(1)
      .constexpr_int(1)          // SCORING_FUNC sqrtsoftplus
      .constexpr_bool(sqrtsoftplus_log1p) // V4.1 log1p/NaN ranking
      .constexpr_bool(false)     // HAS_SOFTCAP
      .constexpr_bool(true)      // RENORMALIZE
      .constexpr_bool(apply_scale) // APPLY_SCALE (apply_routed_scaling_factor_on_output)
      .constexpr_bool(true)      // HAS_BIAS
      .constexpr_bool(token_bias); // HAS_TOKEN_BIAS
  if(token_bias)args.constexpr_int(*bias_alt_token_id);else args.constexpr_none();
  args.constexpr_bool(false)     // HAS_PADDING
      .constexpr_bool(false)     // HAS_PACKED
      .constexpr_float(renormalize_epsilon) // RENORMALIZE_EPSILON
      .constexpr_bool(pdl)
      .integer(correction_bias.stride(0))  // stride_bias
      .integer(token_bias?correction_bias_alt.stride(0):0)
      .integer(token_bias?input_ids.stride(0):0)
      .integer(router_logits.stride(0)).integer(router_logits.stride(1))
      .integer(weights.stride(0)).integer(weights.stride(1))
      .integer(ids.stride(0)).integer(ids.stride(1))
      .integer(0).integer(0);              // stride_pm, stride_pk
  package.launch_triton("_router_triton_kernel", args,
                std::string("{'num_warps': ") + (block_n <= 512 ? "1" : "4") +
                    (pdl ? ", 'launch_pdl': True" : "") +
                    ", 'debug': False, 'instrumentation_mode': ''}",
                {static_cast<std::uint32_t>((rows + block_m - 1) / block_m), 1, 1},
                reinterpret_cast<CUstream>(c10::cuda::getCurrentCUDAStream(package.device_index()).stream()));
  return {std::move(weights), std::move(ids)};
}

}  // namespace qvac_grid
