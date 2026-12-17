#include "qvac_grid/layers/quantization/fp8.h"
#include "qvac_grid/model_executor/breakable_cuda_graph.h"
#include "qvac_grid/model_executor/forward_context.h"
#include "qvac_grid/model_executor/multi_device_cuda_graph.h"
#include "qvac_grid/kernels/tvm_ffi_bridge.h"
#include "qvac_grid/layers/moe/mxfp4_humming.h"
#include "qvac_grid/layers/moe/checkpoint_weights.h"
#include "qvac_grid/layers/moe/humming_split_input.h"
#include "qvac_grid/layers/moe/humming_grouped_rows.h"
#include "qvac_grid/layers/moe/packed_expert_sum.h"

#include "qvac_grid/kernels/aot_library.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/kernels/triton_specialization.h"

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace qvac_grid {
namespace {

std::int64_t ceil_div(std::int64_t a, std::int64_t b) { return (a + b - 1) / b; }
std::int64_t next_power_of_2(std::int64_t x) {
  std::int64_t p = 1;
  while (p < x) p *= 2;
  return p;
}

// check_and_pad_tensors: pad the last two dimensions with `value` up to
// [rows, columns] (torch.nn.functional.pad; E8M0 pads with 1.0, byte 127).
at::Tensor pad_tail(const at::Tensor& source, std::int64_t rows, std::int64_t columns, int value) {
  if (source.size(1) == rows && source.size(2) == columns) return source.contiguous();
  if (source.size(1) > rows || source.size(2) > columns)
    throw std::invalid_argument("humming: expert tensor exceeds its padded shape");
  at::Tensor result = at::full({source.size(0), rows, columns}, value, source.options());
  result.narrow(1, 0, source.size(1)).narrow(2, 0, source.size(2)).copy_(source);
  return result;
}

// transform_humming_weight_scale (to_apply_on_c False, group scales, no
// MXMMA): transpose to [E, groups, N] and permute each 64 consecutive scales
// by [0, 8, ..., 56] + i.
at::Tensor transform_weight_scale(const at::Tensor& scale_bytes) {
  std::vector<std::int64_t> permutation;
  permutation.reserve(64);
  for (std::int64_t i = 0; i < 8; ++i)
    for (std::int64_t j = 0; j < 8; ++j) permutation.push_back(8 * j + i);
  at::Tensor transposed = scale_bytes.transpose(-1, -2).contiguous();
  const auto shape = transposed.sizes().vec();
  if (transposed.numel() % 64)
    throw std::invalid_argument("humming: weight scale count is not a multiple of 64");
  at::Tensor index = at::tensor(permutation, transposed.options().dtype(at::kLong));
  return transposed.view({-1, 64}).index_select(1, index).contiguous().view(shape);
}

// Heuristic launch configuration of the fused multiply-sum kernel.
struct MulSumConfig {
  std::int64_t block_m, block_k, num_warps, num_stages;
};
MulSumConfig mul_sum_config(std::int64_t num_tokens, std::int64_t size, bool fp32, int major) {
  const bool sm90_plus = major >= 9;
  const bool sm80_before = major < 8;
  std::int64_t block_m;
  if (sm90_plus) {
    if (fp32) block_m = num_tokens <= 4 ? 1 : 2;
    else block_m = num_tokens <= 4 ? 1 : num_tokens <= 128 ? 2 : 4;
  } else if (fp32) {
    block_m = num_tokens <= 4 ? 1 : num_tokens <= 32 ? 2 : 4;
  } else {
    block_m = num_tokens <= 4 ? 1 : num_tokens <= 32 ? 2 : num_tokens <= 128 ? 4
            : num_tokens <= 1024 ? 16 : 8;
  }
  const std::int64_t max_block_k = fp32 ? 256 : (sm80_before || sm90_plus) ? 512 : 1024;
  const std::int64_t block_k = std::max<std::int64_t>(std::min(next_power_of_2(size), max_block_k), 256);
  const std::int64_t total = block_m * block_k;
  std::int64_t warps = fp32 ? std::max<std::int64_t>(8, std::min<std::int64_t>(16, total / 64))
                            : std::max<std::int64_t>(4, std::min<std::int64_t>(16, total / 256));
  std::int64_t stages;
  if (sm80_before) {
    warps = std::min<std::int64_t>(warps, 8);
    stages = 2;
  } else if (sm90_plus) {
    warps = std::min<std::int64_t>(warps, 8);
    stages = total <= 2048 ? 4 : 2;
  } else {
    stages = total <= 2048 ? 4 : 2;
  }
  return {block_m, block_k, warps, stages};
}

std::string mul_sum_options(const MulSumConfig& c) {
  return "{'num_warps': " + std::to_string(c.num_warps) + ", 'num_stages': " +
         std::to_string(c.num_stages) + ", 'debug': False, 'instrumentation_mode': ''}";
}

TritonLaunchArgs mul_sum_args(const at::Tensor& down, const at::Tensor& weights, const at::Tensor& ids,
                              const at::Tensor& output, std::int64_t num_tokens, std::int64_t top_k,
                              std::int64_t size, double routed_scaling_factor, const MulSumConfig& c) {
  TritonLaunchArgs args;
  args.pointer(down).pointer(weights).pointer(output).pointer(ids).none()
      .integer(num_tokens).integer(top_k * size)
      .constexpr_bool(false)  // has_expert_map
      .constexpr_bool(true)   // has_topk_ids
      .constexpr_int(top_k).constexpr_int(size).constexpr_float(routed_scaling_factor)
      .constexpr_int(c.block_m).constexpr_int(c.block_k);
  return args;
}

// act_and_mul_triton(gateup, down_input, {}, activation, swiglu_limit):
// one program per row, BLOCK_SIZE 512, no expert filter.
TritonLaunchArgs activation_args(const at::Tensor& gate_up, const at::Tensor& output,
                                 const std::string& activation, const std::optional<double>& limit) {
  TritonLaunchArgs args;
  args.pointer(gate_up).pointer(output).integer(gate_up.size(1)).none()
      .constexpr_int(1).constexpr_int(512).constexpr_string(activation)
      .constexpr_float(limit.value_or(0.0)).constexpr_bool(limit.has_value())
      .constexpr_bool(false);
  return args;
}
constexpr const char* kActivationOptions = "{'debug': False, 'instrumentation_mode': ''}";

constexpr char kGroupedFinalize[] = "qvac_grid_triton_kernels.qvac_grid.grouped_moe_finalize._finalize_shared";
constexpr int64_t kFinalizeBlock = 512;

TritonLaunchArgs grouped_finalize_args(const at::Tensor& down, const at::Tensor& map,
    const at::Tensor& weights, const at::Tensor& shared, const at::Tensor& output) {
  TritonLaunchArgs args;
  args.pointer(down).pointer(map).pointer(weights).pointer(shared).pointer(output)
      .constexpr_int(down.size(1)).constexpr_int(weights.size(1)).constexpr_int(kFinalizeBlock);
  return args;
}

TritonLaunchArgs permute_rows_args(const at::Tensor& input, const at::Tensor& packed,
                                   const at::Tensor& map, const at::Tensor& ids,
                                   std::int64_t top_k, std::int64_t hidden) {
  TritonLaunchArgs a;
  a.pointer(input).pointer(packed).pointer(map).pointer(ids).none()
      .integer(top_k).integer(hidden).constexpr_int(512);
  return a;
}

TritonLaunchArgs packed_activation_args(const at::Tensor& input, const at::Tensor& output,
                                        const at::Tensor& valid, const MoeRunnerConfig& config) {
  TritonLaunchArgs a;
  a.pointer(input).pointer(output).integer(input.size(1)).pointer(valid)
      .constexpr_int(1).constexpr_int(512).constexpr_string(config.activation)
      .constexpr_float(config.swiglu_limit.value_or(0.0)).constexpr_bool(config.swiglu_limit.has_value())
      .constexpr_bool(true);
  return a;
}

int device_major(int device) {
  int major = 0;
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device));
  return major;
}

}  // namespace

Mxfp4HummingMoEMethod::Mxfp4HummingMoEMethod(Format format) : format_(format) {}
Mxfp4HummingMoEMethod::~Mxfp4HummingMoEMethod() = default;

void Mxfp4HummingMoEMethod::create_weights(FusedMoE& layer) {
  const auto& binding = layer.method_config();
  quantize_activations_ = binding.activation_dtype == at::kFloat8_e4m3fn;
  if (format_ == Format::nvfp4) {
    Nvfp4MoeWeights w = binding.nvfp4;
    if (!w.w13.defined() && binding.source) {
      // ModelOpt per-expert projections of a checkpoint source.
      const auto& c = layer.config();
      w = bind_nvfp4_expert_source(*binding.source, c.num_experts, c.num_local_experts);
      if (binding.source->weights) {
        registry_ = binding.source->weights;
        registry_prefix_ = binding.source->prefix;
      }
    }
    TORCH_CHECK(w.w13.defined() && w.w2.defined() && w.s13.defined() && w.s2.defined() &&
                w.g13.defined() && w.g2.defined(), "NVFP4 Humming: expert weights are not bound");
    TORCH_CHECK(!quantize_activations_ && w.s13.scalar_type() == at::kFloat8_e4m3fn &&
                w.s2.scalar_type() == at::kFloat8_e4m3fn, "NVFP4 Humming requires E4M3 scales and BF16 input");
    const auto experts = layer.config().num_local_experts;
    TORCH_CHECK(w.g13.scalar_type() == at::kFloat && w.g2.scalar_type() == at::kFloat &&
                w.g2.sizes() == at::IntArrayRef({experts}), "invalid NVFP4 Humming global scales");
    TORCH_CHECK(w.g13.sizes() == at::IntArrayRef({experts, 2}) || w.g13.sizes() == w.g2.sizes(),
                "invalid NVFP4 Humming gate/up global scales");
    layer.w13_weight = w.w13;
    layer.w2_weight = w.w2;
    layer.w13_weight_scale = w.s13;
    layer.w2_weight_scale = w.s2;
    layer.w13_weight_scale_2 = global13_ = w.g13;
    layer.w2_weight_scale_2 = global2_ = w.g2;
    layer.w13_input_scale = w.input13;
    layer.w2_input_scale = w.input2;
    weights_ = {w.w13, w.w2, w.s13, w.s2};
  } else {
    weights_ = binding.mxfp4;
  }
  kernels_ = binding.kernels;
  config_ = layer.config();
  const auto& c = config_;
  if (!kernels_)
    throw std::invalid_argument("Humming MoE needs the package's runtime-compile kernels");
  if (!kernels_->runtime_compile_enabled())
    throw std::invalid_argument("Humming MoE needs a package that compiles kernels at run time");
  if (!c.is_gated || c.apply_router_weight_on_input || c.num_fused_shared_experts ||
      (c.activation != "silu" && c.activation != "gelu") ||
      c.hidden_size <= 0 || c.intermediate_size_per_partition <= 0 || c.top_k <= 0)
    throw std::invalid_argument("Humming MoE: unsupported activation, routing or expert partition");
  device_ = kernels_->device_index();
  cudaDeviceProp properties{};
  C10_CUDA_CHECK(cudaGetDeviceProperties(&properties, device_));
  device_name_ = properties.name;
  l2_cache_bytes_ = properties.l2CacheSize;
  // The indexed path aligns with sgl_kernel.moe_align_block_size
  // (ignore_invalid_expert=True), a LibTorch operator of the package.
  const KernelArtifactRecord* record = nullptr;
  for (const auto& artifact : kernels_->manifest().artifacts())
    if (artifact.abi_kind == "c10_dispatcher")
      for (const auto& entry : artifact.entrypoints)
        if (entry == "sgl_kernel::moe_align_block_size") record = &artifact;
  if (!record)
    throw std::invalid_argument("Humming MoE: the package has no sgl_kernel::moe_align_block_size");
  c10_library_ = std::shared_ptr<AotLibrary>(kernels_->package()->load_c10_dispatcher(*record));
  align_op_ = c10::Dispatcher::singleton().findSchemaOrThrow("sgl_kernel::moe_align_block_size", "");
  // Gated SiLU without a clamp runs sgl_kernel::silu_and_mul from the same
  // operator library.
  if (c.activation == "silu" && !c.swiglu_limit) {
    if (std::find(record->entrypoints.begin(), record->entrypoints.end(),
                  "sgl_kernel::silu_and_mul") == record->entrypoints.end())
      throw std::invalid_argument("Humming MoE: the package has no sgl_kernel::silu_and_mul for unclamped SiLU");
    silu_and_mul_op_ = c10::Dispatcher::singleton().findSchemaOrThrow("sgl_kernel::silu_and_mul", "");
  }
}

std::string Mxfp4HummingMoEMethod::plan_entry(const char* sublayer, std::int64_t shape_n,
                                              std::int64_t shape_k, bool channel_global) const {
  // prepare_humming_moe_layer: w13 is (2 * intermediate, hidden), w2 is
  // (hidden, intermediate); num_experts is the layer's local experts.
  std::string name;
  for (const char ch : device_name_) {
    if (ch == '"' || ch == '\\') name.push_back('\\');
    name.push_back(ch);
  }
  const bool indexed = config_.num_local_experts == config_.num_experts;
  return std::string("{\"quant_method\":\"") + (global2_.defined() ? "nvfp4" : "mxfp4") +
         "\"" + (channel_global ? ",\"channel_global\":true" : "") + ",\"sublayer\":\"" + sublayer +
         "\",\"shape_n\":" + std::to_string(shape_n) + ",\"shape_k\":" + std::to_string(shape_k) +
         ",\"activation_bits\":" + (quantize_activations_ ? "8" : "16") +
         ",\"input_top_k\":" + std::to_string(config_.top_k) +
         ",\"input_activation\":\"" + config_.activation + "\"" +
         ",\"input_limit\":" + (config_.swiglu_limit ? std::to_string(*config_.swiglu_limit) : "null") +
         ",\"fuse_down\":" + ((config_.activation=="silu" && (indexed || config_.intermediate_size_per_partition%128==0)) ? "true" : "false") +
         ",\"num_experts\":" + std::to_string(config_.num_local_experts) +
         ",\"param_dtype\":\"bfloat16\",\"has_bias\":false,\"gemm_type\":\"" + (indexed ? "indexed" : "grouped_contiguous") + "\","
         "\"use_f16_accum\":false,\"device_name\":\"" + name + "\"}";
}

void Mxfp4HummingMoEMethod::process_weights_after_loading(FusedMoE& layer) {
  // The MXFP4 schema views the packed bytes as int32 and the scales as E8M0,
  // pads N/K to the release's multiples, repacks the weight with the
  // release's kernel and lays out the scales.
  const auto& c = config_;
  const std::int64_t experts = c.num_local_experts, hidden = c.hidden_size;
  const std::int64_t intermediate = c.intermediate_size_per_partition;
  const auto group_size = global2_.defined() ? 16 : 32;
  if (weights_.w13.dim() != 3 || weights_.w2.dim() != 3 || weights_.s13.dim() != 3 ||
      weights_.s2.dim() != 3 || weights_.w13.element_size() != 1 || weights_.w2.element_size() != 1 ||
      weights_.w13.sizes() != at::IntArrayRef({experts, 2 * intermediate, hidden / 2}) ||
      weights_.w2.sizes() != at::IntArrayRef({experts, hidden, intermediate / 2}) ||
      weights_.s13.sizes() != at::IntArrayRef({experts, 2 * intermediate, hidden / group_size}) ||
      weights_.s2.sizes() != at::IntArrayRef({experts, hidden, ceil_div(intermediate, group_size)}) ||
      hidden % group_size || intermediate % 8)
    throw std::invalid_argument("Humming MoE: invalid logical expert weight shapes");
  c10::cuda::CUDAGuard guard(device_);
  if (c.num_local_experts != c.num_experts) {
    (void)kernels_->tvm_function("moe_permute_prepare", "moe_permute_prepare");
    if (kernels_->has_module("route_permute_prepare")) {
      route_permute_prepare_ = reinterpret_cast<void*>(
          kernels_->tvm_function("route_permute_prepare", "route_permute_prepare"));
      route_permute_mapped_ = reinterpret_cast<void*>(
          kernels_->tvm_function("route_permute_prepare", "route_permute_prepare_mapped"));
      route_permute_wide_ = reinterpret_cast<void*>(
          kernels_->tvm_function("route_permute_prepare", "route_permute_prepare_e256"));
    }
  }
  // Checkpoint loading fills both halves before their scale layout is selected.
  if (global13_.defined() && global13_.dim() == 2) {
    auto gate = global13_.select(1, 0);
    if (gate.equal(global13_.select(1, 1))) global13_ = gate.contiguous();
  }
  const bool channel_global = global13_.defined() && global13_.dim() == 2;
  w13_ = std::make_unique<humming::HummingGemm>(
      kernels_->humming_plan(plan_entry("w13", 2 * intermediate, hidden, channel_global)), device_);
  if (channel_global) {
    // Preserve independent gate and up globals as a channel scale in the
    // epilogue. Its 32-channel permutation is the same as a packed bias.
    auto channels = global13_.unsqueeze(-1).expand({experts, 2, intermediate})
                        .reshape({experts, 2 * intermediate}).to(at::kBFloat16);
    channels = at::constant_pad_nd(channels, {0, w13_->shape_n() - 2 * intermediate}, 0);
    global13_ = channels.view({-1, 4, 4, 2}).transpose(1, 2).contiguous().view({experts, w13_->shape_n()});
  }
  w2_ = std::make_unique<humming::HummingGemm>(
      kernels_->humming_plan(plan_entry("w2", hidden, quantize_activations_ ? ceil_div(intermediate,128)*128 : intermediate)), device_);
  const auto prepare = [this](const humming::HummingGemm& gemm, at::Tensor weight, at::Tensor scale,
                          at::Tensor& weight_out, at::Tensor& scale_out, at::Tensor& secondary) {
    const std::int64_t n = gemm.shape_n(), k = gemm.shape_k(), group = gemm.weight_scale_group_size();
    at::Tensor packed = pad_tail(weight.view(at::kInt), n, k / 8, 0);
    weight.reset();
    if (!quantize_activations_) {
      weight_out = gemm.repack_weight(packed);
      auto bytes = pad_tail(scale.view(at::kByte), n, k / group, global2_.defined() ? 0 : 127);
      scale_out = transform_weight_scale(bytes).view(scale.scalar_type());
      return;
    }
    auto raw=scale.view(at::kByte);
    if(raw.size(2)<k/group){
      auto tail=raw.amax(-1,true).expand({raw.size(0),raw.size(1),k/group-raw.size(2)});
      raw=at::cat({raw,tail},2);
    }
    auto bytes=pad_tail(raw,n,k/group,127);
    auto flat=bytes.flatten(1);
    auto maximum=flat.amax(-1,true);
    auto minimum=at::maximum(flat.amin(-1,true).to(at::kInt),maximum.to(at::kInt)-11).to(at::kByte);
    auto adjusted=at::maximum(flat,minimum);
    auto delta=(adjusted-flat).contiguous();
    gemm.preprocess_weight(packed,delta);
    weight_out=gemm.repack_weight(packed);
    bytes=(adjusted-minimum+1).view_as(bytes);
    // Tensor E8M0 scale divided by two (signed exponent via ldexp).
    auto exponent=minimum.flatten().to(at::kInt);
    auto bits=at::bitwise_left_shift(exponent-1,23);
    bits.masked_fill_(exponent==0,0x00200000);
    bits.masked_fill_(exponent==1,0x00400000);
    secondary=bits.view(at::kFloat);
    scale_out = transform_weight_scale(bytes).view(at::kFloat8_e8m0fnu);
  };
  Mxfp4MoeWeights source = std::move(weights_);
  weights_ = {};  // consumed loader tensors must not retain a second expert copy
  prepare(*w13_, std::move(source.w13), std::move(source.s13), w13_weight_, w13_scale_,weights_.s13);
  prepare(*w2_, std::move(source.w2), std::move(source.s2), w2_weight_, w2_scale_,weights_.s2);
  layer.w13_weight = w13_weight_;
  layer.w13_weight_scale = w13_scale_;
  layer.w2_weight = w2_weight_;
  layer.w2_weight_scale = w2_scale_;
  if (registry_) {
    // The registry keeps aliases to the prepared storage, not a second
    // checkpoint-layout copy of the experts.
    layer.w13_weight_scale_2 = global13_;
    layer.w2_weight_scale_2 = global2_;
    alias_prepared_experts(*registry_, registry_prefix_, layer);
    registry_ = nullptr;
  }
  // prepare_humming_moe_layer: one int32[1024] stream-K lock buffer per layer.
  locks_ = at::zeros({1024}, w13_weight_.options().dtype(at::kInt));
}

void Mxfp4HummingMoEMethod::create_moe_runner(FusedMoE& layer, const MoeRunnerConfig& config) {
  config_ = config;
  MoeRunnerFunctions functions;
  functions.fused = [this](const StandardDispatchOutput& input, const MoeQuantInfo&,
                           const MoeRunnerConfig&) {
    const auto& topk = std::get<StandardTopKOutput>(input.topk_output);
    return run_experts(input.hidden_states, topk.topk_weights, topk.topk_ids, input.defer_finalize,
                       input.local_expert_table);
  };
  (void)layer;
  runner_ = std::make_unique<MoeRunner>("humming", config, std::move(functions));
}

StandardCombineInput Mxfp4HummingMoEMethod::apply(FusedMoE&, const StandardDispatchOutput& input) {
  if (input.hidden_states.scalar_type() != at::kBFloat16)
    throw std::invalid_argument("Humming MoE: BF16 activations required");
  return runner_->run(input, MoeQuantInfo{});
}

void Mxfp4HummingMoEMethod::prepare_kernels(FusedMoE&, std::int64_t max_tokens) {
  // The humming GEMMs of every tuning interval compiled with the plan. The
  // Triton keys depend only on the hidden sizes and, for moe_fused_mul_sum,
  // on the token count's integer class and block heuristic.
  if (max_tokens <= 0) return;
  const std::int64_t top_k = config_.top_k, hidden = config_.hidden_size;
  const std::int64_t intermediate = config_.intermediate_size_per_partition;
  if (!silu_and_mul_op_) {
    const at::Tensor gate_up = triton_key_tensor(at::kBFloat16, {1, 2 * intermediate});
    const at::Tensor output = triton_key_tensor(at::kBFloat16, {1, intermediate});
    TritonLaunchArgs args = activation_args(gate_up, output, config_.activation, config_.swiglu_limit);
    kernels_->prepare_triton("act_and_mul_kernel", args.key(kActivationOptions));
  }
  {
    auto x = triton_key_tensor(at::kBFloat16, {1,hidden});
    auto gate = triton_key_tensor(at::kBFloat16, {1,2*intermediate});
    auto id = triton_key_tensor(at::kInt, {1,top_k});
    kernels_->prepare_triton("deepep_permute_triton_kernel", permute_rows_args(x,x,id,id,top_k,hidden).key(kActivationOptions));
    kernels_->prepare_triton("act_and_mul_kernel", packed_activation_args(gate,x,id,config_).key(kActivationOptions));
    prepare_packed_expert_sum(*kernels_, hidden, top_k, max_tokens);
  }
  const int major = device_major(device_);
  std::set<std::string> keys;
  for (const std::int64_t tokens : {std::int64_t{1}, std::int64_t{2}, std::int64_t{3}, std::int64_t{4},
                                    std::int64_t{5}, std::int64_t{16}, std::int64_t{17}, std::int64_t{112},
                                    std::int64_t{127}, std::int64_t{128}, std::int64_t{129},
                                    std::int64_t{144}, max_tokens}) {
    if (tokens > max_tokens) continue;
    const MulSumConfig c = mul_sum_config(tokens, hidden, false, major);
    const at::Tensor down = triton_key_tensor(at::kBFloat16, {tokens, top_k, hidden});
    const at::Tensor weights = triton_key_tensor(at::kFloat, {tokens, top_k});
    const at::Tensor ids = triton_key_tensor(at::kInt, {tokens, top_k});
    const at::Tensor output = triton_key_tensor(at::kBFloat16, {tokens, hidden});
    TritonLaunchArgs args = mul_sum_args(down, weights, ids, output, tokens, top_k, hidden,
                                         config_.routed_scaling_factor.value_or(1.0), c);
    const std::string key = args.key(mul_sum_options(c));
    if (keys.insert(key).second) kernels_->prepare_triton("moe_fused_mul_sum_kernel", key);
  }
}

Mxfp4HummingMoEMethod::Alignment Mxfp4HummingMoEMethod::align(const at::Tensor& topk_ids,
                                                               std::int64_t block) const {
  // triton_utils.moe_align_block_size(..., ignore_invalid_expert=True): the
  // sgl_kernel operator with the +1 bucket count and padded sorted ids.
  const std::int64_t experts = config_.num_local_experts;
  const std::int64_t numel = topk_ids.numel();
  std::int64_t padded = numel < experts + 1 ? numel * block : numel + (experts + 1) * (block - 1);
  padded = (padded + 3) / 4 * 4;
  const auto options = topk_ids.options().dtype(at::kInt);
  Alignment result{at::empty({padded}, options), at::empty({ceil_div(padded, block)}, options),
                   at::empty({1}, options)};
  at::Tensor cumsum = at::empty({experts + 2}, options);
  std::vector<c10::IValue> stack{topk_ids, experts + 1, block, result.sorted_ids, result.expert_ids,
                                 result.num_tokens_padded, cumsum, true, true};
  align_op_->callBoxed(&stack);
  return result;
}

void Mxfp4HummingMoEMethod::activation(const at::Tensor& gate_up, at::Tensor& output) const {
  // Unclamped SiLU: sgl_kernel::silu_and_mul over the logical gate/up
  // columns.
  if (silu_and_mul_op_) {
    const auto width = 2 * output.size(-1);
    const at::Tensor input = gate_up.size(-1) == width ? gate_up : gate_up.narrow(-1, 0, width).contiguous();
    std::vector<c10::IValue> stack{output, input};
    silu_and_mul_op_->callBoxed(&stack);
    return;
  }
  // The Triton act_and_mul with the SwiGLU clamp.
  if (!config_.swiglu_limit || config_.activation != "silu")
    throw std::invalid_argument("Humming MoE: only SiLU with swiglu_limit (the "
                                "act_and_mul_triton path) is supported");
  TritonLaunchArgs args = activation_args(gate_up, output, config_.activation, config_.swiglu_limit);
  const auto stream = c10::cuda::getCurrentCUDAStream(device_);
  kernels_->launch_triton("act_and_mul_kernel", args, kActivationOptions,
                          {static_cast<std::uint32_t>(output.size(0)), 1, 1},
                          reinterpret_cast<CUstream>(stream.stream()));
}

void Mxfp4HummingMoEMethod::fused_mul_sum(const at::Tensor& down, const at::Tensor& topk_weights,
                                          const at::Tensor& topk_ids, at::Tensor& output) const {
  const std::int64_t tokens = down.size(0), top_k = down.size(1), size = down.size(2);
  const MulSumConfig c = mul_sum_config(tokens, size, down.element_size() > 2, device_major(device_));
  TritonLaunchArgs args = mul_sum_args(down, topk_weights, topk_ids, output, tokens, top_k, size,
                                       config_.routed_scaling_factor.value_or(1.0), c);
  const auto stream = c10::cuda::getCurrentCUDAStream(device_);
  kernels_->launch_triton("moe_fused_mul_sum_kernel", args, mul_sum_options(c),
                          {static_cast<std::uint32_t>(ceil_div(size, c.block_k)),
                           static_cast<std::uint32_t>(ceil_div(tokens, c.block_m)), 1},
                          reinterpret_cast<CUstream>(stream.stream()));
}

at::Tensor Mxfp4HummingMoEMethod::indexed_forward(const at::Tensor& hidden,
    const at::Tensor& weights, const at::Tensor& ids) const {
  const auto slots = ids.numel();
  const auto top_k = ids.size(1);
  const auto up_block = w13_->kernel_data(slots).block_shape_m;
  const auto down_block = w2_->kernel_data(slots).block_shape_m;
  const auto up_order = align(ids, up_block);
  const auto down_order = up_block == down_block ? up_order : align(ids, down_block);

  auto project = [&](const humming::HummingGemm& gemm, const at::Tensor& input,
                     const Alignment& order, bool gate) {
    humming::GemmOperands operands;
    if (quantize_activations_) {
      auto [quantized, scales] = gemm.quantize_input(input, {}, {}, input.size(0));
      operands.a = std::move(quantized);
      operands.as = std::move(scales);
      operands.bs2 = gate ? weights_.s13 : weights_.s2;
    } else {
      operands.a = input;
      if (global2_.defined()) operands.bs2 = gate ? global13_ : global2_;
    }
    operands.b = gate ? w13_weight_ : w2_weight_;
    operands.bs = gate ? w13_scale_ : w2_scale_;
    operands.locks = locks_;
    operands.sorted_ids = order.sorted_ids;
    operands.expert_ids = order.expert_ids;
    operands.num_tokens_padded = order.num_tokens_padded;
    operands.top_k = gate ? top_k : 1;
    operands.valid_shape_m = slots;
    return gemm.launch(std::move(operands));
  };

  auto gate_up = project(*w13_, hidden, up_order, true);
  const auto intermediate = config_.intermediate_size_per_partition;
  at::Tensor down_input = gate_up;
  if (!quantize_activations_) {
    down_input = at::empty({slots, intermediate}, hidden.options());
    activation(gate_up, down_input);
  } else if (config_.activation == "silu") {
    down_input = humming_split_input(gate_up, intermediate, w2_->shape_k());
  } else {
    auto activated = at::empty({slots, intermediate}, hidden.options());
    activation(gate_up.narrow(1, 0, 2 * intermediate).contiguous(), activated);
    const auto pad = w2_->shape_k() - intermediate;
    down_input = pad ? at::constant_pad_nd(activated, {0, pad}, 0) : activated;
  }
  auto down = project(*w2_, down_input, down_order, false);
  auto output = at::empty_like(hidden);
  fused_mul_sum(down.view({hidden.size(0), top_k, hidden.size(1)}), weights, ids, output);
  return output;
}

at::Tensor Mxfp4HummingMoEMethod::forward(const at::Tensor& hidden, const at::Tensor& weights,
                                          const at::Tensor& ids) const {
  return run_experts(hidden, weights, ids, false).hidden_states;
}

bool Mxfp4HummingMoEMethod::maps_local_experts(std::int64_t slots) const {
  // The mapped route launch covers the sizes of the one-launch route
  // permutation. Only the quantized grouped path never reads the local IDs
  // again: its projections and the deferred finalize take the permutation.
  return route_permute_mapped_ && quantize_activations_ && config_.num_local_experts < config_.num_experts &&
         slots > 32 && slots <= 4096 && config_.num_local_experts <= 64;
}

StandardCombineInput Mxfp4HummingMoEMethod::run_experts(const at::Tensor& hidden_states, const at::Tensor& topk_weights,
                                          const at::Tensor& topk_ids_in, bool defer_finalize,
                                          const at::Tensor& table) const {
  if (!w13_ || !w2_) throw std::logic_error("Humming MoE weights are not processed");
  const at::Tensor hidden = hidden_states.view({-1, hidden_states.size(-1)});
  if (hidden.size(0) == 0) return {at::empty_like(hidden)};
  const at::Tensor topk_ids = topk_ids_in.scalar_type() == at::kInt ? topk_ids_in : topk_ids_in.to(at::kInt);
  if (config_.num_local_experts == config_.num_experts)
    return {indexed_forward(hidden, topk_weights, topk_ids)};
  // A captured grouped launch sizes its intermediates for every route slot,
  // which the graph pool keeps. Above the L2 estimate a breakable prefill
  // graph instead runs the grouped launch eagerly on each replay's exact
  // local routes and keeps only the output.
  if (!defer_finalize && !table.defined() && BreakableCudaGraph::active() && has_forward_context() &&
      get_forward_context().is_prefill &&
      expert_parallel_packs_prefill(config_, topk_ids.numel(), hidden.element_size(), l2_cache_bytes_)) {
    auto output = at::empty_like(hidden);
    (void)BreakableCudaGraph::eager({hidden, topk_weights, topk_ids, output},
        [this](const BreakableCudaGraph::Tensors& args) {
          (void)grouped_experts(args[0], args[1], args[2], false, {}, args[3]);
          return BreakableCudaGraph::Tensors{};
        }, true);
    return {output};
  }
  return grouped_experts(hidden, topk_weights, topk_ids, defer_finalize, table, {});
}

StandardCombineInput Mxfp4HummingMoEMethod::grouped_experts(const at::Tensor& hidden,
    const at::Tensor& topk_weights, const at::Tensor& topk_ids, bool defer_finalize,
    const at::Tensor& table, const at::Tensor& destination) const {
  const std::int64_t tokens = hidden.size(0), hidden_size = hidden.size(1);
  const std::int64_t top_k = topk_ids.size(1);
  const std::int64_t intermediate = config_.intermediate_size_per_partition;
  const auto options = hidden.options();
  const auto int_options = topk_ids.options().dtype(at::kInt);
  const auto experts = config_.num_local_experts;
  const auto slots = topk_ids.numel();
  // The grouped dispatch sorts local IDs once, then builds the expert
  // offsets and the inverse permutation from the same sorted rows. For a
  // decode-sized batch the package's route permutation kernel writes the
  // same offsets and permutation in one launch (up to 4096 slots and 64
  // local experts, or 2048 slots and 256); 32 slots or fewer keep the sort,
  // which is not a stable one at that size.
  auto offsets = at::empty({experts + 1}, int_options);
  auto output_map = at::empty({slots}, int_options);
  const auto scale = config_.routed_scaling_factor.value_or(1.0);
  // With the dispatcher's table the same launch also gathers the local IDs
  // and scales the route weights.
  at::Tensor scaled;
  if (table.defined()) {
    if (!defer_finalize || !maps_local_experts(slots) || topk_weights.scalar_type() != at::kFloat ||
        table.scalar_type() != at::kInt || table.dim() != 1)
      throw std::logic_error("Humming MoE: mapped route launch outside its deferred grouped path");
    const auto flat = topk_ids.contiguous().flatten();
    const auto weights = topk_weights.contiguous().flatten();
    scaled = at::empty_like(topk_weights, at::MemoryFormat::Contiguous);
    auto scaled_flat = scaled.flatten();
    tvm_bridge::DlView ids_view(flat), table_view(table), weights_view(weights), scaled_view(scaled_flat);
    tvm_bridge::DlView offsets_view(offsets), map_view(output_map);
    tvm_bridge::StreamScope scope(hidden.device());
    tvm::ffi::Function::InvokeExternC(
        nullptr, reinterpret_cast<TVMFFISafeCallType>(route_permute_mapped_),
        ids_view.view(), table_view.view(), weights_view.view(), scaled_view.view(),
        offsets_view.view(), map_view.view(), experts, scale);
  } else if (void* fused = slots <= 32 ? nullptr
                         : slots <= 4096 && experts <= 64 ? route_permute_prepare_
                         : slots <= 2048 && experts <= 256 ? route_permute_wide_
                                                           : nullptr) {
    const auto flat = topk_ids.contiguous().flatten();
    tvm_bridge::DlView ids_view(flat), offsets_view(offsets), map_view(output_map);
    tvm_bridge::StreamScope scope(hidden.device());
    tvm::ffi::Function::InvokeExternC(
        nullptr, reinterpret_cast<TVMFFISafeCallType>(fused),
        ids_view.view(), offsets_view.view(), map_view.view(), experts);
  } else {
    auto [sorted, order] = at::sort(topk_ids.flatten());
    tvm_bridge::DlView ids_view(sorted), order_view(order);
    tvm_bridge::DlView offsets_view(offsets), map_view(output_map);
    tvm_bridge::StreamScope scope(hidden.device());
    tvm::ffi::Function::InvokeExternC(
        nullptr, kernels_->tvm_function("moe_permute_prepare", "moe_permute_prepare"),
        ids_view.view(), order_view.view(), offsets_view.view(), map_view.view(),
        experts, false, experts < config_.num_experts);
  }
  auto count = offsets.narrow(0, experts, 1);
  // Down consumes the quantized activation. Its BF16 output may therefore
  // overwrite the gate/up output once quantization has run on this stream.
  const auto output_width = [](const humming::HummingGemm& projection) {
    return projection.shape_n() - projection.pad_shape_n();
  };
  // Eager EP has the complete permutation. The last offset counts the
  // local destinations, including multiple routes from the same token.
  // Graphs require fixed allocation sizes and never read the counter back;
  // a breakable graph's eager launch (a defined destination) always does.
  std::optional<std::int64_t> exact_rows;
  if (experts < config_.num_experts && (destination.defined() || !get_is_capture_mode())) {
    cudaStreamCaptureStatus capture;
    C10_CUDA_CHECK(cudaStreamIsCapturing(c10::cuda::getCurrentCUDAStream(device_), &capture));
    if (capture == cudaStreamCaptureStatusNone) {
      const auto packed_rows = count.item<int32_t>();
      TORCH_CHECK(packed_rows >= 0 && packed_rows <= slots, "invalid local Humming route count");
      if (packed_rows == 0) {
        if (defer_finalize)
          return {{}, DeferredFinalizeOutput{hidden.narrow(0, 0, 0), topk_weights, output_map.view_as(topk_ids), top_k}};
        if (destination.defined()) return {destination.zero_()};
        return {at::zeros_like(hidden)};
      }
      exact_rows = packed_rows;
    } else if (destination.defined()) {
      throw std::logic_error("Humming MoE: exact-route launch inside stream capture");
    }
  }
  const auto packed_rows = exact_rows.value_or(slots);
  const auto valid = humming_grouped_rows(slots, config_.num_experts / experts, exact_rows);
  const auto stream = reinterpret_cast<CUstream>(c10::cuda::getCurrentCUDAStream(device_).stream());
  const auto capacity = packed_rows * std::max(output_width(*w13_), output_width(*w2_));
  auto projection_output = at::empty({capacity}, options);
  auto project = [&](const humming::HummingGemm& projection, const at::Tensor& input,
                     const at::Tensor& weight, const at::Tensor& scale, const at::Tensor& scatter) {
    humming::GemmOperands operands;
    const bool gate = &projection == w13_.get();
    if (quantize_activations_) {
      auto [quantized, scales] = projection.quantize_input(input, count, scatter, packed_rows);
      operands.a = std::move(quantized);
      operands.as = std::move(scales);
      operands.bs2 = gate ? weights_.s13 : weights_.s2;
    } else {
      if (gate) {
        operands.a = at::empty({packed_rows, hidden_size}, options);
        auto args = permute_rows_args(input, operands.a, scatter, topk_ids, top_k, hidden_size);
        kernels_->launch_triton("deepep_permute_triton_kernel", args, kActivationOptions,
                                {static_cast<unsigned>(tokens), 1, 1}, stream);
      } else {
        operands.a = input;
      }
      if (global2_.defined()) operands.bs2 = gate ? global13_ : global2_;
    }
    const auto width = output_width(projection);
    operands.c = projection_output.narrow(0, 0, packed_rows * width).view({packed_rows, width});
    operands.b = weight;
    operands.bs = scale;
    operands.expert_layout = offsets;
    operands.locks = locks_;
    operands.valid_shape_m = valid;
    return projection.launch(std::move(operands));
  };
  auto gate_up = project(*w13_, hidden, w13_weight_, w13_scale_, output_map.view_as(topk_ids));
  at::Tensor input = gate_up;
  if (!quantize_activations_ || config_.activation != "silu" || intermediate % 128 != 0) {
    auto activated = at::empty({packed_rows, intermediate}, options);
    // Packed gate/up rows can have trailing N padding. The activation
    // kernel derives its input and output strides from the supplied width.
    auto logical = gate_up.narrow(1, 0, 2 * intermediate).contiguous();
    activation(logical,activated);
    const auto padding = quantize_activations_ ? w2_->shape_k() - intermediate : 0;
    input = padding ? at::constant_pad_nd(activated,{0,padding},0) : activated;
  }
  auto down = project(*w2_, input, w2_weight_, w2_scale_, {});
  auto weights = scaled.defined() ? scaled : scale == 1.0 ? topk_weights : topk_weights.mul(scale);
  if (defer_finalize)
    return {{}, DeferredFinalizeOutput{down, weights, output_map.view_as(topk_ids), top_k}};
  auto output = destination.defined() ? destination : at::empty_like(hidden);
  sum_packed_expert_rows(*kernels_, down, output_map.view_as(topk_ids), topk_ids, weights, 1.0f, output);
  return {output};
}

void Mxfp4HummingMoEMethod::prepare_grouped_finalize(const PackageKernels& kernels,
    std::int64_t hidden, std::int64_t top_k) {
  auto x = triton_key_tensor(at::kBFloat16, {1, hidden});
  auto map = triton_key_tensor(at::kInt, {1, top_k});
  auto weights = triton_key_tensor(at::kFloat, {1, top_k});
  kernels.prepare_triton(kGroupedFinalize, grouped_finalize_args(x, map, weights, x, x).key(kActivationOptions));
}

at::Tensor Mxfp4HummingMoEMethod::finalize_deferred(const DeferredFinalizeOutput& parts,
                                                    const at::Tensor& shared) {
  return finalize_deferred_into(parts, shared, at::Tensor{});
}

at::Tensor Mxfp4HummingMoEMethod::finalize_deferred_into(const DeferredFinalizeOutput& parts,
                                                         const at::Tensor& shared,
                                                         const at::Tensor& destination) {
  const auto& weights = parts.expert_weights;
  const auto& map = parts.expanded_idx_to_permuted_idx;
  const auto& down = parts.gemm2_out;
  const auto rows = weights.size(0), width = config_.hidden_size;
  if (weights.sizes() != at::IntArrayRef({rows, config_.top_k}) || map.sizes() != weights.sizes() ||
      shared.sizes() != at::IntArrayRef({rows, width}) || down.dim() != 2 || down.size(1) != width ||
      weights.scalar_type() != at::kFloat || map.scalar_type() != at::kInt ||
      shared.scalar_type() != at::kBFloat16 || down.scalar_type() != shared.scalar_type() ||
      !shared.is_cuda() || shared.get_device() != device_ || down.device() != shared.device() ||
      weights.device() != shared.device() || map.device() != shared.device() ||
      !weights.is_contiguous() || !map.is_contiguous() || !down.is_contiguous() || !shared.is_contiguous())
    throw std::invalid_argument("invalid grouped Humming shared finalize operands");
  if (destination.defined() && (destination.sizes() != shared.sizes() ||
      destination.scalar_type() != shared.scalar_type() || destination.device() != shared.device() ||
      !destination.is_contiguous()))
    throw std::invalid_argument("grouped Humming finalize destination must be contiguous and match the shared output");
  auto output = destination.defined() ? destination : at::empty_like(shared);
  if (down.size(0) == 0) return at::add_out(output, shared, at::zeros_like(shared));
  if (!rows) return output;
  auto args = grouped_finalize_args(down, map, weights, shared, output);
  kernels_->launch_triton(kGroupedFinalize, args, kActivationOptions,
      {static_cast<unsigned>(rows), static_cast<unsigned>(ceil_div(width,kFinalizeBlock)), 1},
      reinterpret_cast<CUstream>(c10::cuda::getCurrentCUDAStream(device_).stream()));
  return output;
}

}  // namespace qvac_grid
