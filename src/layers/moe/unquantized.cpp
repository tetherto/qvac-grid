#include "qvac_grid/layers/moe/unquantized.h"
#include "qvac_grid/layers/moe/trtllm_moe_common.h"
#include "qvac_grid/model_executor/runtime_options.h"
#include "qvac_grid/kernels/tvm_ffi_call.h"
#include <ATen/core/dispatch/Dispatcher.h>
#include <ATen/DLConvertor.h>
#include <tvm/ffi/container/array.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAGuard.h>
#include <algorithm>
#include <limits>
#include <set>
#include <string>

namespace qvac_grid {
namespace {
int64_t next_power_of_two(int64_t x) { int64_t p = 1; while (p < x) p *= 2; return p; }
int64_t ceil_div(int64_t x, int64_t y) { return (x+y-1)/y; }
struct Config {
  int64_t block_size_m = 64, block_size_n = 64, block_size_k = 32;
  int64_t group_size_m = 8, num_warps = 4, num_stages = 3;
};
Config select_config(const json::Value& table, int64_t rows, int64_t experts) {
  Config out;
  if (deterministic_inference()) return out;
  if (table.object().empty()) {
    if (rows <= experts) out = {16,32,64,1,4,3};
    return out;
  }
  const json::Value* best = nullptr;
  int64_t distance = std::numeric_limits<int64_t>::max(), bucket = distance;
  for (const auto& [key,value] : table.object()) {
    const auto current = std::stoll(key), d = std::abs(current - rows);
    if (d < distance || (d == distance && current < bucket)) {
      best = &value; distance = d; bucket = current;
    }
  }
  const auto& c = best->object();
  for (const auto& [name,_] : c)
    if (name != "BLOCK_SIZE_M" && name != "BLOCK_SIZE_N" && name != "BLOCK_SIZE_K" &&
        name != "GROUP_SIZE_M" && name != "num_warps" && name != "num_stages")
      throw std::invalid_argument("unquantized Triton MoE unsupported tuned option: " + name);
  out.block_size_m = c.at("BLOCK_SIZE_M").integer();
  out.block_size_n = c.at("BLOCK_SIZE_N").integer();
  out.block_size_k = c.at("BLOCK_SIZE_K").integer();
  out.group_size_m = c.at("GROUP_SIZE_M").integer();
  if (c.contains("num_warps")) out.num_warps = c.at("num_warps").integer();
  if (c.contains("num_stages")) out.num_stages = c.at("num_stages").integer();
  if (out.block_size_m <= 0 || out.block_size_n <= 0 || out.block_size_k <= 0 ||
      out.group_size_m <= 0 || out.num_warps <= 0 || out.num_stages <= 0)
    throw std::invalid_argument("unquantized Triton MoE invalid tuned configuration");
  return out;
}
// moe_align_small_numel.moe_align_small_numel: one CTA, NP
// next_power_of_2(max(numel, 2)), NB next_power_of_2(max(expert_ids.numel(),
// 2)), num_warps 4, USE_GDC and launch_pdl when is_arch_support_pdl().
std::string moe_align_small_numel_options(bool pdl) {
  return std::string("{'num_warps': 4, ") + (pdl ? "'launch_pdl': True, " : "") +
         "'debug': False, 'instrumentation_mode': ''}";
}
TritonLaunchArgs moe_align_small_numel_args(bool pdl, const at::Tensor &topk_ids,
                                            std::int64_t num_experts, std::int64_t block_size,
                                            const at::Tensor &sorted_token_ids,
                                            const at::Tensor &expert_ids,
                                            const at::Tensor &num_tokens_post_pad) {
  const std::int64_t numel = topk_ids.numel();
  TritonLaunchArgs args;
  args.pointer(topk_ids).pointer(sorted_token_ids).pointer(expert_ids)
      .pointer(num_tokens_post_pad).integer(num_experts).integer(block_size)
      .integer(numel)
      .constexpr_int(next_power_of_two(std::max<std::int64_t>(numel, 2)))
      .constexpr_int(
          next_power_of_two(std::max<std::int64_t>(expert_ids.numel(), 2)))
      .constexpr_bool(pdl)     // USE_GDC
      .constexpr_bool(false);  // WRITE_INACTIVE_PREFIX_COUNT (one-word count)
  return args;
}
void moe_align_small_numel(const PackageKernels &kernels, bool pdl,
                           const at::Tensor &topk_ids, std::int64_t num_experts,
                           std::int64_t block_size,
                           const at::Tensor &sorted_token_ids,
                           const at::Tensor &expert_ids,
                           const at::Tensor &num_tokens_post_pad,
                           CUstream stream) {
  TritonLaunchArgs args = moe_align_small_numel_args(pdl, topk_ids, num_experts, block_size,
                                                     sorted_token_ids, expert_ids,
                                                     num_tokens_post_pad);
  kernels.launch_triton("_moe_align_small_numel_kernel", args,
                        moe_align_small_numel_options(pdl), {1, 1, 1}, stream);
}

// invoke_fused_moe_kernel, ordinary BF16, without bias/TMA/LoRA:
// fused_moe_kernel with grid cdiv(EM, BLOCK_SIZE_M) * cdiv(N, BLOCK_SIZE_N),
// even_Ks K % BLOCK_SIZE_K == 0, swap_ab should_enable_swap_ab, USE_GDC,
// launch_pdl and GDC_EARLY A.shape[0] <= 512 when is_arch_support_pdl(),
// and the config's num_warps / num_stages.
std::string fused_moe_options(bool pdl, const Config &config) {
  return "{'num_warps': " + std::to_string(config.num_warps) +
         ", 'num_stages': " + std::to_string(config.num_stages) +
         (pdl ? ", 'launch_pdl': True" : "") + ", 'debug': False, 'instrumentation_mode': ''}";
}
TritonLaunchArgs fused_moe_args(
    bool pdl, const at::Tensor &a, const at::Tensor &b, const at::Tensor &c,
    const at::Tensor &topk_weights, std::int64_t num_valid_tokens,
    const at::Tensor &sorted_token_ids, const at::Tensor &expert_ids,
    const at::Tensor &num_tokens_post_padded, bool mul_routed_weight,
    std::int64_t top_k, std::int64_t router_topk,
    const Config &config, bool allow_swap_ab) {
  const std::int64_t n = b.size(1);
  const std::int64_t k = b.size(2);
  const std::int64_t em = sorted_token_ids.size(0);
  const bool even_ks = k % config.block_size_k == 0;
  // should_enable_swap_ab: SM90 with BLOCK_SIZE_M < 64 and BLOCK_SIZE_N >= 64
  // (this package targets SM90).
  const bool swap_ab =
      allow_swap_ab && config.block_size_m < 64 && config.block_size_n >= 64;
  TritonLaunchArgs args;
  args.pointer(a).none().pointer(b).none().none().pointer(c)
      .none().none().pointer(topk_weights)
      .pointer(sorted_token_ids).pointer(expert_ids)
      .pointer(num_tokens_post_padded).none()
      .integer(n).integer(k).integer(em).integer(num_valid_tokens)
      .integer(a.stride(0)).integer(a.stride(1))
      .integer(b.stride(0)).integer(b.stride(2)).integer(b.stride(1))
      .integer(0).integer(0)
      .integer(c.stride(-2)).integer(c.stride(-1))
      .integer(0).integer(0).integer(0).integer(0).integer(0)
      .constexpr_int(0).constexpr_int(0)
      .constexpr_int(config.block_size_m).constexpr_int(config.block_size_n)
      .constexpr_int(config.block_size_k).constexpr_int(config.group_size_m)
      .constexpr_bool(mul_routed_weight).constexpr_int(top_k)
      .constexpr_dtype(c.scalar_type() == at::kBFloat16 ? "bfloat16"
                                                        : "float16")
      .constexpr_bool(false)   // use_fp8_w8a8
      .constexpr_bool(false)   // use_int8_w8a8
      .constexpr_bool(false)   // use_int8_w8a16
      .constexpr_bool(false)   // per_channel_quant
      .constexpr_bool(even_ks)
      .constexpr_bool(false)   // c_sorted
      .constexpr_bool(swap_ab)
      .constexpr_bool(false)   // FUSE_ADD_TO_OUTPUT
      .constexpr_bool(false)   // MASK_OUTPUT
      .constexpr_bool(false)   // FUSE_SUM_ALL_REDUCE
      .constexpr_int(router_topk).constexpr_bool(false)  // FUSE_SWIGLU
      .constexpr_bool(pdl)                                 // USE_GDC
      .constexpr_bool(pdl && a.size(0) <= 512)             // GDC_EARLY
      .constexpr_int(1)        // A_OUTPUT_SLICES (a_output_slices=1)
      .constexpr_int(0)        // A_OUTPUT_SLICE_WIDTH
      .constexpr_int(0);       // A_OUTPUT_SLICE_K
  return args;
}
void invoke_fused_moe_kernel(
    const PackageKernels &kernels, bool pdl, const at::Tensor &a, const at::Tensor &b, const at::Tensor &c,
    const at::Tensor &topk_weights, const at::Tensor &topk_ids,
    const at::Tensor &sorted_token_ids, const at::Tensor &expert_ids,
    const at::Tensor &num_tokens_post_padded, bool mul_routed_weight,
    std::int64_t top_k, std::int64_t router_topk,
    const Config &config, bool allow_swap_ab, CUstream stream) {
  TritonLaunchArgs args = fused_moe_args(pdl, a, b, c, topk_weights, topk_ids.numel(),
      sorted_token_ids, expert_ids, num_tokens_post_padded, mul_routed_weight, top_k,
      router_topk, config, allow_swap_ab);
  const std::int64_t grid = ceil_div(sorted_token_ids.size(0), config.block_size_m) *
                            ceil_div(b.size(1), config.block_size_n);
  kernels.launch_triton("fused_moe_kernel", args, fused_moe_options(pdl, config),
                        {static_cast<std::uint32_t>(grid), 1, 1}, stream);
}

// fused_moe_triton_kernels.moe_sum_reduce_triton: BLOCK_M 1, BLOCK_DIM 2048,
// NUM_STAGE 1, num_warps 16, grid (cdiv(token_num, BLOCK_M),
// cdiv(hidden_dim, BLOCK_DIM)), USE_GDC and launch_pdl when
// is_arch_support_pdl().
constexpr std::int64_t kSumReduceBlockM = 1;
constexpr std::int64_t kSumReduceBlockDim = 2048;
std::string moe_sum_reduce_options(bool pdl) {
  return std::string("{'num_warps': 16, ") + (pdl ? "'launch_pdl': True, " : "") +
         "'debug': False, 'instrumentation_mode': ''}";
}
TritonLaunchArgs moe_sum_reduce_args(bool pdl, const at::Tensor &input, const at::Tensor &output,
                                     double routed_scaling_factor) {
  constexpr std::int64_t kBlockM = kSumReduceBlockM;
  constexpr std::int64_t kBlockDim = kSumReduceBlockDim;
  const std::int64_t token_num = input.size(0);
  const std::int64_t hidden_dim = input.size(2);
  TritonLaunchArgs args;
  args.pointer(input).integer(input.stride(0)).integer(input.stride(1))
      .integer(input.stride(2)).pointer(output).integer(output.stride(0))
      .integer(output.stride(1))
      .annotated_int(static_cast<std::int32_t>(token_num))
      .annotated_int(static_cast<std::int32_t>(input.size(1)))
      .annotated_int(static_cast<std::int32_t>(hidden_dim))
      .constexpr_float(routed_scaling_factor).constexpr_int(kBlockM)
      .constexpr_int(kBlockDim).constexpr_int(1)
      .constexpr_bool(pdl);  // USE_GDC
  return args;
}
void moe_sum_reduce_triton(const PackageKernels &kernels, bool pdl,
                           const at::Tensor &input, const at::Tensor &output,
                           double routed_scaling_factor, CUstream stream) {
  TritonLaunchArgs args = moe_sum_reduce_args(pdl, input, output, routed_scaling_factor);
  kernels.launch_triton("_moe_sum_reduce_kernel", args, moe_sum_reduce_options(pdl),
                        {static_cast<std::uint32_t>(ceil_div(input.size(0), kSumReduceBlockM)),
                         static_cast<std::uint32_t>(ceil_div(input.size(2), kSumReduceBlockDim)),
                         1},
                        stream);
}
// The sorted-route buffer of the CUDA align for `valid` routes.
std::int64_t sorted_route_capacity(std::int64_t valid, std::int64_t experts, std::int64_t block) {
  const auto capacity = valid < experts + 1 ? valid*block : valid+(experts+1)*(block-1);
  // The CUDA align pads with int4 stores.
  return ceil_div(capacity,4)*4;
}

} // namespace
bool UnquantizedFusedMoEMethod::uses_flashinfer_trtllm(std::string_view runner) {
  if (runner == "flashinfer_trtllm_routed")
    throw std::invalid_argument("unquantized FusedMoE: runner backend flashinfer_trtllm_routed "
                                "(trtllm_bf16_routed_moe) has no native implementation");
  return runner == "flashinfer_trtllm";
}
UnquantizedFusedMoEMethod::UnquantizedFusedMoEMethod(const PackageKernels& kernels,
    const at::Device& device, const json::Value& tables, std::string_view runner)
    : trtllm_(uses_flashinfer_trtllm(runner)), kernels_(kernels), device_(device), tables_(tables) {
  if (!device.is_cuda()) throw std::invalid_argument("unquantized MoE requires CUDA");
  int major = 0;
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&major,cudaDevAttrComputeCapabilityMajor,device.index()));
  pdl_ = major >= 9;
  if (trtllm_) {
    // FlashInfer's TRT-LLM-Gen MoE module (runtime-compiled recipe), the
    // same module the NVFP4 TRT-LLM method binds, resolved before capture.
    trtllm_function_ = kernels.tvm_function("trtllm_fused_moe", "trtllm_bf16_moe");
    const auto& files = kernels.manifest().data_files();
    if (std::any_of(files.begin(), files.end(), [](const auto& f) { return f.name == "tuning"; }))
      trtllm_tuning_ = std::make_unique<AutotuneTable>(
        kernels.data("tuning"), std::vector<int>{static_cast<int>(device.index())});
    return;
  }
  activation_ = kernels.tvm_function("sgl_kernel_jit_dpsk_v4_silu_and_mul_clamp_bf16_t_true", "run");
  for (const auto& record : kernels.manifest().artifacts())
    if (record.abi_kind == "c10_dispatcher" &&
        std::find(record.entrypoints.begin(),record.entrypoints.end(),"sgl_kernel::moe_sum_reduce") != record.entrypoints.end())
      sum_library_ = std::shared_ptr<AotLibrary>(kernels.package()->load_c10_dispatcher(record));
  if (!sum_library_) throw std::invalid_argument("unquantized MoE package missing sgl_kernel::moe_sum_reduce");
  auto op = c10::Dispatcher::singleton().findSchemaOrThrow("sgl_kernel::moe_sum_reduce", "");
  sum_ = [op](const at::Tensor& x, at::Tensor& out, double scale) {
    std::vector<c10::IValue> stack{x,out,scale}; op.callBoxed(&stack);
  };
  auto align = c10::Dispatcher::singleton().findSchemaOrThrow("sgl_kernel::moe_align_block_size", "");
  align_ = [align](const at::Tensor& ids,int64_t experts,int64_t block,at::Tensor& sorted,
      at::Tensor& expert_ids,at::Tensor& count,at::Tensor& cumsum) {
    std::vector<c10::IValue> stack{ids,experts,block,sorted,expert_ids,count,cumsum,true,false};
    align.callBoxed(&stack);
  };
}
void UnquantizedFusedMoEMethod::create_weights(FusedMoE& layer) {
  const auto& c = layer.config();
  if (trtllm_) {
    // TRT-LLM BF16 MoE: SwiGLU, no fused shared experts, local experts; a
    // 128-padded intermediate partition is not supported (the loader shards
    // unpadded).
    if (c.activation != "silu" || !c.is_gated || c.apply_router_weight_on_input ||
        c.num_fused_shared_experts || c.no_combine || c.num_experts != c.num_local_experts ||
        c.hidden_size % 128 || c.intermediate_size_per_partition % 128)
      throw std::invalid_argument("TRT-LLM BF16 MoE: unsupported activation, shared-expert fusion, "
                                  "expert placement or unpadded tile dimensions");
    trtllm_shape_ = {c.hidden_size, c.intermediate_size_per_partition, c.num_experts,
                     c.num_local_experts, c.top_k};
  }
  const auto opts = at::TensorOptions().device(device_).dtype(at::kBFloat16);
  layer.w13_weight = at::empty({c.num_local_experts,2*c.intermediate_size_per_partition,c.hidden_size},opts);
  layer.w2_weight = at::empty({c.num_local_experts,c.hidden_size,c.intermediate_size_per_partition},opts);
}
void UnquantizedFusedMoEMethod::process_weights_after_loading(FusedMoE& layer) {
  if (!trtllm_) return;
  layer.w13_weight = trtllm_bf16_block_layout(layer.w13_weight, layer.config().is_gated);
  layer.w2_weight = trtllm_bf16_block_layout(layer.w2_weight, false);
}
void UnquantizedFusedMoEMethod::create_moe_runner(FusedMoE& layer, const MoeRunnerConfig& c) {
  if (trtllm_) {
    MoeRunnerFunctions functions;
    functions.fused = [this,&layer](const StandardDispatchOutput& input,const MoeQuantInfo&,
        const MoeRunnerConfig& config) { return run_trtllm(layer,input,config); };
    runner_ = std::make_unique<MoeRunner>("flashinfer_trtllm",c,std::move(functions));
    return;
  }
  if (c.activation != "silu" || !c.is_gated ||
      c.no_combine || c.apply_router_weight_on_input || c.silu_mul_keep_fp32 || !c.swiglu_limit)
    throw std::invalid_argument("unquantized Triton MoE requires local gated SiLU experts with a clamp and standard output routing");
  bool found = false;
  for (const auto& row : tables_.array()) {
    const auto& t = row.object();
    if (t.at("num_experts").integer() != c.num_local_experts ||
        t.at("intermediate_size_per_partition").integer() != c.intermediate_size_per_partition ||
        t.at("dtype").string() != "bfloat16") continue;
    if (found) throw std::invalid_argument("duplicate unquantized MoE package configuration");
    up_ = t.at("up"); down_ = t.at("down"); swap_ab_ = t.at("swap_ab").boolean(); found = true;
    // Validate every recorded option before serving/capture, including buckets
    // which this process may not visit during its warmup.
    for (const auto* map : {&up_,&down_})
      for (const auto& [m,_] : map->object()) select_config(*map,std::stoll(m),c.num_local_experts);
  }
  if (!found) throw std::invalid_argument("package missing unquantized MoE configuration: E=" +
      std::to_string(c.num_local_experts) + ", N=" + std::to_string(c.intermediate_size_per_partition));
  MoeRunnerFunctions functions;
  functions.fused = [this,&layer](const StandardDispatchOutput& input,const MoeQuantInfo&,
      const MoeRunnerConfig&) { return run(layer,input); };
  runner_ = std::make_unique<MoeRunner>("triton",c,std::move(functions));
}
void UnquantizedFusedMoEMethod::prepare_kernels(FusedMoE& layer, std::int64_t max_tokens) {
  // run()'s Triton launches specialize on the token count M through the
  // tuned config, the routed-buffer sizes and their Triton integer classes.
  // Derive each key for every M up to the largest forward and compile them
  // before serving, so no served batch size compiles on first sight.
  if (trtllm_ || max_tokens <= 0) return;
  const auto& c = layer.config();
  const auto H = c.hidden_size, I = c.intermediate_size_per_partition, E = c.num_local_experts;
  const double scale = c.routed_scaling_factor.value_or(1.0);
  const auto bf16 = [](at::IntArrayRef sizes) { return triton_key_tensor(at::kBFloat16, sizes); };
  const auto i32 = [](at::IntArrayRef sizes) { return triton_key_tensor(at::kInt, sizes); };
  std::set<std::pair<std::string, std::string>> keys;
  for (std::int64_t m = 1; m <= max_tokens; ++m) {
    auto up = select_config(up_,m,E);
    auto down = down_.object().empty() ? up : select_config(down_,m,E);
    down.block_size_m = up.block_size_m;
    const auto valid = m * c.top_k, block = up.block_size_m;
    const auto sorted_size = sorted_route_capacity(valid,E,block);
    const auto ids = i32({m, c.top_k}), sorted = i32({sorted_size}),
               expert_ids = i32({ceil_div(sorted_size,block)}), count = i32({1});
    const auto weights = triton_key_tensor(at::kFloat, {m, c.top_k});
    if (valid <= 64 && E + 1 > 64)
      keys.emplace("_moe_align_small_numel_kernel",
          moe_align_small_numel_args(pdl_,ids,E+1,block,sorted,expert_ids,count)
              .key(moe_align_small_numel_options(pdl_)));
    keys.emplace("fused_moe_kernel", fused_moe_args(pdl_,bf16({m,H}),layer.w13_weight,
        bf16({valid,2*I}),weights,valid,sorted,expert_ids,count,false,c.top_k,1,up,swap_ab_)
            .key(fused_moe_options(pdl_,up)));
    keys.emplace("fused_moe_kernel", fused_moe_args(pdl_,bf16({valid,I}),layer.w2_weight,
        bf16({m,c.top_k,H}),weights,valid,sorted,expert_ids,count,true,1,1,down,swap_ab_)
            .key(fused_moe_options(pdl_,down)));
    if (!(c.top_k == 2 && scale == 1.0) && m <= 32 && pdl_ && !deterministic_inference())
      keys.emplace("_moe_sum_reduce_kernel",
          moe_sum_reduce_args(pdl_,bf16({m,c.top_k,H}),bf16({m,H}),scale)
              .key(moe_sum_reduce_options(pdl_)));
  }
  for (const auto& [kernel, key] : keys) kernels_.prepare_triton(kernel, key);
}
StandardCombineInput UnquantizedFusedMoEMethod::apply(FusedMoE&,
    const StandardDispatchOutput& input) {
  return runner_->run(input,quant_);
}
StandardCombineInput UnquantizedFusedMoEMethod::run_trtllm(FusedMoE& layer,
    const StandardDispatchOutput& input, const MoeRunnerConfig& c) {
  // Bypassed routing: FlashInfer trtllm_bf16_moe (RoutingInputMode.FromLogits).
  // No gemm1 alpha/beta/clamp is passed, so the checkpoint SwiGLU limit is not
  // applied on this runner.
  const auto& x = input.hidden_states;
  const auto* bypassed = std::get_if<BypassedTopKOutput>(&input.topk_output);
  if (!bypassed)
    throw std::invalid_argument("TRT-LLM BF16 MoE: materialized routing selects trtllm_bf16_routed_moe, which is not ported");
  if (x.scalar_type() != at::kBFloat16 || !x.is_contiguous() || x.device() != device_ || x.dim() != 2)
    throw std::invalid_argument("TRT-LLM BF16 MoE requires contiguous BF16 [tokens, hidden] input on its device");
  const auto& routing = bypassed->topk_config;
  const auto& logits = bypassed->router_logits;
  const auto& bias = routing.correction_bias;
  if (!routing.renormalize)
    throw std::invalid_argument("TRT-LLM BF16 MoE requires renormalized routing, as the pin asserts");
  if ((logits.scalar_type() != at::kFloat && logits.scalar_type() != at::kBFloat16) ||
      !logits.is_contiguous() || logits.dim() != 2 || logits.size(0) != x.size(0) ||
      (bias.defined() && (bias.device() != x.device() || bias.dim() != 1 ||
          bias.numel() != logits.size(1) ||
          (bias.scalar_type() != at::kFloat && bias.scalar_type() != at::kBFloat16))))
    throw std::invalid_argument("TRT-LLM BF16 MoE: invalid bypassed router logits or correction bias");
  const c10::cuda::CUDAGuard guard(device_);
  const bool defer = input.defer_finalize;
  // alloc_trtllm_moe_output and the wrapper's empty routing outputs (the
  // launcher owns expert weights when given logits).
  auto output = defer ? at::empty({x.size(0), 0}, x.options()) : at::empty_like(x);
  const auto ids = at::empty({0}, x.options().dtype(at::kInt));
  const auto weights = at::empty({0}, logits.options());
  const auto tactic = trtllm_tuning_
      ? trtllm_tuning_->trtllm_moe_tactic(trtllm_shape_, x.size(0), output.size(1),
                                          AutotuneTable::kTrtllmBf16MoeFormats,
                                          AutotuneTable::kTrtllmBf16MoeOp)
      : std::array<std::int64_t, 2>{-1, -1};
  const auto optional_tensor = [](const at::Tensor& t) {
    return t.defined() ? tvm::ffi::Optional<tvm::ffi::Tensor>(tvm_bridge::owning_tensor(t))
                       : tvm::ffi::Optional<tvm::ffi::Tensor>();
  };
  tvm::ffi::Any groups, topk_groups, scale;
  if (routing.num_expert_group) groups = *routing.num_expert_group;
  if (routing.topk_group) topk_groups = *routing.topk_group;
  if (c.routed_scaling_factor) scale = *c.routed_scaling_factor;
  // PDL is enabled except on SM107.
  const bool pdl = pdl_ && device_capability(device_) != 107;
  const auto none = nullptr;
  // RoutingInputMode.FromLogits=0, WeightLayout.BlockMajorK=2,
  // ActivationType.Swiglu=3, norm_topk_prob default True.
  auto result = tvm_ffi_call(trtllm_function_, x.device(), int64_t{0},
      optional_tensor(logits), optional_tensor(bias), ids, weights, x,
      layer.w13_weight, layer.w2_weight, none, none, none, none, output,
      c.num_experts, routing.top_k, groups, topk_groups,
      c.intermediate_size_per_partition, int64_t{0}, c.num_local_experts, scale,
      c.routing_method_type, true, int64_t{2}, !defer, pdl,
      tvm::ffi::Array<int64_t>{tactic[0], tactic[1]}, int64_t{3}, true, none,
      tvm::ffi::Array<tvm::ffi::Tensor>{}, tvm::ffi::Array<tvm::ffi::Tensor>{}, false,
      /*workspace_buffer=*/none, /*query_workspace_size=*/false);
  if (!defer) return StandardCombineInput{output};
  const auto values = result.cast<tvm::ffi::Array<tvm::ffi::Tensor>>();
  if (values.size() < 3)
    throw std::runtime_error("TRT-LLM BF16 MoE: deferred finalize returned fewer than three tensors");
  DeferredFinalizeOutput deferred{at::fromDLPack(values[0].ToDLPack()),
      at::fromDLPack(values[1].ToDLPack()), at::fromDLPack(values[2].ToDLPack()), routing.top_k};
  if (deferred.gemm2_out.scalar_type() != at::kBFloat16 ||
      deferred.expanded_idx_to_permuted_idx.scalar_type() != at::kInt ||
      (deferred.expert_weights.scalar_type() != at::kBFloat16 &&
       deferred.expert_weights.scalar_type() != at::kFloat))
    throw std::runtime_error("TRT-LLM BF16 MoE: unexpected deferred finalize dtypes");
  return StandardCombineInput{{}, std::move(deferred)};
}
StandardCombineInput UnquantizedFusedMoEMethod::run(FusedMoE& layer,
    const StandardDispatchOutput& dispatched) {
  const auto& x = dispatched.hidden_states;
  if (x.scalar_type() != at::kBFloat16 || !x.is_contiguous() || x.device() != device_)
    throw std::invalid_argument("unquantized Triton MoE requires contiguous BF16 input on its device");
  const c10::cuda::CUDAGuard guard(device_);
  const auto stream = reinterpret_cast<CUstream>(c10::cuda::getCurrentCUDAStream(device_.index()).stream());
  const auto& c = layer.config();
  const auto& topk = std::get<StandardTopKOutput>(dispatched.topk_output);
  const auto& ids = topk.topk_ids;
  const auto& weights = topk.topk_weights;
  auto up = select_config(up_,x.size(0),c.num_local_experts);
  auto down = down_.object().empty() ? up : select_config(down_,x.size(0),c.num_local_experts);
  // try_get_optimal_moe_config shares a single alignment between both GEMMs.
  down.block_size_m = up.block_size_m;
  const auto valid = ids.numel(), block = up.block_size_m;
  const auto sorted_size = sorted_route_capacity(valid,c.num_local_experts,block);
  const auto ints = x.options().dtype(at::kInt);
  auto sorted = at::empty({sorted_size},ints), expert_ids = at::empty({ceil_div(sorted_size,block)},ints);
  auto count = at::empty({1},ints);
  if (valid <= 64 && c.num_local_experts + 1 > 64)
    moe_align_small_numel(kernels_,pdl_,ids,c.num_local_experts+1,block,sorted,expert_ids,count,stream);
  else {
    auto cumsum = at::empty({c.num_local_experts+2},ints);
    align_(ids,c.num_local_experts+1,block,sorted,expert_ids,count,cumsum);
  }
  auto gate_up = at::empty({valid,2*c.intermediate_size_per_partition},x.options());
  invoke_fused_moe_kernel(kernels_,pdl_,x,layer.w13_weight,gate_up,
      weights,ids,sorted,expert_ids,count,false,c.top_k,1,up,swap_ab_,stream);
  auto intermediate = at::empty({valid,c.intermediate_size_per_partition},x.options());
  tvm_ffi_call(activation_,device_,gate_up,intermediate,*c.swiglu_limit);
  auto expert_output = at::empty({x.size(0),c.top_k,c.hidden_size},x.options());
  invoke_fused_moe_kernel(kernels_,pdl_,intermediate,layer.w2_weight,expert_output,
      weights,ids,sorted,expert_ids,count,true,1,1,down,swap_ab_,stream);
  auto out = c.inplace ? x : at::empty_like(x);
  const auto scale = c.routed_scaling_factor.value_or(1.0);
  if (c.top_k == 2 && scale == 1.0)
    at::add_out(out,expert_output.select(1,0),expert_output.select(1,1));
  else if (x.size(0) <= 32 && pdl_ && !deterministic_inference())
    moe_sum_reduce_triton(kernels_,pdl_,expert_output,out,scale,stream);
  else sum_(expert_output,out,scale);
  return {out};
}
} // namespace qvac_grid
