#include "qvac_grid/layers/moe/marlin_runner.h"
#include "qvac_grid/layers/moe/packed_expert_sum.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/kernels/tvm_ffi_call.h"
#include <ATen/core/dispatch/Dispatcher.h>
#include <cuda_runtime_api.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <algorithm>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace qvac_grid {
namespace {
int64_t next_power(int64_t x) { int64_t p = 1; while (p < x) p *= 2; return p; }
constexpr char small_align_kernel[] = "_moe_align_small_numel_kernel";
constexpr int64_t small_align_limit = 64;

TritonLaunchArgs small_align_args(const at::Tensor& ids, const at::Tensor& sorted,
    const at::Tensor& experts, const at::Tensor& count, int64_t n, int64_t block, bool pdl) {
  TritonLaunchArgs args;
  args.pointer(ids).pointer(sorted).pointer(experts).pointer(count)
      .integer(n).integer(block).integer(ids.numel())
      .constexpr_int(next_power(std::max<int64_t>(ids.numel(), 2)))
      .constexpr_int(next_power(std::max<int64_t>(experts.numel(), 2)))
      .constexpr_bool(pdl).constexpr_bool(true);
  return args;
}

// Packages may record a JIT module under its legacy sgl_kernel_jit_ name.
std::string module_name(const PackageKernels& package, const std::string& module) {
  return package.has_module(module) ? module : "sgl_kernel_jit_" + module;
}
}
MarlinMoeKernels make_marlin_moe_kernels(const PackageKernels& package) {
  // Resolve at construction, before graph capture. Each package carries the AOT
  // modules and the runtime Triton recipe, never a model adapter. PDL needs
  // compute capability >= 9.
  cudaDeviceProp properties{};
  C10_CUDA_CHECK(cudaGetDeviceProperties(&properties, package.device_index()));
  const bool pdl = properties.major >= 9;
  const std::string p = pdl ? "true" : "false";
  const auto repack = package.tvm_function(module_name(package, "gptq_marlin_repack"), "gptq_marlin_repack");
  // The single-token align module that writes the inactive-prefix count.
  const auto single = package.tvm_function(module_name(package, "moe_align_single_token_" + p + "_true"), "run");
  const auto align = package.tvm_function(module_name(package, "moe_align_block_size_int32_t_true_false_false"), "moe_align_block_size");
  const auto first = package.tvm_function(module_name(package, "moe_wna16_marlin_bf16_t_false_false_true_false_true"), "moe_wna16_marlin_gemm");
  const auto second = package.tvm_function(module_name(package, "moe_wna16_marlin_bf16_t_false_false_true_true_true"), "moe_wna16_marlin_gemm");
  // The activation modules for this dtype and PDL setting: the rounded one
  // (clamp limit) and the fast-math one (silu_and_mul). A package carries
  // those its models' expert activations use.
  const std::string rounded_module = module_name(package, "rounded_activation_bf16_t_" + p);
  const auto activation = package.has_module(rounded_module)
      ? package.tvm_function(rounded_module, "run_activation_with_rounding") : nullptr;
  const std::string fast_module = module_name(package, "activation_bf16_t_" + p);
  const auto fast_activation = package.has_module(fast_module)
      ? package.tvm_function(fast_module, "run_activation") : nullptr;
  // Optional per package: moe_topk_sum (MXFP4) or sgl_kernel::moe_sum_reduce (NVFP4).
  const std::string topk_module = module_name(package, "moe_topk_sum_256_256_" + p);
  const auto topk = package.has_module(topk_module) ? package.tvm_function(topk_module, "run") : nullptr;
  if (topk) {
    // TopkSumKernel::run(in, out, scale) (jit/csrc/moe/topk_sum.cuh), declared
    // by the package as topk_sum_abi scale_v1.
    for (const auto& artifact : package.manifest().artifacts()) {
      if (artifact.operation != topk_module) continue;
      const auto abi = artifact.selectors.find("topk_sum_abi");
      if (abi == artifact.selectors.end() || abi->second != "scale_v1")
        throw std::invalid_argument(
            "Marlin moe_topk_sum requires topk_sum_abi scale_v1; the package declares " +
            (abi == artifact.selectors.end() ? std::string("none") : abi->second));
    }
  }
  // Keep the dispatcher library resident with the returned closures.
  const KernelArtifactRecord* record = nullptr;
  for (const auto& a : package.manifest().artifacts())
    if (a.abi_kind == "c10_dispatcher")
      for (const auto& entry : a.entrypoints)
        if (entry == "sgl_kernel::moe_sum_reduce") record = &a;
  MarlinMoeKernels ops;
  ops.l2_cache_bytes = properties.l2CacheSize;
  const auto& files = package.manifest().data_files();
  if (std::any_of(files.begin(), files.end(),
                  [](const auto& file) { return file.name == "marlin_moe"; })) {
    ops.block_size_ranges =
        marlin_moe_block_size_ranges(package.data("marlin_moe"), properties.name);
  }
  ops.marlin_repack = [repack](const at::Tensor& w, int64_t k, int64_t n) {
    if (w.scalar_type() != at::kInt || w.dim() != 2 || !w.is_contiguous() || k <= 0 ||
        n <= 0 || k % 16 || n % 16 || w.size(0) != k / 8 || w.size(1) != n)
      throw std::invalid_argument("invalid 4-bit Marlin repack input");
    auto out = at::empty({k/16, n*2}, w.options());
    auto perm = at::empty({0}, w.options());
    tvm_ffi_call(repack, w.device(), w, perm, out, k, n, int64_t{4});
    return out;
  };
  ops.moe_align_single_token = [single](const at::Tensor& ids, int64_t block,
      at::Tensor& sorted, at::Tensor& experts, at::Tensor& count) {
    tvm_ffi_call(single, ids.device(), ids, sorted, experts, count, block);
  };
  const auto align_options = std::string("{'num_warps': 4") + (pdl ? ", 'launch_pdl': True" : "") +
      ", 'debug': False, 'instrumentation_mode': ''}";
  ops.moe_align_block_size = [&package, align, pdl, align_options](const at::Tensor& ids, int64_t n, int64_t block,
      at::Tensor& sorted, at::Tensor& experts, at::Tensor& count, at::Tensor& cumsum,
      bool pad, bool ignore_invalid, bool inactive) {
    if (!pad || ignore_invalid || !inactive)
      throw std::invalid_argument("Marlin alignment requires sorted inactive-prefix mode");
    if (count.numel() != 2 || count.scalar_type() != at::kInt || !count.is_contiguous() ||
        reinterpret_cast<std::uintptr_t>(count.data_ptr()) % 8 != 0 || n > 8192)
      throw std::invalid_argument(
          "inactive-prefix counts need an aligned int32[2] count and at most 8191 experts");
    if (ids.numel() <= small_align_limit && n > small_align_limit) {
      auto args = small_align_args(ids, sorted, experts, count, n, block, pdl);
      const auto stream = c10::cuda::getCurrentCUDAStream(ids.get_device());
      package.launch_triton(small_align_kernel, args, align_options,
          {1, 1, 1}, reinterpret_cast<CUstream>(stream.stream()));
    } else {
      tvm_ffi_call(align, ids.device(), ids, n, block, sorted, experts, count, cumsum, pad);
    }
  };
  ops.marlin_moe_gemm = [first, second](const MarlinMoeGemmCall& c) {
    if (c.a.scalar_type() != at::kBFloat16)
      throw std::invalid_argument("Marlin package requires a BF16 GEMM specialization");
    if (c.num_tokens_post_padded.numel() != 2 ||
        c.num_tokens_post_padded.scalar_type() != at::kInt)
      throw std::invalid_argument("Marlin MoE needs the int32[2] inactive-prefix token count");
    // ScalarType id of float4_e2m1f: FP4 E2M1 weights with E8M0 scales.
    constexpr int64_t type = 562949953487106LL;
    tvm_ffi_call(c.zero_inactive_output ? second : first, c.a.device(), c.a, c.c,
        c.b_q_weight, c.b_bias, c.b_scales, c.global_scale, c.b_zeros, c.g_idx,
        c.perm, c.workspace, c.sorted_token_ids, c.expert_ids, c.num_tokens_post_padded,
        c.topk_weights, c.a_tmp, c.c_tmp, c.moe_block_size, c.top_k, c.mul_topk_weights,
        false, type, c.size_m, c.size_n, c.size_k, false, false, true, false,
        c.num_groups, c.group_size, c.use_atomic_add, c.use_fp32_reduce, false);
  };
  if (activation)
    ops.silu_and_mul_with_activation_rounding = [activation](const at::Tensor& x, at::Tensor& y, double limit) {
      tvm_ffi_call(activation, x.device(), x, y, std::string("silu"), limit);
    };
  if (fast_activation)
    ops.silu_and_mul = [fast_activation](const at::Tensor& x, at::Tensor& y) {
      tvm_ffi_call(fast_activation, x.device(), x, y, std::string("silu"));
    };
  if (!activation && !fast_activation)
    throw std::invalid_argument("Marlin package has neither the rounded nor the fast-math activation module");
  if (topk) {
    ops.topk_sum = [topk](const at::Tensor& x) {
      if (x.scalar_type() != at::kBFloat16 || x.dim() != 3 || x.size(2) % 8)
        throw std::invalid_argument("moe_topk_sum requires BF16 [tokens,topk,hidden], hidden % 8 == 0");
      auto out = at::empty({x.size(0), x.size(2)}, x.options());
      // fused_marlin_moe already applied routed scaling in the down GEMM.
      tvm_ffi_call(topk, x.device(), x, out, 1.0);
      return out;
    };
  }
  if (record) {
    auto library = std::shared_ptr<AotLibrary>(package.package()->load_c10_dispatcher(*record));
    const auto sum = c10::Dispatcher::singleton().findSchemaOrThrow("sgl_kernel::moe_sum_reduce", "");
    ops.moe_sum_reduce = [library, sum](const at::Tensor& x, double scale) {
      auto out = at::empty({x.size(0), x.size(2)}, x.options());
      std::vector<c10::IValue> stack{x, out, scale};
      sum.callBoxed(&stack);
      return out;
    };
  }
  ops.prepare_packed_prefill = [&package, pdl, align_options](const MoeRunnerConfig& config) {
    prepare_packed_expert_sum(package, config.hidden_size, config.top_k,
                              std::numeric_limits<std::int32_t>::max());
    const auto n = config.num_local_experts + 1;
    if (n <= small_align_limit) return;

    // A singleton uses the AOT align. Below n, each assignment reserves one
    // expert block, irrespective of how many original tokens produced it.
    const auto count = triton_key_tensor(at::kInt, {2});
    std::set<std::string> keys;
    for (int64_t rows = 2; rows <= small_align_limit; ++rows) {
      const auto ids = triton_key_tensor(at::kInt, {rows});
      for (const int64_t block : {8, 16, 32, 48, 64}) {
        const auto sorted = triton_key_tensor(at::kInt, {rows * block});
        keys.insert(small_align_args(ids, sorted, ids, count, n, block, pdl).key(align_options));
      }
    }
    for (const auto& key : keys) package.prepare_triton(small_align_kernel, key);
  };
  ops.packed_sum = [&package](const auto& down, const auto& map, const auto& ids,
                              double scale, const auto& output) {
    // The down GEMM has already applied the routing weights.
    const auto unit_weights = at::ones(ids.sizes(), ids.options().dtype(at::kFloat));
    sum_packed_expert_rows(package, down, map, ids, unit_weights, static_cast<float>(scale), output);
  };
  if (!ops.topk_sum && !ops.moe_sum_reduce)
    throw std::invalid_argument("Marlin package has neither moe_topk_sum nor sgl_kernel::moe_sum_reduce");
  return ops;
}
} // namespace qvac_grid
