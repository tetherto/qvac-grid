#include "qvac_grid/layers/linear/bf16_gemm.h"
#include "qvac_grid/kernels/batch_invariant_ops.h"
#include "qvac_grid/kernels/kernel_backend_defaults.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/model_executor/runtime_options.h"
#include "qvac_grid/kernels/tvm_ffi_call.h"

#include <c10/cuda/CUDAException.h>
#include <cuda_runtime_api.h>
#include <map>
#include <mutex>
#include <tuple>

namespace qvac_grid {
struct Bf16GemmDispatcher::Impl {
  const PackageKernels& kernels;
  using Key = std::tuple<std::int64_t, std::int64_t, std::int64_t, bool>;
  struct Plan { TVMFFISafeCallType function = nullptr; bool direct = false; bool warp_splitk = false; };
  // A null function records an explicit cuBLAS selection.
  mutable std::map<Key, Plan> plans;
  mutable std::mutex mutex;

  Plan plan(std::int64_t m, std::int64_t n, std::int64_t k, bool bias) const {
    const std::lock_guard lock(mutex);
    const Key key{m, n, k, bias};
    if (const auto found = plans.find(key); found != plans.end()) return found->second;
    const auto entry = "{\"recipe\":\"sglang_bf16_gemm\",\"source\":"
        "\"python/sglang/kernels/ops/gemm/cutedsl_bf16_gemm.py\",\"parameters\":{\"M\":" +
        std::to_string(m) + ",\"N\":" + std::to_string(n) + ",\"K\":" + std::to_string(k) +
        ",\"bias\":" + (bias ? "true" : "false") + "}}";
    json::Value metadata;
    // Metadata-only lookup also warms/loads the selected module. A cold
    // lookup during graph capture is rejected by the shared package loader.
    (void)kernels.cute_dsl_function("sglang_bf16_gemm", entry, "", &metadata);
    const auto fn = metadata.object().at("selected").boolean()
        ? kernels.cute_dsl_function("sglang_bf16_gemm", entry, "bf16_gemm") : nullptr;
    const auto backend = metadata.object().at("backend").string();
    TORCH_CHECK(backend == "torch" || backend == "tgv" || backend == "splitk" || backend == "direct" || backend == "warp_splitk",
                "unrecognized BF16 GEMM runtime layout: ", backend);
    const Plan result{fn, backend == "direct", backend == "warp_splitk"};
    plans.emplace(key, result);
    return result;
  }
};

Bf16GemmDispatcher::Bf16GemmDispatcher(const PackageKernels& kernels)
    : impl_(new Impl{kernels, {}, {}}) {}
Bf16GemmDispatcher::~Bf16GemmDispatcher() = default;

std::shared_ptr<Bf16GemmDispatcher> Bf16GemmDispatcher::create(
    const PackageKernels* kernels, const at::Device& device, at::ScalarType dtype) {
  if (!device.is_cuda()) return {};
  int major = 0, minor = 0;
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device.index()));
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device.index()));
  const auto backend = resolve_bf16_gemm_backend(bf16_gemm_backend(),
      {major, minor, CUDART_VERSION}, deterministic_inference());
  if (backend != "cutedsl" || dtype != at::kBFloat16) return {};
  TORCH_CHECK(kernels, "--bf16-gemm-backend cutedsl requires a kernel package with runtime compilation");
  return std::shared_ptr<Bf16GemmDispatcher>(new Bf16GemmDispatcher(*kernels));
}

at::Tensor Bf16GemmDispatcher::apply(const at::Tensor& x, const at::Tensor& weight,
    const std::optional<at::Tensor>& bias) const {
  const auto torch_linear = [&] {
    return batch_invariant::linear(x, weight, &impl_->kernels, bias);
  };
  if (deterministic_inference() || !x.is_cuda() || x.scalar_type() != at::kBFloat16 ||
      weight.scalar_type() != at::kBFloat16 || (bias && bias->scalar_type() != at::kBFloat16) ||
      weight.requires_grad() || (bias && bias->requires_grad())) return torch_linear();
  TORCH_CHECK(x.dim() >= 1 && weight.dim() == 2 && x.size(-1) == weight.size(1),
              "BF16 GEMM requires [...,M,K] input and [N,K] weight");
  TORCH_CHECK(x.device() == weight.device() && x.get_device() == impl_->kernels.device_index(),
              "BF16 GEMM input, weight and package must use the same device");
  const auto k = weight.size(1), n = weight.size(0);
  if (!k) return torch_linear();
  const auto m = x.numel() / k;
  if (!m) return torch_linear();
  const auto plan = impl_->plan(m, n, k, bias.has_value());
  if (!plan.function) return torch_linear();
  TORCH_CHECK(x.stride(-1) == 1 && weight.stride(-1) == 1,
              "CuTe BF16 GEMM requires K-major input and weight");
  const auto input = x.view({m, k});
  auto output = at::empty({m, n}, x.options());
  if (plan.warp_splitk) {
    // The unused bias argument aliases the first output row when no bias is
    // present; M stays dynamic.
    tvm_ffi_call(plan.function, x.device(), weight, input,
        bias ? *bias : output[0], output);
    auto shape = x.sizes().vec();
    shape.back() = n;
    return output.view(shape);
  }
  if (plan.direct) {
    TORCH_CHECK(!bias, "BF16 direct GEMM does not accept bias");
    tvm_ffi_call(plan.function, x.device(), input, weight, output);
    auto shape = x.sizes().vec();
    shape.back() = n;
    return output.view(shape);
  }
  // Swapped CuTe operands: A=[1,N,K], B=[1,K,M], C=[1,N,M]. Layouts stay
  // dynamic; only the stride-one axes specialize the exported runner.
  const auto a = weight.unsqueeze(0);
  const auto b = input.transpose(0, 1).unsqueeze(0);
  const auto c = output.transpose(0, 1).unsqueeze(0);
  if (bias) {
    const auto add = bias->as_strided({1, n, m}, {0, 1, 0});
    tvm_ffi_call(plan.function, x.device(), a, b, c, add);
  } else tvm_ffi_call(plan.function, x.device(), a, b, c);
  auto shape = x.sizes().vec();
  shape.back() = n;
  return output.view(shape);
}
}  // namespace qvac_grid
