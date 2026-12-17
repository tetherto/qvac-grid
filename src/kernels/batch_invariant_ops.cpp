#include "qvac_grid/kernels/batch_invariant_ops.h"

#include "qvac_grid/kernels/deep_gemm_aot.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/model_executor/runtime_options.h"

#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>

#include <algorithm>
#include <limits>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace qvac_grid::batch_invariant {
namespace {
constexpr auto kModule =
    "qvac_grid_triton_kernels.srt.batch_invariant_ops.batch_invariant_ops.";
constexpr auto kOptions = "{'debug': False, 'instrumentation_mode': ''}";

TritonLaunchArgs rms_norm_args(const at::Tensor& rows, const at::Tensor& weight,
                               const at::Tensor& output, double eps) {
  TritonLaunchArgs args;
  args.pointer(rows).pointer(weight).pointer(output).constexpr_int(rows.stride(0))
      .constexpr_int(output.stride(0)).constexpr_int(rows.size(1))
      .float32(static_cast<float>(eps)).constexpr_int(1024);
  return args;
}

TritonLaunchArgs fused_add_rms_norm_args(const at::Tensor& rows, const at::Tensor& residual,
    const at::Tensor& weight, const at::Tensor& output, const at::Tensor& residual_out, double eps) {
  // The input is passed as the unused addend when HAS_ADDEND is false.
  TritonLaunchArgs args;
  args.pointer(rows).pointer(residual).pointer(rows).pointer(weight).pointer(output)
      .pointer(residual_out).constexpr_int(rows.stride(0)).constexpr_int(residual.stride(0))
      .constexpr_int(rows.stride(0)).constexpr_int(output.stride(0))
      .constexpr_int(residual_out.stride(0)).constexpr_int(rows.size(1))
      .float32(static_cast<float>(eps)).constexpr_bool(false).constexpr_int(1024);
  return args;
}

at::Tensor ones_weight(const at::Tensor& input) {
  // The cache keeps the default weight stable across graph warmup/capture and
  // subsequent calls, keyed by shape, device and dtype.
  TORCH_CHECK(input.is_cuda(), "batch-invariant RMSNorm requires CUDA input");
  using Key = std::tuple<std::int64_t, int, at::ScalarType>;
  static std::mutex mutex;
  static std::map<Key, at::Tensor> cache;
  const std::lock_guard lock(mutex);
  const Key key{input.size(-1), input.get_device(), input.scalar_type()};
  auto found = cache.find(key);
  if (found == cache.end()) {
    found = cache.emplace(key, at::ones({input.size(-1)}, input.options())).first;
  }
  return found->second;
}

void launch(const char* name, const at::Tensor& input,
            const PackageKernels* kernels, TritonLaunchArgs& args,
            std::int64_t programs,
            const char* options = kOptions) {
  TORCH_CHECK(kernels && input.is_cuda() &&
                  input.get_device() == kernels->device_index(),
              "batch-invariant operators require a kernel package on the input CUDA device");
  if (programs == 0) return;
  TORCH_CHECK(programs <= std::numeric_limits<std::uint32_t>::max(),
              "batch-invariant launch exceeds grid capacity");
  const c10::cuda::CUDAGuard guard(input.device());
  kernels->launch_triton(std::string(kModule) + name, args, options,
      {static_cast<std::uint32_t>(programs), 1, 1},
      reinterpret_cast<CUstream>(c10::cuda::getCurrentCUDAStream(input.get_device()).stream()));
}

at::Tensor matmul_persistent(const at::Tensor& a, const at::Tensor& b,
                            const PackageKernels* kernels,
                            const std::optional<at::Tensor>& bias) {
  TORCH_CHECK(kernels && a.is_cuda() && a.get_device() == kernels->device_index() &&
                  b.device() == a.device(),
              "batch-invariant matmul requires operands and a package on the same CUDA device");
  TORCH_CHECK(a.dim() == 2 && b.dim() == 2 && a.size(1) == b.size(0) &&
                  a.scalar_type() == b.scalar_type(),
              "batch-invariant matmul requires compatible 2D operands of the same dtype");
  const auto m = a.size(0), n = b.size(1), k = a.size(1);
  TORCH_CHECK(!bias || (bias->dim() == 1 && bias->size(0) == n && bias->is_contiguous() &&
      bias->device() == a.device() && bias->scalar_type() == a.scalar_type()),
      "batch-invariant matmul requires a matching contiguous bias vector");
  if (m == 0 || n == 0) return at::empty({m, n}, a.options());

  const auto dtype = a.scalar_type();
  if (dtype == at::kBFloat16 && a.is_contiguous() && b.t().is_contiguous() &&
      n >= 16 && n % 8 == 0 && k % 8 == 0 && k != 0) {
    auto output = kernels->deep_gemm().bf16_gemm(a, b.t());
    // The DeepGEMM path rounds the product before adding bias.
    if (bias) output.add_(*bias);
    return output;
  }
  // Keep B's strides: fused DFlash KV projection uses this layout, and
  // transposing to a contiguous [N,K] weight would select DeepGEMM.
  TORCH_CHECK(dtype == at::kBFloat16 || dtype == at::kHalf || dtype == at::kFloat,
              "batch-invariant persistent matmul requires BF16, FP16 or FP32");
  const std::int64_t block_m = 128, block_n = dtype == at::kHalf ? 256 : 128;
  const std::int64_t block_k = dtype == at::kFloat ? 32 : 64;
  constexpr auto large = std::int64_t{1} << 31;
  int sms = 0;
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, a.get_device()));
  auto output = at::empty({m, n}, a.options());
  TritonLaunchArgs args;
  args.pointer(a).pointer(b).pointer(output);
  if (bias) args.pointer(*bias); else args.none();
  args.integer(m).integer(n).integer(k)
      .integer(a.stride(0)).integer(a.stride(1))
      .integer(b.stride(0)).integer(b.stride(1))
      .integer(output.stride(0)).integer(output.stride(1))
      .constexpr_int(block_m).constexpr_int(block_n).constexpr_int(block_k)
      .constexpr_int(8).constexpr_int(sms)
      .constexpr_bool(a.numel() > large).constexpr_bool(b.numel() > large)
      .constexpr_bool(output.numel() > large).constexpr_bool(bias.has_value());
  const auto tiles = ((m + block_m - 1) / block_m) * ((n + block_n - 1) / block_n);
  launch("matmul_kernel_persistent", a, kernels, args, std::min<std::int64_t>(tiles, sms),
         "{'num_stages': 3, 'num_warps': 8, 'debug': False, 'instrumentation_mode': ''}");
  return output;
}
}  // namespace

at::Tensor log_softmax(const at::Tensor& input, std::int64_t dim,
                       const PackageKernels* kernels) {
  if (!deterministic_inference()) return at::log_softmax(input, dim);
  TORCH_CHECK(input.dim() > 0 && (dim == -1 || dim == input.dim() - 1),
              "batch-invariant log_softmax supports only the last dimension");
  TORCH_CHECK(input.size(-1) > 0, "batch-invariant log_softmax needs nonempty rows");
  const auto rows = input.reshape({-1, input.size(-1)}).contiguous();
  auto output = at::empty_like(rows);
  TritonLaunchArgs args;
  args.pointer(rows).pointer(output).constexpr_int(rows.stride(0))
      .constexpr_int(output.stride(0)).constexpr_int(rows.size(1)).constexpr_int(1024);
  launch("_log_softmax_kernel", input, kernels, args, rows.size(0));
  return output.reshape(input.sizes());
}

at::Tensor mean(const at::Tensor& input, at::IntArrayRef dims, bool keepdim,
                 const PackageKernels* kernels, std::optional<at::ScalarType> dtype) {
  if (!deterministic_inference()) return at::mean(input, dims, keepdim, dtype);
  TORCH_CHECK(!dtype || *dtype == at::kFloat,
              "batch-invariant mean supports only an omitted dtype or float32");
  if (dims.size() != 1) {
    TORCH_CHECK(input.scalar_type() == at::kHalf || input.scalar_type() == at::kBFloat16 ||
                    input.scalar_type() == at::kFloat,
                "batch-invariant multi-dimension mean requires floating input");
    // An fp32 sum divided by the element count; the result stays fp32.
    std::int64_t elements = 1;
    for (auto dim : dims) elements *= input.size(dim);
    return at::sum(input, dims, keepdim, at::kFloat) / elements;
  }
  const auto dim = at::maybe_wrap_dim(dims[0], input.dim());
  TORCH_CHECK(input.dim() > 0, "batch-invariant mean requires a non-scalar input");
  auto source = input;
  if (input.scalar_type() == at::kChar || input.scalar_type() == at::kShort ||
      input.scalar_type() == at::kInt || input.scalar_type() == at::kLong)
    source = input.to(at::kFloat);
  std::int64_t m = 1, k = 1;
  const auto n = source.size(dim);
  for (std::int64_t i = 0; i < dim; ++i) m *= source.size(i);
  for (std::int64_t i = dim + 1; i < source.dim(); ++i) k *= source.size(i);
  const auto view = source.reshape({m, n, k});
  auto sizes = source.sizes().vec();
  if (keepdim) sizes[dim] = 1;
  else sizes.erase(sizes.begin() + dim);
  auto output = at::empty(sizes, source.options());
  const auto out = output.reshape({m, k});
  TritonLaunchArgs args;
  args.pointer(view).pointer(out).integer(view.stride(0)).integer(view.stride(1))
      .integer(view.stride(2)).integer(out.stride(0)).integer(out.stride(1))
      .integer(m).integer(n).integer(k).constexpr_int(1024);
  launch("mean_kernel", source, kernels, args, m * k);
  return output;
}

at::Tensor rms_norm(const at::Tensor& input, at::IntArrayRef normalized_shape,
                     const std::optional<at::Tensor>& weight,
                     std::optional<double> eps, const PackageKernels* kernels) {
  if (!deterministic_inference()) return at::rms_norm(input, normalized_shape, weight, eps);
  TORCH_CHECK(input.dim() > 0 && normalized_shape.size() == 1 &&
                  normalized_shape[0] == input.size(-1) && input.size(-1) > 0,
              "batch-invariant RMSNorm supports only last-dimension normalization");
  TORCH_CHECK(input.scalar_type() == at::kHalf || input.scalar_type() == at::kBFloat16 ||
                  input.scalar_type() == at::kFloat || input.scalar_type() == at::kDouble,
              "batch-invariant RMSNorm requires floating input");
  const double default_eps = input.scalar_type() == at::kHalf ? 0x1p-10 :
      input.scalar_type() == at::kBFloat16 ? 0x1p-7 :
      input.scalar_type() == at::kDouble ? 0x1p-52 : 0x1p-23;
  const auto scale = weight ? weight->contiguous() : ones_weight(input);
  TORCH_CHECK(scale.dim() == 1 && scale.size(0) == input.size(-1) &&
                  scale.device() == input.device(), "batch-invariant RMSNorm weight mismatch");
  const auto rows = input.reshape({-1, input.size(-1)}).contiguous();
  auto output = at::empty_like(rows);
  auto args = rms_norm_args(rows, scale, output, eps.value_or(default_eps));
  launch("_rms_norm_kernel", input, kernels, args, rows.size(0));
  return output.reshape(input.sizes());
}

std::pair<at::Tensor, at::Tensor> fused_add_rms_norm(
    const at::Tensor& input, const at::Tensor& residual, const at::Tensor& weight,
    double eps, const PackageKernels& kernels) {
  TORCH_CHECK(input.dim() > 0 && input.size(-1) > 0 &&
                  input.sizes() == residual.sizes() && input.device() == residual.device() &&
                  input.scalar_type() == residual.scalar_type() &&
                  weight.dim() == 1 && weight.size(0) == input.size(-1) &&
                  weight.device() == input.device(),
              "batch-invariant fused RMSNorm requires matching input, residual and weight");
  const auto width = input.size(-1);
  const auto rows = input.reshape({-1, width}).contiguous();
  const auto residual_rows = residual.reshape({-1, width}).contiguous();
  const auto scale = weight.contiguous();
  auto output = at::empty_like(rows);
  auto residual_out = at::empty_like(rows);
  auto args = fused_add_rms_norm_args(rows, residual_rows, scale, output, residual_out, eps);
  launch("_fused_add_rms_norm_kernel", input, &kernels, args, rows.size(0));
  return {output.view(input.sizes()), residual_out.view(residual.sizes())};
}

void prepare_rms_norm(const PackageKernels& kernels, at::ScalarType dtype,
                      std::int64_t width, double eps, bool with_residual) {
  const auto rows = triton_key_tensor(dtype, {1, width});
  const auto weight = triton_key_tensor(dtype, {width});
  kernels.prepare_triton(std::string(kModule) + "_rms_norm_kernel",
      rms_norm_args(rows, weight, rows, eps).key(kOptions));
  if (with_residual) {
    kernels.prepare_triton(std::string(kModule) + "_fused_add_rms_norm_kernel",
        fused_add_rms_norm_args(rows, rows, weight, rows, rows, eps).key(kOptions));
  }
}

at::Tensor linear(const at::Tensor& input, const at::Tensor& weight,
                  const PackageKernels* kernels,
                  const std::optional<at::Tensor>& bias) {
  if (!deterministic_inference()) return at::linear(input, weight, bias);
  if (input.dim() < 1 || weight.dim() != 2 || input.size(-1) != weight.size(1)) {
    throw std::invalid_argument("batch-invariant linear: incompatible shapes");
  }
  std::vector<std::int64_t> sizes(input.sizes().begin(), input.sizes().end());
  sizes.back() = weight.size(0);
  std::int64_t rows = 1;
  for (std::int64_t i = 0; i < input.dim() - 1; ++i) rows *= input.size(i);
  return matmul_persistent(input.reshape({rows, input.size(-1)}), weight.t(), kernels, bias)
      .view(sizes);
}

at::Tensor mm(const at::Tensor& a, const at::Tensor& b, const PackageKernels* kernels) {
  if (!deterministic_inference()) return at::mm(a, b);
  return matmul_persistent(a, b, kernels, std::nullopt);
}

}  // namespace qvac_grid::batch_invariant
