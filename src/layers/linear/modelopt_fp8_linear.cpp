#include "qvac_grid/layers/linear/modelopt_fp8_linear.h"

#include "qvac_grid/kernels/tvm_ffi_call.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAStream.h>

#include <initializer_list>
#include <algorithm>
#include <limits>
#include <stdexcept>

namespace qvac_grid {
namespace {

std::int64_t next_power_of_2(std::int64_t x) {
  std::int64_t n = 1;
  while (n < x) n <<= 1;
  return n;
}

CUstream current_stream(const at::Device& device) {
  return reinterpret_cast<CUstream>(
      c10::cuda::getCurrentCUDAStream(device.index()).stream());
}


}  // namespace

at::Tensor flashinfer_bmm_fp8_workspace(const at::Device& device) {
  static std::mutex mutex;
  static std::map<int, at::Tensor> buffers;
  std::lock_guard lock(mutex);
  auto& buffer = buffers[device.index()];
  if (!buffer.defined())
    // FlashInfer's default workspace size. The workspace limit affects
    // cuBLASLt's heuristic and therefore its reduction order.
    buffer = at::empty({40 * 1024 * 1024}, at::TensorOptions().device(device).dtype(at::kByte));
  return buffer;
}

bool ModelOptFp8Linear::gemv_supported(std::int64_t m, std::int64_t n,
                                       std::int64_t k) {
  // Shapes the SM120 FP8 GEMV supports; K must be a multiple of 128.
  return m == 1 && k % 128 == 0 && k >= 512 && k <= 32768 && n % 16 == 0 &&
         n >= 256 && n <= 32768;
}

bool ModelOptFp8Linear::kda_skinny_gemm_shape(std::int64_t m, std::int64_t k,
                                              std::int64_t n) {
  // _KDA_M_BY_PROJECTION: (K, N) -> the M values the kernel is qualified for.
  struct Projection {
    std::int64_t k, n;
    std::initializer_list<std::int64_t> m;
  };
  static const Projection kProjections[] = {
      {5120, 8192, {2, 4, 8, 9}},  {5120, 16384, {2, 4, 8}},
      {6144, 5120, {2, 4, 8, 9}},  {4096, 4096, {2, 4, 8, 9}},
      {5120, 7168, {2, 4, 8, 9}},  {5120, 5120, {2, 4, 8, 9}},
      {5120, 34816, {1, 2, 4, 8, 9}},
  };
  for (const auto& projection : kProjections)
    if (projection.k == k && projection.n == n)
      for (const std::int64_t supported : projection.m)
        if (supported == m) return true;
  return false;
}

namespace {

struct Fp8Shards {
  at::Tensor weight, weight_scale, input_scale;
  std::vector<std::int64_t> widths;
};

Fp8Shards load_fp8_shards(TorchCheckpoint& checkpoint, const std::vector<std::string>& shards,
                          const at::Device& device, const LinearPartition& partition) {
  if (shards.empty()) throw std::invalid_argument("FP8 linear has no shards");
  std::vector<at::Tensor> weights, weight_scales, input_scales;
  Fp8Shards result;
  for (std::size_t i = 0; i < shards.size(); ++i) {
    const auto& shard = shards[i];
    at::Tensor weight = partition.load(checkpoint, shard + ".weight", device, i);
    if (weight.scalar_type() != at::kFloat8_e4m3fn || weight.dim() != 2)
      throw std::runtime_error(shard + ".weight is not a 2-D FP8 e4m3 tensor");
    result.widths.push_back(weight.size(0));
    weights.push_back(weight);
    weight_scales.push_back(
        checkpoint.load(shard + ".weight_scale", device).to(at::kFloat).reshape({1}));
    input_scales.push_back(
        checkpoint.load(shard + ".input_scale", device).to(at::kFloat).reshape({1}));
  }
  result.weight = at::cat(weights, 0).contiguous();
  result.weight_scale = at::cat(weight_scales);
  result.input_scale = at::cat(input_scales);
  return result;
}

}  // namespace

ModelOptFp8Linear::ModelOptFp8Linear(TorchCheckpoint& checkpoint,
                                     const std::vector<std::string>& shards,
                                     const PackageKernels& kernels,
                                     const AutotuneTable& tuning,
                                     const at::Device& device, LinearPartition partition)
    : kernels_(kernels), tuning_(tuning), device_(device) {
  auto loaded = load_fp8_shards(checkpoint, shards, device, partition);
  initialize(std::move(loaded.weight), loaded.weight_scale, loaded.input_scale, loaded.widths);
}

ModelOptFp8Linear::ModelOptFp8Linear(at::Tensor weight, const at::Tensor& weight_scale,
                                     const at::Tensor& input_scale,
                                     const std::vector<std::int64_t>& logical_widths,
                                     const PackageKernels& kernels,
                                     const AutotuneTable& tuning, const at::Device& device)
    : kernels_(kernels), tuning_(tuning), device_(device) {
  initialize(std::move(weight), weight_scale, input_scale, logical_widths);
}

void ModelOptFp8Linear::initialize(at::Tensor weight, const at::Tensor& weight_scale,
                                   const at::Tensor& input_scale,
                                   const std::vector<std::int64_t>& logical_widths) {
  if (weight.scalar_type() != at::kFloat8_e4m3fn || weight.dim() != 2)
    throw std::runtime_error("ModelOpt FP8 weight is not a 2-D FP8 e4m3 tensor");
  if (weight_scale.numel() != static_cast<std::int64_t>(logical_widths.size()) ||
      input_scale.numel() != static_cast<std::int64_t>(logical_widths.size()))
    throw std::invalid_argument("ModelOpt FP8 scales do not match the logical widths");
  in_features_ = weight.size(1);
  out_features_ = weight.size(0);
  std::vector<at::Tensor> weights;
  {
    std::int64_t offset = 0;
    for (const auto width : logical_widths) {
      weights.push_back(weight.narrow(0, offset, width));
      offset += width;
    }
    if (offset != out_features_)
      throw std::invalid_argument("ModelOpt FP8 logical widths do not cover the weight");
  }
  // Requantize to the max scale: per shard, dequantize (weight.to(fp16) *
  // scale, a 0-dim fp32 CUDA tensor, so the product is fp16) and quantize with
  // the max scale through the JIT per_tensor_quant_fp8<is_static=true, fp16_t>.
  const at::Tensor max_scale = weight_scale.max();
  const auto requant = kernels_.tvm_function("per_tensor_quant_fp8_true_fp16_t",
                                             "per_tensor_quant_fp8");
  std::int64_t start = 0;
  for (std::size_t index = 0; index < weights.size(); ++index) {
    const std::int64_t width = weights[index].size(0);
    at::Tensor rows = weight.narrow(0, start, width);
    const at::Tensor dequantized = rows.to(at::kHalf) * weight_scale[index];
    at::Tensor requantized = at::empty_like(dequantized, dequantized.options().dtype(at::kFloat8_e4m3fn));
    tvm_ffi_call(requant, device_, dequantized.view(-1), requantized.view(-1),
                 max_scale.view(-1));
    rows.copy_(requantized);
    start += width;
  }
  weight_ = weight;
  weight_scale_ = max_scale;
  input_scale_ = input_scale.to(at::kFloat).max();
  alpha_ = (input_scale_.to(at::kFloat) * weight_scale_.to(at::kFloat)).reshape({1}).contiguous();

  // The package declares whether its target uses the SM120 GEMV dispatch.
  // SM10x uses cuBLASLt for these same shapes.
  const bool use_gemv = std::any_of(kernels_.manifest().artifacts().begin(),
      kernels_.manifest().artifacts().end(), [](const auto& artifact) {
        return artifact.operation.starts_with("sm120_fp8_gemv_");
      });
  if (use_gemv && gemv_supported(1, out_features_, in_features_)) {
    // GEMV config: (rows, k_unroll, warps) = (4, 1, 8) above N 8192,
    // (2, 1, 8) at 8192, else (1, 1, 8); then the PDL argument
    // (is_arch_support_pdl: compute capability major >= 9 on every SM12x).
    const std::int64_t rows = out_features_ > 8192 ? 4 : out_features_ == 8192 ? 2 : 1;
    gemv_module_ = "sm120_fp8_gemv_" + std::to_string(out_features_) + "_" +
                   std::to_string(in_features_) + "_" + std::to_string(rows) + "_1_8_true";
  }
}

at::Tensor ModelOptFp8Linear::static_quant(const at::Tensor& x) const {
  // One program per row, BLOCK = next_power_of_2(K),
  // num_warps = min(max(BLOCK // 256, 1), 8).
  const std::int64_t k = x.size(-1);
  const std::int64_t m = x.numel() / k;
  at::Tensor quantized = at::empty_like(x, x.options().dtype(at::kFloat8_e4m3fn));
  const std::int64_t block = next_power_of_2(k);
  const auto warps = std::min<std::int64_t>(std::max<std::int64_t>(block / 256, 1), 8);
  TritonLaunchArgs args;
  args.pointer(x)
      .pointer(quantized.view(at::kByte))
      .pointer(input_scale_)
      .none()
      .integer(k)   // y_stride
      .integer(k)   // N
      .float32(-448.0f)
      .float32(448.0f)
      .constexpr_int(block)
      .constexpr_dtype("float8e4nv")
      .constexpr_bool(false)  // REPEAT_SCALE
      .constexpr_bool(true);  // USE_PDL
  kernels_.launch_triton("_static_quant_fp8", args, "{'num_warps': " + std::to_string(warps) +
                           ", 'num_stages': 1, 'launch_pdl': True, 'debug': False, "
                           "'instrumentation_mode': ''}",
                         {static_cast<std::uint32_t>(m), 1, 1},
                         current_stream(device_));
  return quantized;
}

at::Tensor ModelOptFp8Linear::bmm(const at::Tensor& quantized) const {
  const std::int64_t m = quantized.size(0);
  // FlashInfer bmm_fp8: A [1, M, K], B = weight.t() [1, K, N]
  // (column-major), per-tensor scales, bf16 D [1, M, N].
  const at::Tensor a = quantized.unsqueeze(0);
  const at::Tensor b = weight_.t().unsqueeze(0);
  at::Tensor out = at::empty({1, m, out_features_},
                             quantized.options().dtype(at::kBFloat16));
  const at::Tensor a_scale = input_scale_.reshape({1});
  const at::Tensor b_scale = weight_scale_.reshape({1});
  const at::Tensor workspace = flashinfer_bmm_fp8_workspace(device_);
  const std::int64_t tactic =
      tuning_.flashinfer_tactic("fp8_gemm", m, out_features_, in_features_);
  std::pair<at::Tensor, std::int64_t> algos;
  if (tactic >= 0) {
    std::lock_guard lock(algos_mutex_);
    auto found = algos_.find(m);
    if (found == algos_.end()) {
      // 100 cuBLASLt heuristics of 64 bytes.
      // FlashInfer 0.7.2's bmm_fp8 binding takes no cuBLAS handle: it uses
      // its own per-thread, per-device cuBLASLt handle.
      at::Tensor buffer = at::empty({100 * 64}, at::TensorOptions().dtype(at::kByte));
      const std::int64_t count =
          tvm_ffi_call(kernels_.tvm_function("gemm", "bmm_fp8_get_algos"), device_, a, b,
                       out, a_scale, b_scale, workspace, buffer)
              .cast<std::int64_t>();
      found = algos_.emplace(m, std::make_pair(buffer, count)).first;
    }
    algos = found->second;
  }
  if (tactic >= 0 && tactic < algos.second) {
    tvm_ffi_call(kernels_.tvm_function("gemm", "bmm_fp8_run_with_algo"), device_, a, b,
                 out, a_scale, b_scale, workspace, algos.first, tactic);
  } else {
    tvm_ffi_call(kernels_.tvm_function("gemm", "bmm_fp8"), device_, a, b, out, a_scale,
                 b_scale, workspace);
  }
  return out.view({m, out_features_});
}

at::Tensor ModelOptFp8Linear::forward(const at::Tensor& x) const {
  if (x.dim() != 2 || x.size(1) != in_features_ || x.scalar_type() != at::kBFloat16 ||
      !x.is_contiguous())
    throw std::invalid_argument("FP8 linear expects a contiguous bf16 [M, K] input");
  const at::Tensor quantized = static_quant(x);
  const std::int64_t m = x.size(0);
  if (m == 1 && !gemv_module_.empty()) {
    at::Tensor out = at::empty({1, out_features_}, x.options());
    tvm_ffi_call(kernels_.tvm_function(gemv_module_, "run"), device_, quantized, weight_,
                 alpha_, out);
    return out;
  }
  if (kda_skinny_gemm_shape(m, in_features_, out_features_) &&
      kernels_.has_module("kda_sm120_fp8_skinny_gemm")) {
    // run_quantized(quantized, weight [K, N] = the [N, K] storage transposed,
    // output_scale = alpha as 0-dim).
    at::Tensor out = at::empty({m, out_features_}, x.options());
    tvm_ffi_call(kernels_.tvm_function("kda_sm120_fp8_skinny_gemm", "run_quantized"),
                 device_, quantized, weight_.t(), alpha_.reshape({}), out);
    return out;
  }
  return bmm(quantized);
}

}  // namespace qvac_grid
