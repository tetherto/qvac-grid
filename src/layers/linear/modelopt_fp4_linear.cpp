#include "qvac_grid/layers/linear/modelopt_fp4_linear.h"

#include <ATen/cuda/CUDAContext.h>

#include "qvac_grid/kernels/tvm_ffi_call.h"
#include "qvac_grid/entrypoints/http_json.h"

#include <algorithm>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>

namespace qvac_grid {
namespace {

// FlashInfer's NVFP4 4over6 wire code for the standard recipe (4over6 off;
// kNVFP44Over6Standard in tensorrt_llm/kernels/nvfp4Recipe.h), the last
// argument of fp4_quantize and silu_and_mul_scaled_nvfp4_experts_quantize.
constexpr std::int64_t kNvfp4StandardRecipe = 0;

std::int64_t round_up(std::int64_t x, std::int64_t multiple) {
  return (x + multiple - 1) / multiple * multiple;
}

// Zero-pad the e4m3 block scales to [roundup(N,128), roundup(K/16,4)] and
// interleave them 128x4.
at::Tensor swizzle_block_scales(const at::Tensor& scales) {
  const std::int64_t rows = scales.size(0);
  const std::int64_t cols = scales.size(1);
  const std::int64_t padded_rows = round_up(rows, 128);
  const std::int64_t padded_cols = round_up(cols, 4);
  at::Tensor padded = at::zeros({1, padded_rows, padded_cols}, scales.options());
  padded.select(0, 0).narrow(0, 0, rows).narrow(1, 0, cols).copy_(scales);
  return padded.reshape({1, padded_rows / 128, 4, 32, padded_cols / 4, 4})
      .permute({0, 1, 4, 3, 2, 5})
      .contiguous()
      .reshape({padded_rows, padded_cols});
}

}  // namespace

FlashinferNvfp4Quantizer::FlashinferNvfp4Quantizer(const PackageKernels& kernels,
    const at::Device& device, std::int64_t k, Nvfp4ScaleLayout layout)
    : device_(device), k_(k), layout_(layout) {
  if (k <= 0 || k % 16)
    throw std::invalid_argument("NVFP4 quantization requires positive K divisible by 16");
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&num_sms_, cudaDevAttrMultiProcessorCount, device.index()));
  const std::string entry = "{\"recipe\":\"flashinfer_nvfp4_quantize\",\"parameters\":{\"K\":" +
      std::to_string(k) + ",\"sf_layout\":\"" +
      (layout == Nvfp4ScaleLayout::Linear ? "linear" : "128x4") + "\"}}";
  json::Value metadata;
  function_ = kernels.cute_dsl_function("flashinfer_nvfp4_quantize", entry,
      "nvfp4_quantize", &metadata);
  block_unit_ = metadata.object().at("block_unit").integer();
  blocks_per_sm_ = metadata.object().at("blocks_per_sm").integer();
  if (block_unit_ <= 0 || blocks_per_sm_ <= 0)
    throw std::runtime_error("NVFP4 quantizer returned invalid launch dimensions");
}

Nvfp4Activation FlashinferNvfp4Quantizer::operator()(const at::Tensor& x,
    const at::Tensor& global_scale) const {
  if (x.dim() != 2 || x.size(1) != k_ || x.scalar_type() != at::kBFloat16 ||
      x.device() != device_ || !x.is_contiguous() || global_scale.device() != device_ ||
      global_scale.scalar_type() != at::kFloat || global_scale.numel() != 1 ||
      !global_scale.is_contiguous())
    throw std::invalid_argument("NVFP4 quantizer requires contiguous BF16 [M,K] and one FP32 device scale");
  const auto m = x.size(0);
  const bool linear = layout_ == Nvfp4ScaleLayout::Linear;
  const auto padded_m = linear ? m : round_up(m, 128);
  const auto cols = linear ? k_ / 16 : round_up(k_ / 16, 4);
  auto values = at::empty({m, k_ / 2}, x.options().dtype(at::kByte));
  auto scales = at::empty({padded_m, cols}, x.options().dtype(at::kByte));
  if (m) {
    // nvfp4_quantize_cute_dsl: linear counts scale blocks, 128x4 counts rows.
    const auto units = linear ? m * (k_ / 16) : padded_m;
    const auto blocks = std::min((units + block_unit_ - 1) / block_unit_,
                                 num_sms_ * blocks_per_sm_);
    if (linear)
      tvm_ffi_call(function_, device_, x, values, scales.view({-1}), m, units, blocks,
                   global_scale.reshape({1}));
    else
      tvm_ffi_call(function_, device_, x, values, scales.view({-1}), m, padded_m, blocks,
                   global_scale.reshape({1}), x.select(0, 0));
  }
  return {values, scales};
}

at::Tensor flashinfer_mm_fp4_workspace(const at::Device& device) {
  static std::mutex mutex;
  static std::map<int, at::Tensor> buffers;
  std::lock_guard lock(mutex);
  auto& buffer = buffers[device.index()];
  if (!buffer.defined())
    // FlashInfer's default workspace size (mm_fp4).
    buffer = at::empty({40 * 1024 * 1024}, at::TensorOptions().device(device).dtype(at::kByte));
  return buffer;
}

ModelOptFp4Linear::ModelOptFp4Linear(TorchCheckpoint& checkpoint,
                                     const std::vector<std::string>& shards,
                                     const PackageKernels& kernels,
                                     const AutotuneTable& tuning,
                                     const at::Device& device, LinearPartition partition)
    : kernels_(kernels), tuning_(tuning), device_(device) {
  if (shards.empty()) throw std::invalid_argument("NVFP4 linear has no shards");
  std::vector<at::Tensor> weights, scales, scale_2, input_scales;
  for (std::size_t i = 0; i < shards.size(); ++i) {
    const auto& shard = shards[i];
    weights.push_back(partition.load(checkpoint, shard + ".weight", device, i));
    scales.push_back(partition.load(checkpoint, shard + ".weight_scale", device, i));
    scale_2.push_back(checkpoint.load(shard + ".weight_scale_2", device).to(at::kFloat).reshape({1}));
    input_scales.push_back(checkpoint.load(shard + ".input_scale", device).to(at::kFloat).reshape({1}));
    if (weights.back().scalar_type() != at::kByte ||
        scales.back().scalar_type() != at::kFloat8_e4m3fn)
      throw std::runtime_error(shard + " is not an NVFP4 (uint8 + e4m3 scale) linear");
  }
  initialize(at::cat(weights, 0).contiguous(), at::cat(scales, 0), at::cat(scale_2),
             at::cat(input_scales));
}

ModelOptFp4Linear::ModelOptFp4Linear(at::Tensor weight, const at::Tensor& weight_scale,
                                     const at::Tensor& weight_scale_2,
                                     const at::Tensor& input_scale,
                                     const PackageKernels& kernels, const AutotuneTable& tuning,
                                     const at::Device& device, std::string backend)
    : kernels_(kernels), tuning_(tuning), device_(device), backend_(std::move(backend)) {
  if (backend_ != "flashinfer_cutlass" && backend_ != "flashinfer_cutedsl")
    throw std::invalid_argument("NVFP4 linear backend not implemented: " + backend_);
  if (weight.scalar_type() != at::kByte || weight_scale.scalar_type() != at::kFloat8_e4m3fn)
    throw std::runtime_error("ModelOpt NVFP4 linear is not uint8 + e4m3 scales");
  initialize(std::move(weight), weight_scale, weight_scale_2, input_scale);
}

void ModelOptFp4Linear::initialize(at::Tensor weight, const at::Tensor& weight_scale,
                                   const at::Tensor& weight_scale_2,
                                   const at::Tensor& input_scale_per_shard) {
  weight_ = weight.contiguous();
  out_features_ = weight_.size(0);
  in_features_ = weight_.size(1) * 2;
  if (out_features_ % 32 != 0 || in_features_ % 32 != 0)
    throw std::runtime_error(
        "NVFP4 weights needing pad_nvfp4_weight padding are not supported");
  // Scalars reduce over shards without rescaling the block scales.
  const at::Tensor input_scale = input_scale_per_shard.max().to(at::kFloat);
  const at::Tensor max_weight_scale_2 = weight_scale_2.max().to(at::kFloat);
  alpha_ = (input_scale * max_weight_scale_2).to(at::kFloat);
  input_scale_inv_ = (1 / input_scale).to(at::kFloat).reshape({1});
  // modelopt_quant.py process_weights_after_loading pads and interleaves the
  // scales on the host and moves them to the device; then
  // alias_or_bind_derived_param copies them into the loaded weight_scale
  // when padding left the shape unchanged, so the device keeps the loaded
  // allocation. A padded result is bound as a new tensor.
  const at::Tensor source = weight_scale.view(at::kByte);
  const at::Tensor swizzled = swizzle_block_scales(source.cpu()).to(source.device());
  if (source.is_contiguous() && swizzled.sizes() == source.sizes()) {
    source.copy_(swizzled);
    weight_scale_ = source;
  } else {
    weight_scale_ = swizzled;
  }
  if (backend_ == "flashinfer_cutedsl") {
    cute_quantize_ = std::make_unique<FlashinferNvfp4Quantizer>(kernels_, device_,
        in_features_, Nvfp4ScaleLayout::Swizzled128x4);
    return;
  }
  // Quantization-owned package data declares the optional GEMM
  // specializations. The package target supplies the hardware boundary.
  for (const auto& file : kernels_.manifest().data_files()) {
    if (file.name != "fp4_gemm_policy") continue;
    for (const auto& value : kernels_.data("fp4_gemm_policy").object().at("entries").array()) {
      const auto& row = value.object();
      if (row.at("k").integer() != in_features_ || row.at("n").integer() != out_features_) continue;
      kda_gemm_.emplace(row.at("m").integer(), kernels_.cute_dsl_function(
          row.at("operation").string(), row.at("entry").string(), row.at("symbol").string()));
    }
  }
}

Nvfp4Activation ModelOptFp4Linear::quantize(const at::Tensor& x) const {
  if (cute_quantize_) return (*cute_quantize_)(x, input_scale_inv_);
  // flashinfer fp4_quantize(x, input_scale_inv, sf_vec_size=16,
  // sf_use_ue8m0=False, is_sf_swizzled_layout=True, is_sf_8x4_layout=False,
  // enable_pdl=True) -> fp4_quantize_sm100. Without nvfp4_4over6, FlashInfer
  // 0.7.2 resolves it from FLASHINFER_NVFP4_4OVER6* (unset by default: 4over6
  // off, wire code kNVFP44Over6Standard = 0). This code takes no behaviour from
  // environment variables and always sends code 0.
  const std::int64_t m = x.size(0);
  const std::int64_t k = x.size(1);
  const std::int64_t scale_cols = round_up(k / 16, 4);
  at::Tensor values = at::empty({m, k / 2}, x.options().dtype(at::kByte));
  at::Tensor scales = at::empty({round_up(m, 128) * scale_cols}, x.options().dtype(at::kByte));
  tvm_ffi_call(kernels_.tvm_function("fp4_quantization_120f", "fp4_quantize"), device_,
               x, input_scale_inv_, values, scales, std::int64_t{16}, false, true, false,
               false, true, kNvfp4StandardRecipe);
  return {values, scales.view({-1, scale_cols})};
}

at::Tensor ModelOptFp4Linear::forward(const Nvfp4Activation& x) const {
  const std::int64_t m = x.values.size(0);
  if (x.values.size(1) * 2 != in_features_)
    throw std::invalid_argument("NVFP4 activation has the wrong K");
  at::Tensor out = at::empty({m, out_features_},
                             x.values.options().dtype(at::kBFloat16));
  if (backend_ == "flashinfer_cutedsl") {
    if (m == 0) return out;
    auto found = cute_gemm_.find(m);
    if (found == cute_gemm_.end()) {
      json::Value::Object parameters{{"M", json::Value(m)},
          {"N", json::Value(out_features_)}, {"K", json::Value(in_features_)}};
      if (const auto* tactic = tuning_.flashinfer_tactic_value(
              "fp4_gemm", "CuteDSLFp4GemmRunner", m, out_features_, in_features_))
        parameters.emplace("tactic", *tactic);
      const auto entry = http_json::serialize_json(json::Value(json::Value::Object{
          {"recipe", json::Value(std::string("flashinfer_mm_fp4"))},
          {"parameters", json::Value(std::move(parameters))}}));
      json::Value metadata;
      auto function = kernels_.cute_dsl_function("flashinfer_mm_fp4", entry, "mm_fp4", &metadata);
      found = cute_gemm_.emplace(m, CuteGemm{function, metadata.object().at("swap_ab").boolean()}).first;
    }
    const auto& gemm = found->second;
    const auto sf_m = (m + 127) / 128, sf_n = (out_features_ + 127) / 128;
    const auto sf_k = (in_features_ / 16 + 3) / 4;
    auto launch_out = gemm.swap_ab ? out.as_strided(out.sizes(), {1, m}) : out;
    tvm_ffi_call(gemm.function, device_, gemm.swap_ab ? weight_ : x.values,
                 gemm.swap_ab ? x.values : weight_, launch_out,
                 gemm.swap_ab ? sf_n : sf_m, gemm.swap_ab ? sf_m : sf_n, sf_k,
                 gemm.swap_ab ? weight_scale_.data_ptr() : x.scales.data_ptr(),
                 gemm.swap_ab ? x.scales.data_ptr() : weight_scale_.data_ptr(), alpha_.reshape({1}));
    return out;
  }
  if (const auto kda = kda_gemm_.find(m); kda != kda_gemm_.end()) {
    {
      // The KDA GEMM call: kernel(input, weight.T = the [N, K/2]
      // weight, output, sf_m, sf_n, sf_k, input_sf.data_ptr(),
      // weight_sf.T.data_ptr() = the swizzled weight scales, alpha[1]).
      const auto ceil_div = [](std::int64_t a, std::int64_t b) { return (a + b - 1) / b; };
      tvm_ffi_call(kda->second, device_, x.values, weight_, out,
                   ceil_div(m, 128), ceil_div(out_features_, 128),
                   ceil_div(in_features_ / 16, 4), x.scales.data_ptr(),
                   weight_scale_.data_ptr(), alpha_.reshape({1}));
      return out;
    }
  }
  const std::int64_t tactic =
      tuning_.flashinfer_tactic("fp4_gemm", m, out_features_, in_features_);
  // The CUTLASS FP4 GEMM: fp4_gemm(a, b.T, a_descale, b_descale.T, alpha, out,
  // workspace, tactic) with b = weight.T, i.e. the [N, K/2] weight and its
  // [N_pad, K/16] swizzled scales.
  tvm_ffi_call(kernels_.tvm_function("fp4_gemm_cutlass_sm120", "fp4_gemm"), device_,
               x.values, weight_, x.scales, weight_scale_, alpha_, out,
               flashinfer_mm_fp4_workspace(device_), tactic);
  return out;
}

at::Tensor ModelOptFp4Linear::forward(const at::Tensor& x) const {
  if (x.dim() != 2 || x.size(1) != in_features_ || x.scalar_type() != at::kBFloat16 ||
      !x.is_contiguous())
    throw std::invalid_argument("NVFP4 linear expects a contiguous bf16 [M, K] input");
  return forward(quantize(x));
}

Nvfp4Activation silu_and_mul_nvfp4_quantize(const PackageKernels& kernels,
                                            const at::Tensor& gate_up,
                                            const at::Tensor& global_scale) {
  // flashinfer silu_and_mul_scaled_nvfp4_experts_quantize(gate_up[None],
  // masked_m=[M], global_scale) with l = 1 expert.
  const std::int64_t m = gate_up.size(0);
  const std::int64_t k = gate_up.size(1) / 2;
  const std::int64_t scale_k = k / 16;
  const std::int64_t padded_k = round_up(scale_k, 4);
  const std::int64_t padded_m = round_up(m, 128);
  at::Tensor values = at::empty({m, k / 2}, gate_up.options().dtype(at::kByte));
  at::Tensor scales = at::empty({padded_m, padded_k / 4}, gate_up.options().dtype(at::kInt));
  // masked_m is cached per token count, so a replayed graph does not refill
  // it.
  const at::Tensor mask = [&] {
    static std::mutex mutex;
    static std::map<std::pair<int, std::int64_t>, at::Tensor> cache;
    std::lock_guard lock(mutex);
    auto& entry = cache[{gate_up.device().index(), m}];
    if (!entry.defined()) entry = at::full({1}, m, gate_up.options().dtype(at::kInt));
    return entry;
  }();
  tvm_ffi_call(kernels.tvm_function("fp4_quantization_120f",
                                    "silu_and_mul_scaled_nvfp4_experts_quantize"),
               gate_up.device(), OwnedTensor{values}, OwnedTensor{scales},
               OwnedTensor{gate_up}, OwnedTensor{global_scale.reshape({1}).contiguous()},
               OwnedTensor{mask}, true, kNvfp4StandardRecipe);
  // The scales in the kernel buffer's own order, as uint8
  // [padded_m, padded_k].
  return {values, scales.view(at::kByte).view({padded_m, padded_k})};
}

}  // namespace qvac_grid
