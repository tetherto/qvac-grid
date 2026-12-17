#include "qvac_grid/layers/quantization/mxfp8_quantize.h"

#include "qvac_grid/kernels/tvm_ffi_call.h"

#include <c10/cuda/CUDAException.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace qvac_grid {
namespace {

constexpr std::int64_t kSfVecSize = 32;

std::int64_t round_up(std::int64_t x, std::int64_t multiple) {
  return (x + multiple - 1) / multiple * multiple;
}

std::int64_t ceil_div(std::int64_t a, std::int64_t b) { return (a + b - 1) / b; }

}  // namespace

FlashinferMxfp8Quantizer::FlashinferMxfp8Quantizer(const PackageKernels& kernels,
                                                   const at::Device& device, std::int64_t k,
                                                   Mxfp8ScaleLayout layout)
    : device_(device), k_(k), layout_(layout) {
  if (k <= 0 || k % kSfVecSize)
    throw std::invalid_argument("MXFP8 quantization requires a positive K divisible by 32");
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&num_sms_, cudaDevAttrMultiProcessorCount, device.index()));
  const std::string sf_layout = layout == Mxfp8ScaleLayout::Linear ? "linear" : "128x4";
  for (const bool two_threads : {false, true}) {
    const std::string entry = "{\"recipe\":\"flashinfer_mxfp8_quantize\",\"parameters\":{\"K\":" +
        std::to_string(k) + ",\"sf_layout\":\"" + sf_layout + "\",\"use_2t\":" +
        (two_threads ? "true" : "false") + "}}";
    json::Value metadata;
    auto& variant = variants_[two_threads ? 1 : 0];
    variant.function = kernels.cute_dsl_function("flashinfer_mxfp8_quantize", entry,
                                                 "mxfp8_quantize", &metadata);
    const auto& fields = metadata.object();
    variant.block_unit = fields.at("block_unit").integer();
    blocks_per_sm_ = fields.at("blocks_per_sm").integer();
    two_threads_threshold_ = fields.at("two_threads_threshold").integer();
    if (variant.block_unit <= 0 || blocks_per_sm_ <= 0 || two_threads_threshold_ <= 0)
      throw std::runtime_error("MXFP8 quantizer returned invalid launch dimensions");
  }
}

Mxfp8Activation FlashinferMxfp8Quantizer::operator()(const at::Tensor& input) const {
  if (input.dim() != 2 || input.size(1) != k_ || input.scalar_type() != at::kBFloat16 ||
      input.device() != device_ || !input.is_contiguous())
    throw std::invalid_argument("MXFP8 quantizer requires contiguous BF16 [M, K] on its device");
  const auto m = input.size(0);
  const auto sf_cols = k_ / kSfVecSize;
  const bool linear = layout_ == Mxfp8ScaleLayout::Linear;
  const auto padded_m = round_up(m, 128);
  auto values = at::empty({m, k_}, input.options().dtype(at::kByte));
  auto scales = linear ? at::empty({m, sf_cols}, input.options().dtype(at::kByte))
                       : at::empty({padded_m * round_up(sf_cols, 4)},
                                   input.options().dtype(at::kByte));
  if (m) {
    // mxfp8_quantize_cute_dsl needs 16-byte row alignment for vector loads.
    const at::Tensor source = reinterpret_cast<std::uintptr_t>(input.data_ptr()) % 16
        ? input.clone(at::MemoryFormat::Contiguous) : input;
    // MXFP8_2T_SF_THRESHOLD selects two threads per scale block.
    const auto& variant = variants_[m * sf_cols >= two_threads_threshold_ ? 1 : 0];
    const auto target_grid = static_cast<std::int64_t>(num_sms_) * blocks_per_sm_;
    if (linear) {
      const auto total_sf_blocks = m * sf_cols;
      const auto blocks = std::min(ceil_div(total_sf_blocks, variant.block_unit), target_grid);
      tvm_ffi_call(variant.function, device_, source, values, scales.view({-1}),
                   total_sf_blocks, blocks);
    } else {
      const auto blocks = std::min(ceil_div(padded_m, variant.block_unit), target_grid);
      tvm_ffi_call(variant.function, device_, source, values, scales, m, padded_m, blocks);
    }
  }
  return {values.view(at::kFloat8_e4m3fn), scales};
}

at::Tensor block_fp8_scale_to_mxfp8_e8m0(const at::Tensor& weight_scale, std::int64_t n,
                                         std::int64_t k, std::int64_t block_n) {
  if (k % kSfVecSize != 0 || block_n <= 0)
    throw std::invalid_argument("MXFP8 needs a 32-wide K block and K % 32 == 0");
  const auto scale = weight_scale.detach().to(at::kFloat).contiguous();
  if (scale.dim() != 2 || scale.size(0) != ceil_div(n, block_n) || scale.size(1) != k / kSfVecSize)
    throw std::invalid_argument("unexpected block scale shape for an MXFP8 weight [" +
                                std::to_string(n) + ", " + std::to_string(k) + "]");
  const auto bits = scale.view(at::kInt);
  // The exponent of a positive normal power of two is its E8M0 code.
  if (!at::bitwise_and(bits, 0x7FFFFF).eq(0).all().item<bool>() ||
      !scale.gt(0).all().item<bool>())
    throw std::invalid_argument("block scales are not positive powers of two; cannot encode as e8m0");
  const auto e8m0 = at::bitwise_right_shift(bits, 23).to(at::kByte);
  return e8m0.repeat_interleave(block_n, 0).narrow(0, 0, n).contiguous();
}

at::Tensor swizzle_mxfp8_scales_128x4(const at::Tensor& scales) {
  if (scales.dim() != 2 || scales.scalar_type() != at::kByte)
    throw std::invalid_argument("128x4 scale interleave takes uint8 [rows, cols]");
  const auto rows = scales.size(0), cols = scales.size(1);
  const auto padded_rows = round_up(rows, 128), padded_cols = round_up(cols, 4);
  auto padded = at::zeros({padded_rows, padded_cols}, scales.options());
  padded.narrow(0, 0, rows).narrow(1, 0, cols).copy_(scales);
  // Row r, column c lands at ((r / 128) * (padded_cols / 4) + c / 4) * 512 +
  // (r % 32) * 16 + ((r % 128) / 32) * 4 + c % 4.
  return padded.reshape({padded_rows / 128, 4, 32, padded_cols / 4, 4})
      .permute({0, 3, 2, 1, 4})
      .contiguous()
      .reshape({-1});
}

}  // namespace qvac_grid
