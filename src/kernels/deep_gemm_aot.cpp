#include "qvac_grid/kernels/deep_gemm_aot.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/kernels/triton_cubin.h"

#include <c10/cuda/CUDAGraphsC10Utils.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <set>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <tuple>
#include <utility>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace qvac_grid {
namespace {

// The sidecar request for one DeepGEMM instantiation
// (tools/aot/deep_gemm_kernels.py). Header, function and arguments are
// identifiers and numbers, so they need no JSON escaping.
std::string deep_gemm_entry(std::string_view header, std::string_view function,
                            const std::vector<std::string>& arguments) {
  std::string entry = "{\"header\":\"" + std::string(header) + "\",\"function\":\"" +
                      std::string(function) + "\",\"template_arguments\":[";
  for (std::size_t i = 0; i < arguments.size(); ++i) {
    for (const char c : arguments[i]) {
      if (c == '"' || c == '\\' || static_cast<unsigned char>(c) < 0x20)
        throw std::invalid_argument("invalid DeepGEMM template argument " + arguments[i]);
    }
    entry += (i == 0 ? "\"" : ",\"") + arguments[i] + "\"";
  }
  return entry + "]}";
}

std::int64_t ceil_div(std::int64_t value, std::int64_t divisor) {
  return (value + divisor - 1) / divisor;
}

std::int64_t align(std::int64_t value, std::int64_t alignment) {
  return ceil_div(value, alignment) * alignment;
}

void check_cuda(CUresult result, const char* operation) {
  if (result == CUDA_SUCCESS) return;
  const char* name = nullptr;
  const char* message = nullptr;
  cuGetErrorName(result, &name);
  cuGetErrorString(result, &message);
  throw std::runtime_error(
      std::string(operation) + ": " + (name ? name : "CUDA_ERROR") +
      ": " + (message ? message : "unknown CUDA driver error"));
}

CUtensorMapSwizzle tensor_map_swizzle(std::int64_t mode) {
  switch (mode) {
    case 0:
    case 16:
      return CU_TENSOR_MAP_SWIZZLE_NONE;
    case 32:
      return CU_TENSOR_MAP_SWIZZLE_32B;
    case 64:
      return CU_TENSOR_MAP_SWIZZLE_64B;
    case 128:
      return CU_TENSOR_MAP_SWIZZLE_128B;
    default:
      throw std::runtime_error("unsupported DeepGEMM TMA swizzle");
  }
}

CUtensorMap make_tma_2d_raw(
    void* data, std::int64_t element_size, CUtensorMapDataType dtype,
    std::int64_t global_inner, std::int64_t global_outer,
    std::int64_t shared_inner, std::int64_t shared_outer,
    std::int64_t global_outer_stride, std::int64_t swizzle) {
  if (global_inner <= 0 || global_outer <= 0 || shared_inner <= 0 ||
      shared_outer <= 0 || global_outer_stride <= 0) {
    throw std::invalid_argument("invalid DeepGEMM TMA dimensions");
  }
  if (swizzle != 0) {
    shared_inner = swizzle / element_size;
  }
  CUtensorMap result{};
  const cuuint64_t global_dimensions[2] = {
      static_cast<cuuint64_t>(global_inner),
      static_cast<cuuint64_t>(global_outer)};
  const cuuint64_t global_strides[1] = {
      static_cast<cuuint64_t>(global_outer_stride * element_size)};
  const cuuint32_t box_dimensions[2] = {
      static_cast<cuuint32_t>(shared_inner),
      static_cast<cuuint32_t>(shared_outer)};
  constexpr cuuint32_t element_strides[2] = {1, 1};
  check_cuda(
      cuTensorMapEncodeTiled(
          &result, dtype, 2, data, global_dimensions,
          global_strides, box_dimensions, element_strides,
          CU_TENSOR_MAP_INTERLEAVE_NONE, tensor_map_swizzle(swizzle),
          CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
          CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE),
      "cuTensorMapEncodeTiled(DeepGEMM)");
  return result;
}

CUtensorMap make_tma_2d(
    const at::Tensor& tensor, CUtensorMapDataType dtype,
    std::int64_t global_inner, std::int64_t global_outer,
    std::int64_t shared_inner, std::int64_t shared_outer,
    std::int64_t global_outer_stride, std::int64_t swizzle) {
  return make_tma_2d_raw(
      tensor.data_ptr(), tensor.element_size(), dtype, global_inner,
      global_outer, shared_inner, shared_outer, global_outer_stride, swizzle);
}

CUtensorMap make_tma_3d_u8(
    const at::Tensor& tensor, std::int64_t global_dim_0,
    std::int64_t global_dim_1, std::int64_t global_dim_2,
    std::int64_t shared_dim_0, std::int64_t shared_dim_1,
    std::int64_t shared_dim_2, std::int64_t global_stride_0,
    std::int64_t global_stride_1, std::int64_t swizzle) {
  if (tensor.scalar_type() != at::kByte || global_dim_0 <= 0 ||
      global_dim_1 <= 0 || global_dim_2 <= 0 || shared_dim_0 <= 0 ||
      shared_dim_1 <= 0 || shared_dim_2 <= 0 || global_stride_0 <= 0 ||
      global_stride_1 <= 0) {
    throw std::invalid_argument("invalid DeepGEMM uint8 3D TMA dimensions");
  }
  if (swizzle != 0) shared_dim_0 = swizzle;
  CUtensorMap result{};
  const cuuint64_t global_dimensions[3] = {
      static_cast<cuuint64_t>(global_dim_0),
      static_cast<cuuint64_t>(global_dim_1),
      static_cast<cuuint64_t>(global_dim_2)};
  const cuuint64_t global_strides[2] = {
      static_cast<cuuint64_t>(global_stride_0),
      static_cast<cuuint64_t>(global_stride_1)};
  const cuuint32_t box_dimensions[3] = {
      static_cast<cuuint32_t>(shared_dim_0),
      static_cast<cuuint32_t>(shared_dim_1),
      static_cast<cuuint32_t>(shared_dim_2)};
  constexpr cuuint32_t element_strides[3] = {1, 1, 1};
  check_cuda(
      cuTensorMapEncodeTiled(
          &result, CU_TENSOR_MAP_DATA_TYPE_UINT8, 3, tensor.data_ptr(),
          global_dimensions, global_strides, box_dimensions, element_strides,
          CU_TENSOR_MAP_INTERLEAVE_NONE, tensor_map_swizzle(swizzle),
          CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
          CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE),
      "cuTensorMapEncodeTiled(DeepGEMM uint8 3D)");
  return result;
}

CUtensorMap make_tma_3d_raw(
    const at::Tensor& tensor, CUtensorMapDataType dtype,
    std::int64_t global_dim_0, std::int64_t global_dim_1,
    std::int64_t global_dim_2, std::int64_t shared_dim_0,
    std::int64_t shared_dim_1, std::int64_t shared_dim_2,
    std::int64_t global_stride_0, std::int64_t global_stride_1,
    std::int64_t swizzle) {
  if (global_dim_0 <= 0 || global_dim_1 <= 0 || global_dim_2 <= 0 ||
      shared_dim_0 <= 0 || shared_dim_1 <= 0 || shared_dim_2 <= 0 ||
      global_stride_0 <= 0 || global_stride_1 <= 0) {
    throw std::invalid_argument("invalid DeepGEMM 3D TMA dimensions");
  }
  if (swizzle != 0) {
    shared_dim_0 = swizzle / tensor.element_size();
  }
  CUtensorMap result{};
  const cuuint64_t global_dimensions[3] = {
      static_cast<cuuint64_t>(global_dim_0),
      static_cast<cuuint64_t>(global_dim_1),
      static_cast<cuuint64_t>(global_dim_2)};
  const cuuint64_t global_strides[2] = {
      static_cast<cuuint64_t>(global_stride_0 * tensor.element_size()),
      static_cast<cuuint64_t>(global_stride_1 * tensor.element_size())};
  const cuuint32_t box_dimensions[3] = {
      static_cast<cuuint32_t>(shared_dim_0),
      static_cast<cuuint32_t>(shared_dim_1),
      static_cast<cuuint32_t>(shared_dim_2)};
  constexpr cuuint32_t element_strides[3] = {1, 1, 1};
  check_cuda(
      cuTensorMapEncodeTiled(
          &result, dtype, 3, tensor.data_ptr(), global_dimensions,
          global_strides, box_dimensions, element_strides,
          CU_TENSOR_MAP_INTERLEAVE_NONE, tensor_map_swizzle(swizzle),
          CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
          CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE),
      "cuTensorMapEncodeTiled(DeepGEMM 3D)");
  return result;
}

CUtensorMap make_tma_3d_fp32(
    const at::Tensor& tensor,
    std::int64_t global_dim_0,
    std::int64_t global_dim_1,
    std::int64_t global_dim_2,
    std::int64_t shared_dim_0,
    std::int64_t shared_dim_1,
    std::int64_t shared_dim_2,
    std::int64_t global_stride_0,
    std::int64_t global_stride_1,
    std::int64_t swizzle) {
  if (global_dim_0 <= 0 || global_dim_1 <= 0 || global_dim_2 <= 0 ||
      shared_dim_0 <= 0 || shared_dim_1 <= 0 || shared_dim_2 <= 0 ||
      global_stride_0 <= 0 || global_stride_1 <= 0) {
    throw std::invalid_argument("invalid DeepGEMM 3D TMA dimensions");
  }
  if (swizzle != 0) {
    shared_dim_0 = swizzle / static_cast<std::int64_t>(sizeof(float));
  }
  CUtensorMap result{};
  const cuuint64_t global_dimensions[3] = {
      static_cast<cuuint64_t>(global_dim_0),
      static_cast<cuuint64_t>(global_dim_1),
      static_cast<cuuint64_t>(global_dim_2)};
  const cuuint64_t global_strides[2] = {
      static_cast<cuuint64_t>(global_stride_0 * sizeof(float)),
      static_cast<cuuint64_t>(global_stride_1 * sizeof(float))};
  const cuuint32_t box_dimensions[3] = {
      static_cast<cuuint32_t>(shared_dim_0),
      static_cast<cuuint32_t>(shared_dim_1),
      static_cast<cuuint32_t>(shared_dim_2)};
  constexpr cuuint32_t element_strides[3] = {1, 1, 1};
  check_cuda(
      cuTensorMapEncodeTiled(
          &result, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 3, tensor.data_ptr(),
          global_dimensions, global_strides, box_dimensions, element_strides,
          CU_TENSOR_MAP_INTERLEAVE_NONE, tensor_map_swizzle(swizzle),
          CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
          CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE),
      "cuTensorMapEncodeTiled(DeepGEMM 3D)");
  return result;
}

// Package-selected launch ABI; hardware selection belongs to the package.
bool uses_umma_mqa(const PackageKernels& kernels) {
  const auto& files = kernels.manifest().data_files();
  if (std::none_of(files.begin(), files.end(), [](const auto& f) {
        return f.name == "kernel_dispatch";
      })) return false;
  const auto& policy = kernels.data("kernel_dispatch").object();
  const auto it = policy.find("mqa_logits");
  if (it == policy.end()) return false;
  const auto& abi = it->second.object().at("abi").string();
  if (abi != "umma") throw std::invalid_argument("unsupported package MQA launch ABI: " + abi);
  return true;
}

// sgl-deep-gemm 0.2.3.post2 get_mqa_logits_smem_size, legacy FP8 inputs
// and FP32 reduction, three Q/TMEM stages and five KV stages.
std::int64_t umma_mqa_shared_bytes(std::int64_t heads, std::int64_t head_dim) {
  const auto block_q = 128 / heads;
  const auto swizzle_alignment = 8 * head_dim;
  std::int64_t bytes = 0;
  const auto region = [&](std::int64_t size, std::int64_t alignment) {
    bytes = align(bytes, alignment) + size;
  };
  region(3 * align(block_q * heads, 8) * head_dim, swizzle_alignment);
  region(5 * 256 * head_dim, swizzle_alignment);
  region(3 * 4, 128);
  region(5 * 256 * 4, 128);
  region(3 * align(block_q * align(heads * 4, 16), 128), 128);
  region(2 * (3 + 5 + 3) * 8, 8);
  region(4, 4);
  return align(bytes, swizzle_alignment);
}

// The sgl-deep-gemm SM90 heuristic (SM90ArchSpec and get_best_config) for the
// descriptors native callers build: K-major A and B, no accumulation, no swap
// AB, default heuristics runtime (block N a multiple of 16), 128- or 32-element
// scale blocks. The integer and float conversions are the C++ heuristic's, so
// the same configuration is picked.
enum class Sm90Kernel { kNoSF, k1D2D };

struct Sm90GemmDesc {
  Sm90Kernel kernel{};
  bool batched{};  // GemmType::Batched, else GemmType::Normal
  std::int64_t m{}, n{}, k{}, num_groups{};
  std::int64_t ab_bytes{};  // element size of A and B
  std::int64_t cd_bytes{};  // element size of D (BF16)
  std::int64_t num_sms{};
  std::int64_t sf_granularity = 128;
};

constexpr std::int64_t kSm90SharedCapacity = 232448;  // SM90ArchSpec::smem_capacity

std::int64_t swizzle_mode(std::int64_t block, std::int64_t element_bytes) {
  for (const std::int64_t mode : {128, 64, 32, 16}) {
    if (block * element_bytes % mode == 0) return mode;
  }
  throw std::runtime_error("unreachable DeepGEMM swizzle");
}

// get_storage_config and get_pipeline_config for one layout.
DeepGemmSm90GemmConfig sm90_config(const Sm90GemmDesc& desc, std::int64_t block_m,
                                   std::int64_t block_n, std::int64_t cluster_m,
                                   std::int64_t cluster_n) {
  constexpr std::int64_t kMaxStages = 16;
  const std::int64_t block_k = 128 / desc.ab_bytes;
  DeepGemmSm90GemmConfig config{
      .block_m = block_m,
      .block_n = block_n,
      .block_k = block_k,
      .cluster_m = cluster_m,
      .cluster_n = cluster_n,
      .swizzle_a = swizzle_mode(block_k, desc.ab_bytes),
      .swizzle_b = swizzle_mode(block_k, desc.ab_bytes),
      .swizzle_cd = swizzle_mode(block_n, desc.cd_bytes),
      .tma_threads = 128,
      .math_threads = block_m <= 64 ? 128 : 256,
  };
  const std::int64_t shared_cd = align(block_m * block_n * desc.cd_bytes, 1024);
  const std::int64_t shared_barriers = kMaxStages * 8 * 2;
  const std::int64_t shared_a = block_m * block_k * desc.ab_bytes;
  const std::int64_t shared_b = block_n * block_k * desc.ab_bytes;
  const bool block32 = desc.sf_granularity == 32;
  const std::int64_t scale_k = block32 ? 32 : block_k;
  const std::int64_t shared_sfa =
      desc.kernel == Sm90Kernel::kNoSF ? 0 : align(block_m * (block_k / scale_k) * 4, 128);
  const std::int64_t uniform_sfb = block32 ? block_n / 32 : (block_k % block_n == 0 ? 1 : 2);
  const std::int64_t shared_extra_sfb =
      desc.kernel == Sm90Kernel::k1D2D ? align(ceil_div(desc.k, scale_k) * 4 * uniform_sfb, 8)
                                       : 0;
  const std::int64_t extra = shared_cd + shared_barriers + shared_extra_sfb;
  const std::int64_t per_stage = shared_a + shared_b + shared_sfa;
  config.stages = std::min((kSm90SharedCapacity - extra) / per_stage, kMaxStages);
  config.shared_bytes = extra + config.stages * per_stage;
  return config;
}

// get_layout_info's modelled cycles: L1/L2 traffic over wave efficiency.
std::int64_t sm90_cycles(const Sm90GemmDesc& desc, const DeepGemmSm90GemmConfig& config) {
  const std::int64_t blocks = ceil_div(desc.m, config.block_m) *
                              ceil_div(desc.n, config.block_n) * desc.num_groups;
  const std::int64_t waves = ceil_div(blocks, desc.num_sms);
  const int l2_bandwidth = static_cast<int>(
      std::min(64. * static_cast<double>(desc.num_sms), 8e6 / (1.3e3)));
  const int l1_bandwidth = static_cast<int>(128 * desc.num_sms);
  const std::int64_t bytes_l2_ab =
      desc.k * (config.block_m / config.cluster_n + config.block_n / config.cluster_m) *
      desc.ab_bytes;
  const std::int64_t bytes_l1_ab = desc.k * (config.block_m + config.block_n) * desc.ab_bytes;
  const std::int64_t bytes_l1_tc =
      desc.k * (std::max<std::int64_t>(64, config.block_m) + config.block_n) * desc.ab_bytes +
      config.block_m * config.block_n * desc.cd_bytes;
  const std::int64_t bytes_cd = config.block_m * config.block_n * desc.cd_bytes;
  const std::int64_t l2_cycles = (bytes_l2_ab + bytes_cd) * blocks / l2_bandwidth;
  const std::int64_t l1_cycles = (bytes_l1_ab + bytes_l1_tc + bytes_cd) * blocks / l1_bandwidth;
  const float wave_efficiency =
      static_cast<float>(blocks) / static_cast<float>(waves * desc.num_sms);
  if (config.cluster_m * config.cluster_n > 1 && waves <= 1)
    return std::numeric_limits<std::int64_t>::max();
  return static_cast<std::int64_t>(
      static_cast<float>(std::max(l1_cycles, l2_cycles)) / wave_efficiency);
}

// get_best_config<SM90ArchSpec>: the first candidate of
// get_layout_candidates' enumeration with the fewest modelled cycles.
DeepGemmSm90GemmConfig sm90_best_config(const Sm90GemmDesc& desc) {
  if (desc.m <= 0 || desc.n <= 0 || desc.k <= 0 || desc.num_groups <= 0 ||
      desc.num_sms <= 0 || desc.num_sms % 2 != 0) {
    throw std::invalid_argument("invalid DeepGEMM GEMM descriptor");
  }
  const bool block32 = desc.sf_granularity == 32;
  const std::int64_t block_k = 128 / desc.ab_bytes;
  const std::int64_t short_k = 8 * block_k;
  const bool allow_small_m = !block32 || desc.k <= 2 * short_k;
  std::vector<std::int64_t> block_m_candidates = {64, 128};
  if (desc.m <= 16 && allow_small_m) block_m_candidates.push_back(16);
  if (desc.m <= 32 && allow_small_m) block_m_candidates.push_back(32);
  block_m_candidates.push_back(256);  // BF16 output
  const std::int64_t block_n_end = desc.kernel == Sm90Kernel::k1D2D ? (block32 ? 128 : 192) : 256;
  const std::int64_t max_cluster = (desc.batched || block32) ? 1 : 2;  // no multicast for Batched

  std::optional<DeepGemmSm90GemmConfig> best;
  std::int64_t best_cycles = 0;
  for (std::int64_t cluster_m = 1; cluster_m <= max_cluster; ++cluster_m) {
    for (std::int64_t cluster_n = 1; cluster_n <= max_cluster; ++cluster_n) {
      if (cluster_m * cluster_n > 2 || desc.num_sms % (cluster_m * cluster_n) != 0) continue;
      for (const std::int64_t block_m : block_m_candidates) {
        for (std::int64_t block_n = block32 ? 32 : 16; block_n <= block_n_end;
             block_n += block32 ? 32 : 16) {
          if (block32 && block_m > (desc.k <= short_k ? 2 * block_k : block_k)) continue;
          // 1D2D kernel unroll requirement.
          if (desc.kernel == Sm90Kernel::k1D2D && block_n > block_k &&
              block_n % (block_n - block_k) != 0 && block_k % (block_n - block_k) != 0)
            continue;
          if (block_m > 128 && block_n > 128) continue;
          const DeepGemmSm90GemmConfig config =
              sm90_config(desc, block_m, block_n, cluster_m, cluster_n);
          if (config.swizzle_a % 64 != 0 || config.swizzle_b % 64 != 0) continue;
          if (config.stages < 3 || (block_m * block_n < 128 * 192 && config.stages < 4))
            continue;
          const std::int64_t cycles = sm90_cycles(desc, config);
          if (best && cycles >= best_cycles) continue;
          best_cycles = cycles;
          best = config;
        }
      }
    }
  }
  if (!best) throw std::runtime_error("no DeepGEMM SM90 layout candidate");
  return *best;
}

}  // namespace

DeepGemmSm90GemmConfig deep_gemm_sm90_bf16_config(
    std::int64_t m, std::int64_t n, std::int64_t k, std::int64_t num_sms) {
  return sm90_best_config(Sm90GemmDesc{.kernel = Sm90Kernel::kNoSF,
                                       .batched = false,
                                       .m = m, .n = n, .k = k, .num_groups = 1,
                                       .ab_bytes = 2, .cd_bytes = 2,
                                       .num_sms = num_sms});
}

DeepGemmSm90GemmConfig deep_gemm_sm90_fp8_config(
    std::int64_t m, std::int64_t n, std::int64_t k, std::int64_t num_groups,
    bool batched, std::int64_t num_sms, std::int64_t sf_granularity) {
  if ((sf_granularity != 128 && sf_granularity != 32) ||
      (sf_granularity == 32 && (batched || num_groups != 1)))
    throw std::invalid_argument("unsupported DeepGEMM FP8 scale recipe");
  return sm90_best_config(Sm90GemmDesc{.kernel = Sm90Kernel::k1D2D,
                                       .batched = batched,
                                       .m = m, .n = n, .k = k, .num_groups = num_groups,
                                       .ab_bytes = 1, .cd_bytes = 2,
                                       .num_sms = num_sms,
                                       .sf_granularity = sf_granularity});
}

namespace {

// A boolean environment variable: true/1/yes/y or false/0/no/n, any case.
bool env_flag_enabled(const char* name, bool fallback) {
  const char* value = std::getenv(name);
  if (value == nullptr) return fallback;
  std::string text(value);
  std::transform(text.begin(), text.end(), text.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  if (text == "true" || text == "1" || text == "yes" || text == "y") return true;
  if (text == "false" || text == "0" || text == "no" || text == "n") return false;
  throw std::invalid_argument("\"" + text + "\" is not a valid boolean value for " + name);
}

}  // namespace

// SM90FP8Gemm1D2DRuntime::compile_and_launch's template arguments.
// Block32 compiles N/K. With 128-element scales fp8_gemm_nt compiles no dimension in
// (sgl-deep-gemm's compiled_dims='') except N for a wide single-CTA
// 128-row tile, which keeps it free of register spills; fp8_einsum's
// batched GEMM compiles N and K ("nk").
std::vector<std::string> deep_gemm_sm90_fp8_template_arguments(
    const DeepGemmSm90GemmConfig& config, std::int64_t num_groups, bool batched,
    std::int64_t n, std::int64_t k, std::int64_t num_sms,
    std::int64_t sf_granularity, bool sfb_mn_major) {
  const bool specialize_n = !batched && config.block_m == 128 && config.block_n > 128 &&
                            config.cluster_m * config.cluster_n == 1;
  return {sfb_mn_major ? "cute::UMMA::Major::MN" : "cute::UMMA::Major::K", "0",
          batched || sf_granularity == 32 || specialize_n ? std::to_string(n) : "0",
          batched || sf_granularity == 32 ? std::to_string(k) : "0",
          std::to_string(num_groups),
          std::to_string(config.block_m), std::to_string(config.block_n),
          std::to_string(config.block_k), std::to_string(config.swizzle_a),
          std::to_string(config.swizzle_b), std::to_string(config.swizzle_cd),
          std::to_string(config.stages), std::to_string(config.tma_threads),
          std::to_string(config.math_threads),
          std::to_string(config.cluster_m * config.cluster_n),
          config.cluster_n > 1 ? "true" : "false", std::to_string(num_sms),
          batched ? "GemmType::Batched" : "GemmType::Normal", "cutlass::bfloat16_t",
          "epilogue::transform::EpilogueIdentity", std::to_string(sf_granularity)};
}

std::vector<std::int64_t> deep_gemm_precompile_m_list(std::int64_t chunked_prefill_size) {
  if (!env_flag_enabled("SGLANG_JIT_DEEPGEMM_PRECOMPILE", true)) return {};
  return deep_gemm_precompile_m_list(
      chunked_prefill_size, env_flag_enabled("SGLANG_JIT_DEEPGEMM_FAST_WARMUP", false));
}

std::vector<std::int64_t> deep_gemm_precompile_m_list(std::int64_t chunked_prefill_size,
                                                      bool fast_warmup) {
  std::vector<std::int64_t> m_list;
  if (fast_warmup) {
    // Every small batch for decode, then larger ones with doubling steps.
    for (std::int64_t m = 1; m <= 1024; ++m) m_list.push_back(m);
    const std::int64_t max_prefill_bs =
        chunked_prefill_size >= 1 ? std::min<std::int64_t>(chunked_prefill_size, 32 * 1024)
                                  : 16 * 1024;
    for (std::int64_t next_m = 1024, step = 2; next_m < max_prefill_bs;
         next_m *= 2, step *= 2) {
      for (std::int64_t m = next_m; m < 2 * next_m; m += step) m_list.push_back(m);
    }
    m_list.push_back(max_prefill_bs);
    std::sort(m_list.begin(), m_list.end());
    m_list.erase(std::unique(m_list.begin(), m_list.end()), m_list.end());
    return m_list;
  }
  std::int64_t m_max = 1024 * 16;
  if (chunked_prefill_size < 1) {
    m_max = 1024 * 64;
  } else if (chunked_prefill_size > 8192) {
    m_max = chunked_prefill_size * 2;
  }
  m_max = std::min<std::int64_t>(1024 * 128, m_max);
  for (std::int64_t m = 1; m <= m_max; ++m) m_list.push_back(m);
  return m_list;
}

DeepGemmAot::DeepGemmAot(const PackageKernels& kernels)
    : kernels_(&kernels), device_index_(kernels.device_index()) {
  if (device_index_ < 0 || !kernels.runtime_compile_enabled()) {
    throw std::invalid_argument(
        "DeepGEMM needs a device and a package that compiles kernels at run time");
  }
  // Runtime::get_num_sms: the device's multiprocessor count.
  int multiprocessors = 0;
  if (const cudaError_t status = cudaDeviceGetAttribute(
          &multiprocessors, cudaDevAttrMultiProcessorCount, device_index_);
      status != cudaSuccess) {
    throw std::runtime_error(std::string("cudaDeviceGetAttribute(multiprocessor count): ") +
                             cudaGetErrorString(status));
  }
  num_sms_ = multiprocessors;
  if (cudaDeviceGetAttribute(&arch_major_, cudaDevAttrComputeCapabilityMajor, device_index_) !=
      cudaSuccess)
    arch_major_ = 0;
}

void DeepGemmAot::set_fp8_precompile(std::vector<std::int64_t> m_list) {
  std::lock_guard lock(mutex_);
  fp8_precompile_m_list_ = std::move(m_list);
}

TritonCubin& DeepGemmAot::compile(std::string_view header, std::string_view function,
                                  const std::vector<std::string>& arguments,
                                  std::int64_t threads, std::int64_t cluster_size,
                                  std::int64_t shared_bytes) {
  if (shared_bytes < 0 || shared_bytes > kSm90SharedCapacity)
    throw std::runtime_error("DeepGEMM " + std::string(function) +
                             " needs an invalid amount of shared memory");
  TritonCubin& kernel = kernels_->deep_gemm_cubin(
      deep_gemm_entry(header, function, arguments), static_cast<std::uint32_t>(threads),
      static_cast<std::uint32_t>(cluster_size));
  kernel.reserve_dynamic_shared_bytes(static_cast<std::uint32_t>(shared_bytes));
  return kernel;
}

TritonCubin& DeepGemmAot::transpose_kernel(std::int64_t sf_k, std::int64_t shared_bytes) {
  // get_mn_major_tma_aligned_tensor: 512 threads over 64-row, 128-column
  // blocks; SF_K is compiled in.
  std::lock_guard lock(mutex_);
  auto& kernel = transpose_kernels_[sf_k];
  if (kernel == nullptr) {
    kernel = &compile("deep_gemm/impls/smxx_layout.cuh", "transpose_fp32",
                      {"512", "64", std::to_string(sf_k), "128"}, 512, 1, shared_bytes);
  }
  kernel->reserve_dynamic_shared_bytes(static_cast<std::uint32_t>(shared_bytes));
  return *kernel;
}

const DeepGemmAot::Fp8Kernel& DeepGemmAot::fp8_kernel(
    std::int64_t num_groups, bool batched, std::int64_t m, std::int64_t n,
    std::int64_t k, std::int64_t sf_granularity, bool sfb_mn_major) {
  std::lock_guard lock(mutex_);
  const std::array<std::int64_t, 7> key = {num_groups, batched ? 1 : 0, m, n, k, sf_granularity,
                                           sfb_mn_major ? 1 : 0};
  if (const auto found = fp8_kernels_.find(key); found != fp8_kernels_.end())
    return found->second;
  const DeepGemmSm90GemmConfig config =
      deep_gemm_sm90_fp8_config(m, n, k, num_groups, batched, num_sms_, sf_granularity);
  TritonCubin& kernel = compile(
      "deep_gemm/impls/sm90_fp8_gemm_1d2d.cuh", "sm90_fp8_gemm_1d2d_impl",
      deep_gemm_sm90_fp8_template_arguments(config, num_groups, batched, n, k, num_sms_,
                                            sf_granularity, sfb_mn_major),
      config.tma_threads + config.math_threads, config.cluster_m * config.cluster_n,
      config.shared_bytes);
  return fp8_kernels_
      .emplace(key, Fp8Kernel{config, {&kernel, static_cast<std::uint32_t>(config.shared_bytes)}})
      .first->second;
}

void DeepGemmAot::precompile_fp8(std::int64_t n, std::int64_t k, std::int64_t sf_granularity) {
  std::vector<std::int64_t> m_list;
  {
    std::lock_guard lock(mutex_);
    if (fp8_precompile_m_list_.empty() ||
        !fp8_precompiled_.insert({n, k, sf_granularity}).second) return;
    m_list = fp8_precompile_m_list_;
  }
  // The kernels the M list selects, each once (running the GEMM for every M
  // would compile the same set).
  const auto start = std::chrono::steady_clock::now();
  std::set<std::vector<std::string>> seen;
  std::vector<DeepGemmSm90GemmConfig> configs;
  for (const std::int64_t m : m_list) {
    const DeepGemmSm90GemmConfig config =
        deep_gemm_sm90_fp8_config(m, n, k, 1, false, num_sms_, sf_granularity);
    if (seen.insert(deep_gemm_sm90_fp8_template_arguments(
            config, 1, false, n, k, num_sms_, sf_granularity)).second)
      configs.push_back(config);
  }
  std::cerr << "DeepGEMM JIT pre-compile: GEMM_NT_F8F8BF16 N=" << n << ", K=" << k
            << ", num_groups=1, " << m_list.size() << " Ms: " << configs.size()
            << " kernels\n";
  for (const DeepGemmSm90GemmConfig& config : configs) {
    (void)compile("deep_gemm/impls/sm90_fp8_gemm_1d2d.cuh", "sm90_fp8_gemm_1d2d_impl",
                  deep_gemm_sm90_fp8_template_arguments(config, 1, false, n, k, num_sms_, sf_granularity),
                  config.tma_threads + config.math_threads,
                  config.cluster_m * config.cluster_n, config.shared_bytes);
  }
  std::cerr << "DeepGEMM JIT pre-compile: N=" << n << ", K=" << k << " done in "
            << std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count()
            << " s\n";
}

at::Tensor DeepGemmAot::transpose_fp32(const at::Tensor& input) {
  if (!input.is_cuda() || input.get_device() != device_index_ ||
      input.scalar_type() != at::kFloat || !input.is_contiguous() ||
      (input.dim() != 2 && input.dim() != 3)) {
    throw std::invalid_argument(
        "DeepGEMM transpose requires contiguous CUDA FP32 [MN,K] or [B,MN,K]");
  }
  const std::int64_t batches = input.dim() == 2 ? 1 : input.size(0);
  const std::int64_t mn = input.size(-2);
  const std::int64_t sf_k = input.size(-1);
  if (mn <= 0 || sf_k <= 0 || mn > std::numeric_limits<std::uint32_t>::max()) {
    throw std::invalid_argument("invalid DeepGEMM transpose shape");
  }
  constexpr std::int64_t block_mn = 64;
  constexpr std::int64_t block_sf_k = 128;
  const std::int64_t shared_sf_k = std::min(sf_k, block_sf_k);
  const std::int64_t shared = block_mn * (shared_sf_k + (1 - shared_sf_k % 2)) *
                              static_cast<std::int64_t>(sizeof(float));
  TritonCubin& kernel = transpose_kernel(sf_k, shared);

  const std::int64_t aligned_mn = align(mn, 4);
  at::Tensor output = at::empty_strided(
      {batches, mn, sf_k},
      {aligned_mn * sf_k, 1, aligned_mn},
      input.options());
  void* input_pointer = input.data_ptr();
  void* output_pointer = output.data_ptr();
  std::uint32_t mn_u32 = static_cast<std::uint32_t>(mn);
  kernel.launch(
      static_cast<std::uint32_t>(ceil_div(mn, block_mn) * ceil_div(sf_k, block_sf_k)),
      static_cast<std::uint32_t>(batches), 1,
      {&input_pointer, &output_pointer, &mn_u32},
      reinterpret_cast<CUstream>(
          c10::cuda::getCurrentCUDAStream(device_index_).stream()),
      static_cast<std::uint32_t>(shared));
  return input.dim() == 2 ? output.squeeze(0) : output;
}

at::Tensor DeepGemmAot::fp8_gemm(
    const at::Tensor& a, const at::Tensor& sfa_input,
    const at::Tensor& b, const at::Tensor& sfb, std::int64_t sf_granularity) {
  if (sf_granularity != 32 && sf_granularity != 128)
    throw std::invalid_argument("DeepGEMM FP8 scale granularity must be 32 or 128");
  // fp8_gemm_nt's transform_sf_into_required_layout for SM90 fp32
  // activation scales: get_mn_major_tma_aligned_tensor keeps scales that
  // are already MN-major and TMA-aligned, and transposes contiguous
  // (row-major) ones with transpose_fp32.
  const bool mn_major = sfa_input.dim() == 2 && sfa_input.stride(0) == 1 &&
                        sfa_input.stride(1) == align(sfa_input.size(0), 4);
  const at::Tensor sfa =
      mn_major || !sfa_input.is_cuda() || sfa_input.scalar_type() != at::kFloat ||
              sfa_input.dim() != 2 || !sfa_input.is_contiguous()
          ? sfa_input
          : transpose_fp32(sfa_input);
  if (!a.is_cuda() || !b.is_cuda() || !sfa.is_cuda() || !sfb.is_cuda() ||
      a.get_device() != device_index_ || b.get_device() != device_index_ ||
      sfa.get_device() != device_index_ || sfb.get_device() != device_index_ ||
      a.scalar_type() != at::kFloat8_e4m3fn ||
      b.scalar_type() != at::kFloat8_e4m3fn ||
      sfa.scalar_type() != at::kFloat || sfb.scalar_type() != at::kFloat ||
      a.dim() != 2 || b.dim() != 2 || sfa.dim() != 2 || sfb.dim() != 2 ||
      !a.is_contiguous() || !b.is_contiguous()) {
    throw std::invalid_argument("invalid DeepGEMM FP8 GEMM tensor ABI");
  }
  // SM90 B scales are contiguous, or contiguous after transposing; the
  // kernel reads them K-major when the last dimension is the contiguous one,
  // else MN-major.
  if (!((sfb.stride(1) == 1 && sfb.stride(0) == sfb.size(1)) ||
        (sfb.stride(1) == sfb.size(0) && sfb.stride(0) == 1))) {
    throw std::invalid_argument("DeepGEMM FP8 GEMM B scales are neither K- nor MN-major");
  }
  const bool sfb_mn_major = sfb.stride(1) != 1;
  const std::int64_t m = a.size(0);
  const std::int64_t n = b.size(0);
  const std::int64_t k = a.size(1);
  if (m <= 0 || n <= 0 || k <= 0 || b.size(1) != k || k % sf_granularity != 0 ||
      n % (sf_granularity == 32 ? 8 : 64) != 0 || sfa.size(0) != m ||
      sfa.size(1) != k / sf_granularity ||
      sfa.stride(0) != 1 || sfa.stride(1) != align(m, 4) ||
      sfb.size(0) != ceil_div(n, sf_granularity) || sfb.size(1) != k / sf_granularity ||
      m > std::numeric_limits<std::uint32_t>::max() ||
      n > std::numeric_limits<std::uint32_t>::max() ||
      k > std::numeric_limits<std::uint32_t>::max()) {
    throw std::invalid_argument("invalid DeepGEMM FP8 GEMM shape/layout");
  }
  precompile_fp8(n, k, sf_granularity);
  const Fp8Kernel& selected = fp8_kernel(1, false, m, n, k, sf_granularity, sfb_mn_major);
  const DeepGemmSm90GemmConfig& config = selected.config;
  at::Tensor output = at::empty({m, n}, a.options().dtype(at::kBFloat16));
  CUtensorMap map_a = make_tma_2d(
      a, CU_TENSOR_MAP_DATA_TYPE_UINT8, k, m, config.block_k,
      config.block_m, a.stride(0), config.swizzle_a);
  CUtensorMap map_b = make_tma_2d(
      b, CU_TENSOR_MAP_DATA_TYPE_UINT8, k, n, config.block_k,
      config.block_n, b.stride(0), config.swizzle_b);
  CUtensorMap map_d = make_tma_2d(
      output, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, n, m, config.block_n,
      config.block_m, output.stride(0), config.swizzle_cd);
  CUtensorMap map_sfa = make_tma_2d(
      sfa, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, align(m, 4), k / sf_granularity,
      config.block_m, config.block_k / sf_granularity, align(m, 4), 0);
  void* sfb_pointer = sfb.data_ptr();
  void* grouped_layout = nullptr;
  std::uint32_t m_u32 = static_cast<std::uint32_t>(m);
  std::uint32_t n_u32 = static_cast<std::uint32_t>(n);
  std::uint32_t k_u32 = static_cast<std::uint32_t>(k);
  selected.compiled.kernel->launch(
      static_cast<std::uint32_t>(num_sms_), 1, 1,
      {&sfb_pointer, &grouped_layout, &m_u32, &n_u32, &k_u32,
       &map_a, &map_b, &map_d, &map_sfa},
      reinterpret_cast<CUstream>(
          c10::cuda::getCurrentCUDAStream(device_index_).stream()),
      selected.compiled.shared_bytes);
  return output;
}

at::Tensor DeepGemmAot::fp8_einsum_bhr_hdr_bhd(
    const at::Tensor& a, const at::Tensor& sfa,
    const at::Tensor& b, const at::Tensor& sfb) {
  if (!a.is_cuda() || !sfa.is_cuda() || !b.is_cuda() || !sfb.is_cuda() ||
      a.get_device() != device_index_ || sfa.get_device() != device_index_ ||
      b.get_device() != device_index_ || sfb.get_device() != device_index_ ||
      a.scalar_type() != at::kFloat8_e4m3fn ||
      b.scalar_type() != at::kFloat8_e4m3fn ||
      sfa.scalar_type() != at::kFloat || sfb.scalar_type() != at::kFloat ||
      a.dim() != 3 || sfa.dim() != 2 || b.dim() != 3 || sfb.dim() != 3 ||
      !a.is_contiguous() || !b.is_contiguous() || !sfb.is_contiguous()) {
    throw std::invalid_argument("invalid DeepGEMM FP8 einsum tensor ABI");
  }
  const std::int64_t tokens = a.size(0);
  const std::int64_t batches = a.size(1);
  const std::int64_t k = a.size(2);
  const std::int64_t n = b.size(1);
  if (tokens <= 0 || batches <= 1 || n <= 0 || k <= 0 ||
      b.size(0) != batches || b.size(2) != k || k % 128 != 0 ||
      n % 128 != 0 || sfa.size(0) != tokens * batches ||
      sfa.size(1) != k / 128 || sfa.stride(0) != 1 ||
      sfa.stride(1) != align(tokens * batches, 4) ||
      sfb.sizes() != at::IntArrayRef({batches, n / 128, k / 128})) {
    throw std::invalid_argument("invalid DeepGEMM FP8 einsum shape/layout");
  }

  at::Tensor a_batched = a.permute({1, 0, 2});
  at::Tensor sfa_batched =
      sfa.view({tokens, batches, k / 128}).permute({1, 0, 2});
  const std::int64_t aligned_tokens = align(tokens, 4);
  at::Tensor transformed_sfa = at::empty_strided(
      {batches, tokens, k / 128},
      {aligned_tokens * (k / 128), 1, aligned_tokens}, sfa.options());
  transformed_sfa.copy_(sfa_batched);

  at::Tensor output = at::empty(
      {tokens, batches, n}, a.options().dtype(at::kBFloat16));
  at::Tensor d_batched = output.permute({1, 0, 2});
  const Fp8Kernel& selected = fp8_kernel(batches, true, tokens, n, k);
  const DeepGemmSm90GemmConfig& config = selected.config;
  CUtensorMap map_a = make_tma_3d_raw(
      a_batched, CU_TENSOR_MAP_DATA_TYPE_UINT8,
      k, tokens, batches, config.block_k, config.block_m, 1,
      a_batched.stride(1), a_batched.stride(0), config.swizzle_a);
  CUtensorMap map_b = make_tma_3d_raw(
      b, CU_TENSOR_MAP_DATA_TYPE_UINT8,
      k, n, batches, config.block_k, config.block_n, 1,
      b.stride(1), b.stride(0), config.swizzle_b);
  CUtensorMap map_d = make_tma_3d_raw(
      d_batched, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
      n, tokens, batches, config.block_n, config.block_m, 1,
      d_batched.stride(1), d_batched.stride(0), config.swizzle_cd);
  CUtensorMap map_sfa = make_tma_2d_raw(
      transformed_sfa.data_ptr(), transformed_sfa.element_size(),
      CU_TENSOR_MAP_DATA_TYPE_FLOAT32,
      aligned_tokens, (k / 128) * batches, config.block_m, 1,
      aligned_tokens, 0);
  void* sfb_pointer = sfb.data_ptr();
  void* grouped_layout = nullptr;
  std::uint32_t m_u32 = static_cast<std::uint32_t>(tokens);
  std::uint32_t n_u32 = static_cast<std::uint32_t>(n);
  std::uint32_t k_u32 = static_cast<std::uint32_t>(k);
  selected.compiled.kernel->launch(
      static_cast<std::uint32_t>(num_sms_), 1, 1,
      {&sfb_pointer, &grouped_layout, &m_u32, &n_u32, &k_u32,
       &map_a, &map_b, &map_d, &map_sfa},
      reinterpret_cast<CUstream>(
          c10::cuda::getCurrentCUDAStream(device_index_).stream()),
      selected.compiled.shared_bytes);
  return output;
}

DeepGemmAot::HcPrenormOutput DeepGemmAot::hc_prenorm(
    const at::Tensor& residual, const at::Tensor& mixing_weight,
    std::int64_t num_splits) {
  // The SM90 and SM100 HC kernels of the DeepGEMM release the build uses
  // share this tiling; SM100 adds kNumB and the b2/d2 maps (below).
  constexpr std::int64_t kBlockM = 64;
  constexpr std::int64_t kBlockK = 64;
  constexpr std::int64_t kMathThreads = 128;
  constexpr std::int64_t kTmaThreads = 128;
  if (!residual.is_cuda() || !mixing_weight.is_cuda() ||
      residual.get_device() != device_index_ ||
      mixing_weight.get_device() != device_index_ ||
      residual.scalar_type() != at::kBFloat16 ||
      mixing_weight.scalar_type() != at::kFloat ||
      residual.dim() != 2 || mixing_weight.dim() != 2 ||
      !residual.is_contiguous() || !mixing_weight.is_contiguous() ||
      residual.size(0) <= 0 || residual.size(1) != mixing_weight.size(1) ||
      residual.size(0) > std::numeric_limits<std::uint32_t>::max() ||
      num_splits <= 0) {
    throw std::invalid_argument("invalid DeepGEMM HC prenorm tensor ABI");
  }
  const std::int64_t n = mixing_weight.size(0);
  const std::int64_t k = residual.size(1);
  // Only small N, and K in whole blocks.
  if (n <= 0 || n > 32 || n % 8 != 0 || k % kBlockK != 0)
    throw std::invalid_argument("DeepGEMM HC prenorm supports N <= 32 (a multiple of 8) and "
                                "K a multiple of 64, got N=" + std::to_string(n) +
                                " K=" + std::to_string(k));
  const std::int64_t block_n = align(n, 16);
  const std::int64_t swizzle_cd = swizzle_mode(block_n, sizeof(float));
  CompiledKernel compiled;
  {
    std::lock_guard lock(mutex_);
    auto found = hc_prenorm_kernels_.find({n, k, num_splits});
    if (found == hc_prenorm_kernels_.end()) {
      std::string header = "deep_gemm/impls/sm90_tf32_hc_prenorm_gemm.cuh";
      std::string function = "sm90_tf32_hc_prenorm_gemm_impl";
      std::int64_t barriers_per_stage = 2;
      bool device_shared_capacity = false;
      const auto& files = kernels_->manifest().data_files();
      if (std::any_of(files.begin(), files.end(), [](const auto& f) {
            return f.name == "kernel_dispatch";
          })) {
        const auto& policy = kernels_->data("kernel_dispatch").object();
        if (const auto it = policy.find("hc_prenorm"); it != policy.end()) {
          const auto& selection = it->second.object();
          header = selection.at("header").string();
          function = selection.at("function").string();
          barriers_per_stage = selection.at("barriers_per_stage").integer();
          const auto& shared = selection.at("shared_memory").string();
          if (barriers_per_stage <= 0 || shared != "device_capacity")
            throw std::invalid_argument("invalid package HC prenorm launch policy");
          device_shared_capacity = true;
        }
      }
      std::int64_t shared_capacity = kSm90SharedCapacity;
      if (device_shared_capacity) {
        int capacity = 0;
        const auto status = cudaDeviceGetAttribute(&capacity,
            cudaDevAttrMaxSharedMemoryPerBlockOptin, device_index_);
        if (status != cudaSuccess)
          throw std::runtime_error(std::string("cudaDeviceGetAttribute(shared capacity): ") +
                                   cudaGetErrorString(status));
        shared_capacity = capacity;
      }
      // SM100 has full/empty cast barriers in addition to the MMA barriers;
      // SM90 retains the original pipeline and shared-memory calculation.
      std::int64_t stages = 12;
      for (; stages > 0; --stages) {
        const std::int64_t shared = (kBlockM * kBlockK * 2 + block_n * kBlockK * 4) * stages +
                                    kBlockM * swizzle_cd + stages * barriers_per_stage * 8;
        if (shared <= shared_capacity) break;
      }
      if (stages == 0) throw std::runtime_error("no DeepGEMM HC prenorm pipeline fits");
      std::vector<std::string> template_arguments{
          std::to_string(n), std::to_string(k), std::to_string(kBlockM),
          std::to_string(block_n), std::to_string(kBlockK), std::to_string(num_splits),
          std::to_string(swizzle_cd), std::to_string(stages), std::to_string(kMathThreads),
          std::to_string(kTmaThreads)};
      // DeepGEMM 0.2.8's SM100 kernel appends kNumB (1 for tf32_hc_prenorm_gemm,
      // 2 for the _dual variant) and takes tensor_map_b2/tensor_map_d2 after
      // sqr_sum; SM90 keeps the 10-argument template.
      const bool takes_b2_d2 = function == "sm100_tf32_hc_prenorm_gemm_impl";
      if (takes_b2_d2) template_arguments.emplace_back("1");
      // Launched with the whole shared-memory capacity.
      TritonCubin& kernel = compile(
          header, function, template_arguments,
          kMathThreads + kTmaThreads, 1, shared_capacity);
      found = hc_prenorm_kernels_
                  .emplace(std::array<std::int64_t, 3>{n, k, num_splits},
                           CompiledKernel{&kernel,
                                          static_cast<std::uint32_t>(shared_capacity),
                                          takes_b2_d2})
                  .first;
    }
    compiled = found->second;
  }

  const std::int64_t m = residual.size(0);
  HcPrenormOutput output{
      .dot = at::empty(
          {num_splits, m, n}, residual.options().dtype(at::kFloat)),
      .square_sum = at::empty(
          {num_splits, m}, residual.options().dtype(at::kFloat)),
  };
  CUtensorMap map_a = make_tma_2d(
      residual, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, k, m, kBlockK,
      kBlockM, residual.stride(0), swizzle_mode(kBlockK, 2));
  CUtensorMap map_b = make_tma_2d(
      mixing_weight, CU_TENSOR_MAP_DATA_TYPE_TFLOAT32, k, n, kBlockK,
      block_n, mixing_weight.stride(0), swizzle_mode(kBlockK, 4));
  CUtensorMap map_d = num_splits == 1
      ? make_tma_2d(
            output.dot, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, n, m,
            block_n, kBlockM, output.dot.stride(1), swizzle_cd)
      : make_tma_3d_fp32(
            output.dot, n, m, num_splits, block_n, kBlockM, 1,
            output.dot.stride(1), output.dot.stride(0), swizzle_cd);
  std::uint32_t m_u32 = static_cast<std::uint32_t>(m);
  void* square_sum_pointer = output.square_sum.data_ptr();
  // With kNumB = 1 the kernel never reads b2/d2; pass b/d.
  std::vector<void*> arguments{&m_u32, &map_a, &map_b, &map_d, &square_sum_pointer};
  if (compiled.takes_b2_d2) arguments.insert(arguments.end(), {&map_b, &map_d});
  compiled.kernel->launch(
      static_cast<std::uint32_t>(ceil_div(m, kBlockM) * num_splits), 1, 1,
      arguments,
      reinterpret_cast<CUstream>(
          c10::cuda::getCurrentCUDAStream(device_index_).stream()),
      compiled.shared_bytes);
  return output;
}

at::Tensor DeepGemmAot::get_paged_mqa_logits_metadata(
    const at::Tensor& context_lengths, at::Tensor output) {
  if (!context_lengths.is_cuda() || context_lengths.get_device() != device_index_ ||
      context_lengths.scalar_type() != at::kInt || !context_lengths.is_contiguous() ||
      context_lengths.dim() != 2 ||
      context_lengths.size(0) <= 0 || context_lengths.size(0) > std::numeric_limits<std::uint32_t>::max() ||
      context_lengths.size(1) <= 0 || context_lengths.size(1) > std::numeric_limits<std::uint32_t>::max())
    throw std::invalid_argument("DeepGEMM paged-MQA metadata requires contiguous CUDA int32 [batch,next_n]; varlen indices are not implemented");
  if (!output.defined()) output = at::empty({num_sms_ + 1, 2}, context_lengths.options());
  if (output.device() != context_lengths.device() || output.scalar_type() != at::kInt ||
      !output.is_contiguous() || output.sizes() != at::IntArrayRef({num_sms_ + 1, 2}))
    throw std::invalid_argument("DeepGEMM paged-MQA schedule output must be CUDA int32 [device SM count + 1,2]");
  const bool umma = uses_umma_mqa(*kernels_);
  const std::int64_t aligned_batch = align(context_lengths.size(0), 32);
  CompiledKernel compiled;
  {
    std::lock_guard lock(mutex_);
    const auto cache_key = umma ? context_lengths.size(0) * 0x100000000LL + context_lengths.size(1) : aligned_batch;
    auto found = paged_mqa_metadata_kernels_.find(cache_key);
    if (found == paged_mqa_metadata_kernels_.end()) {
      const auto shared = umma ? (context_lengths.size(0) + 1024 / 32 + 1) * 4
                               : aligned_batch * static_cast<std::int64_t>(sizeof(std::uint32_t));
      auto& kernel = umma
          ? compile("deep_gemm/scheduler/sm100_paged_mqa_logits.cuh",
              "sched::sm100_paged_mqa_logits_metadata",
              {std::to_string(context_lengths.size(1)), "true", "false", "256",
               std::to_string(num_sms_)}, 1024, 1, shared)
          : compile("deep_gemm/scheduler/sm90_paged_mqa_logits.cuh",
              "sched::sm90_paged_mqa_logits_metadata",
              {std::to_string(aligned_batch), "256", std::to_string(num_sms_), "false"}, 32, 1, shared);
      found = paged_mqa_metadata_kernels_.emplace(cache_key,
          CompiledKernel{&kernel, static_cast<std::uint32_t>(shared)}).first;
    }
    compiled = found->second;
  }
  std::uint32_t batch = static_cast<std::uint32_t>(context_lengths.size(0));
  std::uint32_t next_n = static_cast<std::uint32_t>(context_lengths.size(1));
  bool context_2d = true;
  void* lengths = context_lengths.data_ptr();
  void* indices = nullptr;
  void* schedule = output.data_ptr();
  if (umma) {
    std::uint32_t total = batch * next_n;
    compiled.kernel->launch(1, 1, 1, {&batch, &total, &lengths, &indices, &schedule},
        reinterpret_cast<CUstream>(c10::cuda::getCurrentCUDAStream(device_index_).stream()), compiled.shared_bytes);
  } else {
    compiled.kernel->launch(1, 1, 1, {&batch, &next_n, &context_2d, &lengths, &indices, &schedule},
        reinterpret_cast<CUstream>(c10::cuda::getCurrentCUDAStream(device_index_).stream()), compiled.shared_bytes);
  }
  return output;
}

at::Tensor DeepGemmAot::fp8_mqa_logits(
    const at::Tensor& query, const at::Tensor& key,
    const at::Tensor& key_scale, const at::Tensor& weights,
    const at::Tensor& key_start, const at::Tensor& key_end,
    std::int64_t max_seqlen_k, bool clean_logits) {
  constexpr std::int64_t kHeadDim = 128;
  constexpr std::int64_t kBlockKv = 256;
  constexpr std::int64_t kTmaThreads = 128;
  constexpr std::int64_t kMathThreads = 512;
  constexpr std::int64_t kQStages = 3;
  constexpr std::int64_t kKvStages = 3;
  if (!query.is_cuda() || !key.is_cuda() || !key_scale.is_cuda() ||
      !weights.is_cuda() || !key_start.is_cuda() || !key_end.is_cuda() ||
      query.get_device() != device_index_ || key.get_device() != device_index_ ||
      key_scale.get_device() != device_index_ ||
      weights.get_device() != device_index_ ||
      key_start.get_device() != device_index_ ||
      key_end.get_device() != device_index_ ||
      query.scalar_type() != at::kFloat8_e4m3fn ||
      key.scalar_type() != at::kFloat8_e4m3fn ||
      key_scale.scalar_type() != at::kFloat ||
      weights.scalar_type() != at::kFloat ||
      key_start.scalar_type() != at::kInt ||
      key_end.scalar_type() != at::kInt ||
      query.dim() != 3 || key.dim() != 2 || key_scale.dim() != 1 ||
      weights.dim() != 2 || key_start.dim() != 1 || key_end.dim() != 1 ||
      !query.is_contiguous() || !key.is_contiguous() ||
      !key_scale.is_contiguous() || !weights.is_contiguous() ||
      !key_start.is_contiguous() || !key_end.is_contiguous()) {
    throw std::invalid_argument("invalid DeepGEMM MQA tensor ABI");
  }
  const std::int64_t query_tokens = query.size(0);
  const std::int64_t key_tokens = key.size(0);
  const std::int64_t kHeads = query.size(1);
  const std::int64_t kBlockQ = 128 / std::max<std::int64_t>(1, kHeads);
  const bool compressed = max_seqlen_k > 0;
  const std::int64_t width = compressed ? max_seqlen_k : key_tokens;
  if (query_tokens <= 0 || key_tokens <= 0 ||
      (kHeads != 32 && kHeads != 64) || query.size(2) != kHeadDim ||
      key.size(1) != kHeadDim || key_scale.size(0) < key_tokens ||
      weights.sizes() != at::IntArrayRef({query_tokens, kHeads}) ||
      key_start.size(0) != query_tokens || key_end.size(0) != query_tokens ||
      max_seqlen_k < 0 || (compressed && clean_logits) ||
      query_tokens > std::numeric_limits<std::uint32_t>::max() ||
      key_tokens > std::numeric_limits<std::uint32_t>::max() ||
      max_seqlen_k > std::numeric_limits<std::uint32_t>::max()) {
    throw std::invalid_argument("invalid DeepGEMM MQA shape");
  }
  const bool umma = uses_umma_mqa(*kernels_);
  CompiledKernel compiled;
  {
    std::lock_guard lock(mutex_);
    const std::array<std::int64_t, 3> cache_key{kHeads, compressed, clean_logits};
    auto found = fp8_mqa_logits_kernels_.find(cache_key);
    if (found == fp8_mqa_logits_kernels_.end()) {
      if (umma) {
        const auto shared = umma_mqa_shared_bytes(kHeads, kHeadDim);
        auto& kernel = compile("deep_gemm/impls/sm100_mqa_logits.cuh", "sm100_mqa_logits",
            {std::to_string(kHeads), std::to_string(kHeadDim), "false",
             compressed ? "true" : "false", clean_logits ? "true" : "false", "false",
             std::to_string(kBlockQ), "256", "3", "5", std::to_string(num_sms_),
             "128", "256", "cutlass::float_e4m3_t", "float", "float"}, 384, 1, shared);
        found = fp8_mqa_logits_kernels_.emplace(cache_key,
            CompiledKernel{&kernel, static_cast<std::uint32_t>(shared)}).first;
      } else {
        const std::int64_t shared =
            kQStages * kBlockQ * kHeads * kHeadDim +
            kKvStages * kBlockKv * kHeadDim +
            kQStages * kBlockQ * kHeads * static_cast<std::int64_t>(sizeof(float)) +
            kKvStages * kBlockKv * static_cast<std::int64_t>(sizeof(float)) +
            (kQStages * 2 + kKvStages * 2 + (kMathThreads / 128) * 2) * 8 + 4;
        // SM90 uses BLOCK_Q = 128 / heads for both layouts. Pooled ragged
        // prefill requests cleaning; existing callers leave it disabled.
        TritonCubin& kernel = compile(
            "deep_gemm/impls/sm90_fp8_mqa_logits.cuh", "sm90_fp8_mqa_logits",
            {std::to_string(kHeads), std::to_string(kHeadDim), compressed ? "true" : "false", clean_logits ? "true" : "false",
             std::to_string(kBlockQ),
             std::to_string(kBlockKv), std::to_string(kQStages), std::to_string(kKvStages),
             std::to_string(num_sms_), std::to_string(kTmaThreads),
             std::to_string(kMathThreads), "float"},
            kTmaThreads + kMathThreads, 1, shared);
        found = fp8_mqa_logits_kernels_.emplace(cache_key,
            CompiledKernel{&kernel, static_cast<std::uint32_t>(shared)}).first;
      }
    }
    compiled = found->second;
  }

  const std::int64_t aligned_rows = align(query_tokens, kBlockQ);
  // Uncompressed stores start at each row's key_start (rounded to four),
  // so the last KV block can extend beyond key_tokens. They reserve another
  // BLOCK_KV of row slack; compressed rows need no such slack.
  const std::int64_t stride_logits = align(
      align(width + (compressed ? 0 : kBlockKv), kBlockKv),
      1024 / static_cast<std::int64_t>(sizeof(float)));
  at::Tensor storage = at::empty(
      {aligned_rows, stride_logits}, query.options().dtype(at::kFloat));
  at::Tensor logits = storage.narrow(0, 0, query_tokens)
                          .narrow(1, 0, width);
  CUtensorMap map_query = make_tma_2d(
      query, CU_TENSOR_MAP_DATA_TYPE_UINT8, kHeadDim,
      query_tokens * kHeads, kHeadDim, kBlockQ * kHeads, kHeadDim, 128);
  CUtensorMap map_key = make_tma_2d(
      key, CU_TENSOR_MAP_DATA_TYPE_UINT8, kHeadDim, key_tokens,
      kHeadDim, kBlockKv, kHeadDim, 128);
  const std::int64_t aligned_key_scales = align(key_tokens, 4);
  CUtensorMap map_key_scale = make_tma_2d(
      key_scale, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, aligned_key_scales, 1,
      kBlockKv, 1, aligned_key_scales, 0);
  CUtensorMap map_weights = make_tma_2d(
      weights, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, kHeads, query_tokens,
      kHeads, kBlockQ, weights.stride(0), 0);
  std::uint32_t query_tokens_u32 = static_cast<std::uint32_t>(query_tokens);
  std::uint32_t key_tokens_u32 = static_cast<std::uint32_t>(key_tokens);
  std::uint32_t max_seqlen_k_u32 = static_cast<std::uint32_t>(max_seqlen_k);
  std::uint32_t stride_logits_u32 = static_cast<std::uint32_t>(stride_logits);
  void* start_pointer = key_start.data_ptr();
  void* end_pointer = key_end.data_ptr();
  void* logits_pointer = logits.data_ptr();
  if (umma) {
    void* schedule = nullptr;
    compiled.kernel->launch(static_cast<std::uint32_t>(num_sms_), 1, 1,
        {&query_tokens_u32, &key_tokens_u32, &stride_logits_u32,
         &start_pointer, &end_pointer, &schedule, &logits_pointer,
         &map_query, &map_key_scale, &map_key, &map_key_scale, &map_weights},
        reinterpret_cast<CUstream>(c10::cuda::getCurrentCUDAStream(device_index_).stream()), compiled.shared_bytes);
  } else {
  compiled.kernel->launch(
      static_cast<std::uint32_t>(num_sms_), 1, 1,
      {&query_tokens_u32, &key_tokens_u32, &max_seqlen_k_u32,
       &stride_logits_u32, &start_pointer, &end_pointer, &logits_pointer,
       &map_query, &map_key, &map_key_scale, &map_weights},
      reinterpret_cast<CUstream>(
          c10::cuda::getCurrentCUDAStream(device_index_).stream()),
      compiled.shared_bytes);
  }
  return logits;
}

std::int64_t DeepGemmAot::paged_mqa_query_group(std::int64_t queries_per_request) const {
  return queries_per_request > 1 && queries_per_request % 2 == 0 && !uses_umma_mqa(*kernels_)
      ? 2 : 1;
}

at::Tensor DeepGemmAot::fp8_paged_mqa_logits(
    const at::Tensor& query, const at::Tensor& fused_key_cache,
    const at::Tensor& weights, const at::Tensor& context_lengths,
    const at::Tensor& block_table, const at::Tensor& schedule_metadata,
    std::int64_t max_context_length, at::ScalarType logits_dtype) {
  constexpr std::int64_t kHeadDim = 128;
  constexpr std::int64_t kBlockKv = 64;
  constexpr std::int64_t kSplitKv = 256;
  constexpr std::int64_t kTmaThreads = 128;
  constexpr std::int64_t kMathThreads = 512;
  constexpr std::int64_t kQStages = 3;
  constexpr std::int64_t kKvStages = 3;
  if ((logits_dtype != at::kFloat && logits_dtype != at::kBFloat16) ||
      !query.is_cuda() || !fused_key_cache.is_cuda() || !weights.is_cuda() ||
      !context_lengths.is_cuda() || !block_table.is_cuda() ||
      !schedule_metadata.is_cuda() || query.get_device() != device_index_ ||
      fused_key_cache.get_device() != device_index_ ||
      weights.get_device() != device_index_ ||
      context_lengths.get_device() != device_index_ ||
      block_table.get_device() != device_index_ ||
      schedule_metadata.get_device() != device_index_ ||
      query.scalar_type() != at::kFloat8_e4m3fn ||
      fused_key_cache.scalar_type() != at::kByte ||
      weights.scalar_type() != at::kFloat ||
      context_lengths.scalar_type() != at::kInt ||
      block_table.scalar_type() != at::kInt ||
      schedule_metadata.scalar_type() != at::kInt ||
      query.dim() != 4 || fused_key_cache.dim() != 2 ||
      weights.dim() != 2 || context_lengths.dim() != 2 ||
      block_table.dim() != 2 || schedule_metadata.dim() != 2 ||
      !query.is_contiguous() || !fused_key_cache.is_contiguous() ||
      !weights.is_contiguous() || !context_lengths.is_contiguous() ||
      !block_table.is_contiguous() || !schedule_metadata.is_contiguous() ||
      query.size(0) <= 0 || (query.size(1) != 1 && query.size(1) != 2) ||
      (query.size(2) != 32 && query.size(2) != 64) ||
      query.size(3) != kHeadDim ||
      weights.sizes() != at::IntArrayRef({query.size(0) * query.size(1), query.size(2)}) ||
      context_lengths.sizes() != at::IntArrayRef({query.size(0), query.size(1)}) ||
      block_table.size(0) != query.size(0) ||
      schedule_metadata.sizes() != at::IntArrayRef({num_sms_ + 1, 2}) ||
      fused_key_cache.size(1) != kBlockKv * (kHeadDim + 4) ||
      max_context_length <= 0) {
    throw std::invalid_argument("invalid DeepGEMM paged-MQA tensor ABI");
  }
  const std::int64_t kHeads = query.size(2);
  const bool umma = uses_umma_mqa(*kernels_);
  const auto next_n = query.size(1);
  if (umma && next_n != 1)
    throw std::invalid_argument("the UMMA paged-MQA package requires one query per row");
  const auto specialization = std::make_tuple(kHeads, next_n, logits_dtype);
  const char* output_type = logits_dtype == at::kFloat ? "float" : "cutlass::bfloat16_t";
  CompiledKernel compiled;
  {
    std::lock_guard lock(mutex_);
    auto found = fp8_paged_mqa_logits_kernels_.find(specialization);
    if (found == fp8_paged_mqa_logits_kernels_.end()) {
      if (umma) {
        const auto shared = umma_mqa_shared_bytes(kHeads, kHeadDim);
        auto& kernel = compile("deep_gemm/impls/sm100_mqa_logits.cuh", "sm100_paged_mqa_logits",
            {"1", std::to_string(kHeads), std::to_string(kHeadDim), std::to_string(kBlockKv),
             "false", "true", "false", "3", "5", "256", "16", "128", "256",
             "cutlass::float_e4m3_t", "float", output_type}, 384, 1, shared);
        found = fp8_paged_mqa_logits_kernels_.emplace(specialization,
            CompiledKernel{&kernel, static_cast<std::uint32_t>(shared)}).first;
      } else {
        constexpr std::int64_t kSwizzle = kHeadDim * 8;
        const std::int64_t q_pipe =
            kQStages * (next_n * kHeads * kHeadDim + align(next_n * kHeads * 4, kSwizzle)) +
            align(kQStages * 2 * 8, kSwizzle);
        const std::int64_t kv_pipe =
            kKvStages *
                (kBlockKv * kHeadDim + align(kBlockKv * 4, kSwizzle)) +
            align(kKvStages * 2 * 8, kSwizzle);
        const std::int64_t shared = q_pipe + 4 * kv_pipe + 4 * 2 * 8 + 4;
        // Fixed-width speculative groups share one KV load across their queries.
        // sm90_fp8_paged_mqa_logits takes 2D context
        // lengths, no indices.
        TritonCubin& kernel = compile(
            "deep_gemm/impls/sm90_fp8_paged_mqa_logits.cuh", "sm90_fp8_paged_mqa_logits",
            {std::to_string(next_n), std::to_string(kHeads), std::to_string(kHeadDim), std::to_string(kBlockKv),
             "true", "false", std::to_string(kQStages), std::to_string(kKvStages),
             std::to_string(kSplitKv), std::to_string(kTmaThreads),
             std::to_string(kMathThreads), output_type},
            kTmaThreads + kMathThreads, 1, shared);
        found = fp8_paged_mqa_logits_kernels_.emplace(specialization,
            CompiledKernel{&kernel, static_cast<std::uint32_t>(shared)}).first;
      }
    }
    compiled = found->second;
  }

  const std::int64_t batch = query.size(0);
  const std::int64_t page_bytes = fused_key_cache.size(1);
  const std::int64_t stride_logits = align(
      align(max_context_length, kSplitKv),
      1024 / static_cast<std::int64_t>(c10::elementSize(logits_dtype)));
  at::Tensor storage = at::empty(
      {batch * next_n, stride_logits}, query.options().dtype(logits_dtype));
  at::Tensor logits = storage.narrow(1, 0, max_context_length);
  CUtensorMap map_query = make_tma_2d(
      query, CU_TENSOR_MAP_DATA_TYPE_UINT8, kHeadDim, batch * next_n * kHeads,
      kHeadDim, umma ? (128 / kHeads) * kHeads : next_n * kHeads, query.stride(2), kHeadDim);
  CUtensorMap map_key = make_tma_3d_u8(
      fused_key_cache, kHeadDim, kBlockKv, fused_key_cache.size(0),
      kHeadDim, kBlockKv, 1, kHeadDim, page_bytes, kHeadDim);
  void* scale_base = static_cast<void*>(
      fused_key_cache.data_ptr<std::uint8_t>() + kBlockKv * kHeadDim);
  CUtensorMap map_scale = make_tma_2d_raw(
      scale_base, sizeof(float), CU_TENSOR_MAP_DATA_TYPE_FLOAT32,
      kBlockKv, fused_key_cache.size(0), kBlockKv, 1,
      page_bytes / static_cast<std::int64_t>(sizeof(float)), 0);
  CUtensorMap map_weights = make_tma_2d(
      weights, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, kHeads, batch * next_n,
      kHeads, umma ? 128 / kHeads : next_n, weights.stride(0), 0);
  std::uint32_t batch_u32 = static_cast<std::uint32_t>(batch);
  std::uint32_t logits_stride_u32 = static_cast<std::uint32_t>(stride_logits);
  std::uint32_t table_stride_u32 =
      static_cast<std::uint32_t>(block_table.stride(0));
  void* lengths_ptr = context_lengths.data_ptr();
  void* logits_ptr = logits.data_ptr();
  void* table_ptr = block_table.data_ptr();
  void* indices_ptr = nullptr;
  void* metadata_ptr = schedule_metadata.data_ptr();
  if (umma) {
    compiled.kernel->launch(static_cast<std::uint32_t>(num_sms_), 1, 1,
        {&batch_u32, &logits_stride_u32, &table_stride_u32, &lengths_ptr,
         &logits_ptr, &table_ptr, &indices_ptr, &metadata_ptr,
         &map_query, &map_scale, &map_key, &map_scale, &map_weights},
        reinterpret_cast<CUstream>(c10::cuda::getCurrentCUDAStream(device_index_).stream()), compiled.shared_bytes);
  } else {
  compiled.kernel->launch(
      static_cast<std::uint32_t>(num_sms_), 1, 1,
      {&batch_u32, &logits_stride_u32, &table_stride_u32, &lengths_ptr,
       &logits_ptr, &table_ptr, &indices_ptr, &metadata_ptr, &map_query,
       &map_key, &map_scale, &map_weights},
      reinterpret_cast<CUstream>(
          c10::cuda::getCurrentCUDAStream(device_index_).stream()),
      compiled.shared_bytes);
  }
  return logits;
}

const DeepGemmAot::CompiledKernel& DeepGemmAot::bf16_kernel(
    const DeepGemmSm90GemmConfig& config) {
  const std::uint64_t key =
      (static_cast<std::uint64_t>(config.block_m) << 32U) ^
      (static_cast<std::uint64_t>(config.block_n) << 8U) ^
      (static_cast<std::uint64_t>(config.cluster_m) << 2U) ^
      static_cast<std::uint64_t>(config.cluster_n);
  std::lock_guard lock(mutex_);
  if (const auto found = bf16_kernels_.find(key); found != bf16_kernels_.end()) {
    return found->second;
  }
  // SM90BF16GemmRuntime::compile_and_launch; bf16_gemm_nt compiles no dimension
  // in (sgl-deep-gemm's compiled_dims='').
  TritonCubin& kernel = compile(
      "deep_gemm/impls/sm90_bf16_gemm.cuh", "sm90_bf16_gemm_impl",
      {"cute::UMMA::Major::K", "cute::UMMA::Major::K", "0", "0", "0", "1",
       std::to_string(config.block_m), std::to_string(config.block_n),
       std::to_string(config.block_k), std::to_string(config.swizzle_a),
       std::to_string(config.swizzle_b), std::to_string(config.swizzle_cd),
       std::to_string(config.stages), std::to_string(config.tma_threads),
       std::to_string(config.math_threads),
       std::to_string(config.cluster_m * config.cluster_n),
       config.cluster_n > 1 ? "true" : "false", std::to_string(num_sms_),
       "GemmType::Normal", "false", "cutlass::bfloat16_t"},
      config.tma_threads + config.math_threads, config.cluster_m * config.cluster_n,
      config.shared_bytes);
  return bf16_kernels_
      .emplace(key, CompiledKernel{&kernel, static_cast<std::uint32_t>(config.shared_bytes)})
      .first->second;
}

at::Tensor DeepGemmAot::bf16_gemm(const at::Tensor& a, const at::Tensor& b) {
  if (!a.is_cuda() || !b.is_cuda() || a.get_device() != device_index_ ||
      b.get_device() != device_index_ || a.scalar_type() != at::kBFloat16 ||
      b.scalar_type() != at::kBFloat16 || a.dim() != 2 || b.dim() != 2 ||
      !a.is_contiguous() || !b.is_contiguous()) {
    throw std::invalid_argument(
        "DeepGEMM BF16 GEMM requires contiguous CUDA BF16 a [M,K] and b [N,K]");
  }
  const std::int64_t m = a.size(0);
  const std::int64_t n = b.size(0);
  const std::int64_t k = a.size(1);
  // TMA needs 16-byte global strides (K and N multiples of 8 elements).
  if (m <= 0 || n <= 0 || k <= 0 || b.size(1) != k || k % 8 != 0 ||
      n % 8 != 0 || m > std::numeric_limits<std::uint32_t>::max() ||
      n > std::numeric_limits<std::uint32_t>::max() ||
      k > std::numeric_limits<std::uint32_t>::max()) {
    throw std::invalid_argument(
        "invalid DeepGEMM BF16 GEMM shape m=" + std::to_string(m) +
        " n=" + std::to_string(n) + " k=" + std::to_string(k));
  }
  // The package selects the implementation. No device/model-name dispatch: the
  // MMA-sync recipe carries its heuristic and kernel identity.
  const auto& tuning = kernels_->data("tuning");
  if (tuning.object().contains("deep_gemm_bf16_mma_sync")) {
    const auto& recipe = tuning.at("deep_gemm_bf16_mma_sync");
    const auto capacity = recipe.at("shared_capacity").integer();
    const auto max_stages = recipe.at("max_stages").integer();
    const auto align = recipe.at("mk_alignment").integer();
    const auto ceil_div = [](std::int64_t x, std::int64_t y) { return (x + y - 1) / y; };
    // SM120, BF16 without scale factors, Normal, K-major: no split-K.
    std::vector<std::int64_t> ms;
    const bool small_n = n <= 32;
    if (align <= 64) ms.push_back(64);
    else {
      if (small_n) ms.push_back(64);
      ms.push_back(128);
      if (m <= 64 || (m <= 128 && ceil_div(m, 128) * ceil_div(n, 64) < num_sms_ / 8))
        ms.push_back(64);
    }
    std::vector<std::int64_t> ns;
    if (small_n) { ns.push_back(16); if (n > 16) ns.push_back(32); }
    else for (std::int64_t bn = 32; bn <= 128; bn += 32) ns.push_back(bn);
    std::vector<std::int64_t> ks;
    if (m >= 2048) ks.push_back(32);
    ks.push_back(64);
    DeepGemmSm90GemmConfig best;
    std::int64_t best_cycles = 0;
    for (const auto bm : ms) for (const auto bk : ks) for (const auto bn : ns) {
      const auto swizzle = 2 * bk % 128 == 0 ? 128 : 64;
      const auto swizzle_cd = 2 * bn >= 128 ? 128 : 0;
      const auto smem_d = swizzle_cd ? 2 * bm * bn : 0;
      const auto extra = max_stages * 8 * 2 + smem_d;
      const auto per_stage = 2 * (bm + bn) * bk;
      const auto stages = std::min((capacity - extra) / per_stage, max_stages);
      if (stages < 2) continue;
      const auto blocks = ceil_div(m, bm) * ceil_div(n, bn);
      const double tma_per_k = per_stage * 0.07 + 120.0 / std::sqrt(double(stages));
      const auto cycles = static_cast<std::int64_t>(
          ceil_div(blocks, num_sms_) * (ceil_div(k, bk) * tma_per_k + 2000.0));
      const auto prefer = [&] {
        if (!best_cycles) return true;
        const double ratio = double(cycles) / best_cycles;
        if (ratio < 0.95) return true;
        if (ratio > 1.05) return false;
        if (bn != best.block_n) return bn > best.block_n;
        if (bk != best.block_k) return bk < best.block_k;
        if (bm != best.block_m) return bm > best.block_m;
        return cycles < best_cycles;
      };
      if (prefer()) {
        best_cycles = cycles;
        best = {bm, bn, bk, 1, 1, swizzle, swizzle, swizzle_cd, stages,
                extra + stages * per_stage, 128, 256};
      }
    }
    if (!best_cycles) throw std::invalid_argument("DeepGEMM MMA-sync BF16 has no valid launch configuration");
    const auto& c = best;
    const auto number = [](auto x) { return std::to_string(x); };
    auto& kernel = compile(recipe.at("header").string(), recipe.at("function").string(),
        {"0", "0", "0", "1", number(c.block_m), number(c.block_n), number(c.block_k),
         number(c.swizzle_a), number(c.swizzle_b), number(c.swizzle_cd), number(c.stages),
         number(c.tma_threads), number(c.math_threads), number(num_sms_), "GemmType::Normal",
         "false", "cutlass::bfloat16_t", "epilogue::transform::EpilogueIdentity", "true",
         c.block_m == 32 ? "4" : c.block_m < 128 && c.block_m % 64 == 0 ? "2" : "1"},
        c.tma_threads + c.math_threads, 1, c.shared_bytes);
    auto output = at::empty({m, n}, a.options());
    auto map_a = make_tma_2d(a, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, k, m,
        c.block_k, c.block_m, a.stride(0), c.swizzle_a);
    auto map_b = make_tma_2d(b, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, k, n,
        c.block_k, c.block_n, b.stride(0), c.swizzle_b);
    auto map_cd = make_tma_2d(output, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, n, m,
        c.block_n, c.block_m, output.stride(0), c.swizzle_cd);
    void* destination = output.data_ptr();
    void* null_pointer = nullptr;
    auto mu = static_cast<std::uint32_t>(m), nu = static_cast<std::uint32_t>(n),
         ku = static_cast<std::uint32_t>(k);
    kernel.launch(static_cast<std::uint32_t>(num_sms_), 1, 1,
        {&destination, &null_pointer, &null_pointer, &null_pointer, &null_pointer, &null_pointer,
         &mu, &nu, &ku, &map_a, &map_b, &map_cd},
        reinterpret_cast<CUstream>(c10::cuda::getCurrentCUDAStream(device_index_).stream()),
        static_cast<std::uint32_t>(c.shared_bytes));
    return output;
  }
  const DeepGemmSm90GemmConfig config =
      deep_gemm_sm90_bf16_config(m, n, k, num_sms_);
  const CompiledKernel& compiled = bf16_kernel(config);
  at::Tensor output = at::empty({m, n}, a.options());
  CUtensorMap map_a = make_tma_2d(
      a, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, k, m, config.block_k,
      config.block_m, a.stride(0), config.swizzle_a);
  CUtensorMap map_b = make_tma_2d(
      b, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, k, n, config.block_k,
      config.block_n, b.stride(0), config.swizzle_b);
  CUtensorMap map_cd = make_tma_2d(
      output, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, n, m, config.block_n,
      config.block_m, output.stride(0), config.swizzle_cd);
  void* grouped_layout = nullptr;
  std::uint32_t m_u32 = static_cast<std::uint32_t>(m);
  std::uint32_t n_u32 = static_cast<std::uint32_t>(n);
  std::uint32_t k_u32 = static_cast<std::uint32_t>(k);
  compiled.kernel->launch(
      static_cast<std::uint32_t>(num_sms_), 1, 1,
      {&grouped_layout, &m_u32, &n_u32, &k_u32, &map_a, &map_b, &map_cd},
      reinterpret_cast<CUstream>(
          c10::cuda::getCurrentCUDAStream(device_index_).stream()),
      compiled.shared_bytes);
  return output;
}

// ---- DeepGEMM 0.2.8 SM100 Mega mHC (shifted, BF16 output) ----
// Host side of deep_gemm/csrc/apis/mega_mhc.hpp and
// jit_kernels/impls/sm100_mega_mhc.hpp for the shifted BF16-output form,
// with the 0.2.8 kernel's task queue, in-CTA norm and swizzled scale factors
// off. Layout constants are deep_gemm/layout/mega_mhc.cuh's.
namespace {
constexpr std::int64_t kMhcRoutes = 4;
constexpr std::int64_t kMhcOutputs = kMhcRoutes * (kMhcRoutes + 2);
constexpr std::int64_t kMhcBlockM = 64;
constexpr std::int64_t kMhcBlockK = 64;
constexpr std::int64_t kMhcSwizzle = 128;
constexpr std::int64_t kMhcThreads = 6 * 4 * 32;
constexpr std::int64_t kMhcDefaultSplits = 16;
constexpr std::int64_t kMhcMaxSplits = 64;
constexpr std::int64_t kMhcSplitBarriers = 2;
constexpr std::int64_t kMhcBarrierLineBytes = 128;
constexpr std::int64_t kMhcMaxTokens = std::int64_t{1} << 20;
constexpr std::int64_t kMhcMaxMBlocks = kMhcMaxTokens / kMhcBlockM;
// sizeof(layout::mega_mhc::SharedStorage) for DeepGEMM 0.2.8 (nvcc, SM100).
constexpr std::int64_t kMhcSharedBytes = 186368;
struct MhcMixArgs {
  const float* scales;
  const float* bases;
  float* new_prev_mix;
  float* new_post_mix;
  float* new_comb_res_mix;
  float hc_norm_eps;
  float hc_pre_eps;
  float hc_post_scale;
  float sinkhorn_eps;
  std::uint32_t num_sinkhorn_iters;
};
struct MhcNormArgs {
  std::uint32_t num_tokens;
  const void* weight;
  const void* new_residual;
  float eps;
  float scale;
  void* y_bf16;
  void* y_fp8;
  std::uint32_t* y_primary_sf;
  std::int64_t y_primary_sf_stride_token;
  std::int64_t y_primary_sf_stride_word;
  std::int64_t y_primary_sf_stride_mtile;
  std::uint32_t* y_shared_sf;
  std::int64_t y_shared_sf_stride_word;
};
static_assert(sizeof(MhcMixArgs) == 64 && sizeof(MhcNormArgs) == 96,
              "Mega mHC argument structs must match DeepGEMM 0.2.8's");
}  // namespace

bool DeepGemmAot::mega_mhc_supported(int arch_major, std::int64_t hidden, std::int64_t hc) {
  // QVAC_V41_MEGA_MHC=0 keeps the unfused mHC post, combine and mixes.
  static const bool disabled = [] {
    const char* value = std::getenv("QVAC_V41_MEGA_MHC");
    return value != nullptr && std::string_view(value) == "0";
  }();
  return !disabled && arch_major == 10 && hc == kMhcRoutes && hidden > 0 &&
         hidden % (kMhcDefaultSplits * kMhcBlockK) == 0;
}

void DeepGemmAot::mega_mhc_shifted(
    const at::Tensor& x, const at::Tensor& residual, const at::Tensor& prev_mix,
    const at::Tensor& post_mix, const at::Tensor& comb_mix, const at::Tensor& fn,
    const at::Tensor& scales, const at::Tensor& bases, const at::Tensor& norm_weight,
    const MegaMhcEps& eps, const at::Tensor& new_residual, const at::Tensor& new_prev_mix,
    const at::Tensor& new_post_mix, const at::Tensor& new_comb_mix, const at::Tensor& y) {
  const std::int64_t tokens = x.dim() == 2 ? x.size(0) : -1;
  const std::int64_t hidden = x.dim() == 2 ? x.size(1) : -1;
  const auto dense = [&](const at::Tensor& t, at::ScalarType dtype, at::IntArrayRef sizes) {
    return t.is_cuda() && t.get_device() == device_index_ && t.scalar_type() == dtype &&
           t.is_contiguous() && t.sizes() == sizes &&
           reinterpret_cast<std::uintptr_t>(t.data_ptr()) % 16 == 0;
  };
  if (!mega_mhc_supported(hidden, kMhcRoutes) || tokens <= 0 || tokens > kMhcMaxTokens ||
      eps.sinkhorn_iters < 1 ||
      !dense(x, at::kBFloat16, {tokens, hidden}) ||
      !dense(residual, at::kBFloat16, {tokens, kMhcRoutes, hidden}) ||
      !dense(new_residual, at::kBFloat16, {tokens, kMhcRoutes, hidden}) ||
      !dense(y, at::kBFloat16, {tokens, hidden}) ||
      !dense(prev_mix, at::kFloat, {tokens, kMhcRoutes}) ||
      !dense(post_mix, at::kFloat, {tokens, kMhcRoutes}) ||
      !dense(new_prev_mix, at::kFloat, {tokens, kMhcRoutes}) ||
      !dense(new_post_mix, at::kFloat, {tokens, kMhcRoutes}) ||
      !dense(comb_mix, at::kFloat, {tokens, kMhcRoutes, kMhcRoutes}) ||
      !dense(new_comb_mix, at::kFloat, {tokens, kMhcRoutes, kMhcRoutes}) ||
      !dense(fn, at::kFloat, {kMhcOutputs, kMhcRoutes * hidden}) ||
      !dense(scales, at::kFloat, {3}) || !dense(bases, at::kFloat, {kMhcOutputs}) ||
      !dense(norm_weight, at::kBFloat16, {hidden}))
    throw std::invalid_argument("invalid DeepGEMM Mega mHC operands");

  // deep_gemm::mega_mhc::get_num_splits (non-deterministic algorithms).
  const std::int64_t m_blocks = ceil_div(tokens, kMhcBlockM);
  const std::int64_t k_blocks = hidden / kMhcBlockK;
  const std::int64_t max_splits =
      std::min(kMhcMaxSplits, std::max(kMhcDefaultSplits, num_sms_ / m_blocks));
  const std::int64_t splits = ceil_div(k_blocks, ceil_div(k_blocks, max_splits));

  CompiledKernel compiled;
  at::Tensor barriers;
  const auto cu_stream = c10::cuda::getCurrentCUDAStream(device_index_);
  {
    std::lock_guard lock(mutex_);
    auto found = mega_mhc_kernels_.find({hidden, splits});
    if (found == mega_mhc_kernels_.end()) {
      // <kHidden, kNumSplits, kNumSMs, kIsShifted, kStoreBF16, kStoreFP8,
      //  SF_BLOCK_M, kSwizzledPrimarySF, kUseTaskQueue, kInCTANorm>
      TritonCubin& kernel = compile(
          "deep_gemm/impls/sm100_mega_mhc.cuh", "sm100_mega_mhc_impl",
          {std::to_string(hidden), std::to_string(splits), std::to_string(num_sms_),
           "true", "true", "false", "0", "false", "false", "false"},
          kMhcThreads, 1, kMhcSharedBytes);
      found = mega_mhc_kernels_.emplace(std::array<std::int64_t, 2>{hidden, splits},
          CompiledKernel{&kernel, static_cast<std::uint32_t>(kMhcSharedBytes), false}).first;
    }
    compiled = found->second;
    auto& stream_barriers = mega_mhc_barriers_[reinterpret_cast<std::uintptr_t>(cu_stream.stream())];
    if (!stream_barriers.defined()) {
      // Zeroed once per stream, before any capture; executions are told
      // apart by the epoch the kernel keeps in the buffer.
      if (c10::cuda::currentStreamCaptureStatusMayInitCtx() != c10::cuda::CaptureStatus::None)
        throw std::runtime_error("DeepGEMM Mega mHC split barriers must be created before capture");
      stream_barriers = at::zeros({kMhcSplitBarriers, kMhcMaxMBlocks, kMhcBarrierLineBytes},
                                  x.options().dtype(at::kByte));
    }
    barriers = stream_barriers;
  }
  const auto scratch = at::empty(
      {m_blocks * splits * (kMhcBlockM * kMhcOutputs + 2 * kMhcBlockM) *
       static_cast<std::int64_t>(sizeof(float))}, x.options().dtype(at::kByte));

  const auto hidden_map = [&](const at::Tensor& t) {
    return make_tma_2d(t, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, hidden, tokens,
                       kMhcBlockK, kMhcBlockM, t.stride(0), kMhcSwizzle);
  };
  const auto residual_map = [&](const at::Tensor& t) {
    return make_tma_3d_raw(t, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, hidden, tokens, kMhcRoutes,
                           kMhcBlockK, kMhcBlockM, kMhcRoutes, t.stride(0), t.stride(1), kMhcSwizzle);
  };
  const auto coeff_map = [&](const at::Tensor& t, std::int64_t channels, std::int64_t swizzle) {
    return make_tma_2d(t, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, channels, tokens,
                       channels, kMhcBlockM, channels, swizzle);
  };
  CUtensorMap map_residual = residual_map(residual);
  CUtensorMap map_x = hidden_map(x);
  CUtensorMap map_fn = make_tma_3d_raw(fn, CU_TENSOR_MAP_DATA_TYPE_TFLOAT32,
      hidden, kMhcOutputs, kMhcRoutes, kMhcBlockK, kMhcOutputs, kMhcRoutes,
      fn.stride(0), hidden, kMhcSwizzle);
  CUtensorMap map_post = coeff_map(post_mix, kMhcRoutes, 0);
  CUtensorMap map_comb = coeff_map(comb_mix, kMhcRoutes * kMhcRoutes, kMhcSwizzle / 2);
  CUtensorMap map_prev = coeff_map(prev_mix, kMhcRoutes, 0);
  CUtensorMap map_new_residual = residual_map(new_residual);
  CUtensorMap map_y = hidden_map(y);
  MhcMixArgs mix{scales.data_ptr<float>(), bases.data_ptr<float>(),
      new_prev_mix.data_ptr<float>(), new_post_mix.data_ptr<float>(),
      new_comb_mix.data_ptr<float>(), eps.hc_norm, eps.hc_pre, eps.post_scale, eps.sinkhorn,
      static_cast<std::uint32_t>(eps.sinkhorn_iters)};
  MhcNormArgs norm{static_cast<std::uint32_t>(tokens), norm_weight.data_ptr(),
      new_residual.data_ptr(), eps.norm, 1.0f, y.data_ptr(), nullptr, nullptr, 0, 0, 0, nullptr, 0};
  void* scratch_pointer = scratch.data_ptr();
  void* barrier_pointer = barriers.data_ptr();
  compiled.kernel->launch(
      static_cast<std::uint32_t>(num_sms_), 1, 1,
      {&map_residual, &map_x, &map_fn, &map_post, &map_comb, &map_prev, &map_new_residual,
       &map_y, &mix, &norm, &scratch_pointer, &barrier_pointer},
      reinterpret_cast<CUstream>(cu_stream.stream()), compiled.shared_bytes);
}

// ---- DeepGEMM 0.2.8 SM100 FP8-output batched GEMM (V4.1 MegaAttention wo_a) ----
// vLLM 0.35's fp8_einsum("bhr,hdr->bhd", recipe (1,1,32), use_128x4_sfd_layout)
// launch: BLOCK 128x256x128, 5 stages, 2 store stages, cluster 2 multicast on
// B, CastToFP8WithClamp writing FlashInfer 128x4 SFD.
namespace {
constexpr std::int64_t kFp8BmmBlockM = 128, kFp8BmmBlockN = 256, kFp8BmmBlockK = 128;
constexpr std::int64_t kFp8BmmStages = 5, kFp8BmmStoreStages = 2, kFp8BmmCluster = 2;
constexpr std::int64_t kFp8BmmSwizzle = 128, kFp8BmmThreads = 128;
// layout/gemm.cuh: store stages x 128x128 FP8, per stage A 128xK, B (N/2)xK,
// SFA/SFB 4 bytes x (128 + 256); barriers as heuristics/sm100.hpp budgets.
constexpr std::int64_t kFp8BmmSharedBytes =
    kFp8BmmStoreStages * 128 * kFp8BmmSwizzle +
    kFp8BmmStages * (kFp8BmmBlockM * kFp8BmmBlockK + kFp8BmmBlockN / kFp8BmmCluster * kFp8BmmBlockK +
                     4 * (128 + 256)) +
    (32 * 3 + 2 * 3 + 1) * 8 + 4;
static_assert(kFp8BmmSharedBytes == 205116);
// deep_gemm::EpilogueOperatorArgs (common/types.cuh).
struct Fp8BmmEpilogueArgs {
  std::uint32_t* sfd{};
  std::uint32_t sfd_stride{};
  std::uint32_t sfd_mn_tile_stride{};
  std::uint32_t shape_m{};
  std::uint32_t shape_n{};
  float alpha{1.0f};
  float clamp_value{};
  std::uint32_t* clamped_count{};
  std::uint32_t* clamp_count_ready{};
};
static_assert(sizeof(Fp8BmmEpilogueArgs) == 48 && offsetof(Fp8BmmEpilogueArgs, alpha) == 24 &&
              offsetof(Fp8BmmEpilogueArgs, clamped_count) == 32);
}  // namespace

void DeepGemmAot::fp8_bmm_bhr_hdr_fp8out(const at::Tensor& a, const at::Tensor& sfa,
    const at::Tensor& b, const at::Tensor& sfb, at::Tensor& d, at::Tensor& sfd_u8) {
  if (arch_major_ != 10 || num_sms_ % kFp8BmmCluster)
    throw std::invalid_argument("DeepGEMM FP8-output BMM requires SM100 and an even SM count");
  if (a.dim() != 3 || b.dim() != 3)
    throw std::invalid_argument("DeepGEMM FP8-output BMM requires a [T,G,K] and b [G,N,K]");
  const auto t = a.size(0), g = a.size(1), k = a.size(2), n = b.size(1);
  if (t <= 0 || g <= 0 || n % 128 || k % 128 || n <= 0 || k <= 0 ||
      t > std::numeric_limits<std::int32_t>::max() / 2)
    throw std::invalid_argument("DeepGEMM FP8-output BMM requires N, K multiples of 128");
  const auto words = k / 128, sf_m = align(t, 4);
  const auto ok = [&](const at::Tensor& x, at::ScalarType dtype, at::IntArrayRef sizes) {
    return x.is_cuda() && x.get_device() == device_index_ && x.scalar_type() == dtype &&
           x.sizes() == sizes && reinterpret_cast<std::uintptr_t>(x.data_ptr()) % 16 == 0;
  };
  if (!ok(a, at::kFloat8_e4m3fn, {t, g, k}) || !a.is_contiguous() ||
      !ok(b, at::kFloat8_e4m3fn, {g, n, k}) || !b.is_contiguous() ||
      !ok(d, at::kFloat8_e4m3fn, {t, g, n}) || !d.is_contiguous() ||
      !ok(sfa, at::kInt, {t, g, words}) || sfa.stride(0) != 1 ||
      sfa.stride(1) != words * sf_m || sfa.stride(2) != sf_m ||
      !ok(sfb, at::kInt, {g, n, words}) || sfb.stride(0) != n * words || sfb.stride(1) != 1 ||
      sfb.stride(2) != n || !ok(sfd_u8, at::kByte, {align(t, 128) * (g * n / 32)}))
    throw std::invalid_argument("invalid DeepGEMM FP8-output BMM operands");
  CompiledKernel compiled;
  {
    std::lock_guard lock(mutex_);
    const std::array<std::int64_t, 3> key{g, n, k};
    auto found = fp8_bmm_fp8out_kernels_.find(key);
    if (found == fp8_bmm_fp8out_kernels_.end()) {
      if (c10::cuda::currentStreamCaptureStatusMayInitCtx() != c10::cuda::CaptureStatus::None)
        throw std::runtime_error("DeepGEMM FP8-output BMM must be compiled before CUDA graph capture");
      const auto number = [](auto x) { return std::to_string(x); };
      TritonCubin& kernel = compile(
          "deep_gemm/impls/sm100_fp8_fp4_gemm_1d1d.cuh", "sm100_fp8_fp4_gemm_1d1d_impl",
          {"cute::UMMA::Major::K", "cute::UMMA::Major::K", "32", "32", "32", "0", number(n),
           number(k), number(kFp8BmmBlockM), number(kFp8BmmBlockN), number(kFp8BmmBlockK),
           number(g), "128", "128", "128", number(kFp8BmmStages), number(kFp8BmmStoreStages),
           number(kFp8BmmThreads), number(kFp8BmmThreads), number(kFp8BmmCluster), "false",
           number(num_sms_), "false", "true", "GemmType::Batched", "false",
           "cutlass::float_e4m3_t", "cutlass::float_e4m3_t", "cutlass::float_e4m3_t",
           "epilogue::operators::CastToFP8WithClamp", "true"},
          2 * kFp8BmmThreads, kFp8BmmCluster, kFp8BmmSharedBytes);
      found = fp8_bmm_fp8out_kernels_
                  .emplace(key, CompiledKernel{&kernel, static_cast<std::uint32_t>(kFp8BmmSharedBytes)})
                  .first;
    }
    compiled = found->second;
  }
  // A [G,T,K] and D [G,T,N] views of token-major storage; B loads half of
  // BLOCK_N per CTA; the SF maps flatten (group, packed K) into rows.
  auto map_a = make_tma_3d_raw(a, CU_TENSOR_MAP_DATA_TYPE_UINT8, k, t, g, kFp8BmmBlockK,
                               kFp8BmmBlockM, 1, g * k, k, kFp8BmmSwizzle);
  auto map_b = make_tma_3d_raw(b, CU_TENSOR_MAP_DATA_TYPE_UINT8, k, n, g, kFp8BmmBlockK,
                               kFp8BmmBlockN / kFp8BmmCluster, 1, k, n * k, kFp8BmmSwizzle);
  auto map_d = make_tma_3d_raw(d, CU_TENSOR_MAP_DATA_TYPE_UINT8, n, t, g, kFp8BmmSwizzle, 128, 1,
                               g * n, n, kFp8BmmSwizzle);
  auto map_sfa = make_tma_2d(sfa, CU_TENSOR_MAP_DATA_TYPE_INT32, sf_m, g * words, 128, 1, sf_m, 0);
  auto map_sfb = make_tma_2d(sfb, CU_TENSOR_MAP_DATA_TYPE_INT32, n, g * words, 256, 1, n, 0);
  // store_sf: sf column (g*N + n)/32 in uint32 words of 128-row tiles.
  Fp8BmmEpilogueArgs epilogue;
  epilogue.sfd = static_cast<std::uint32_t*>(sfd_u8.data_ptr());
  epilogue.sfd_stride = 128;
  epilogue.sfd_mn_tile_stride = static_cast<std::uint32_t>(g * n);
  epilogue.shape_m = static_cast<std::uint32_t>(t);
  epilogue.shape_n = static_cast<std::uint32_t>(n);
  void* grouped_layout = nullptr;
  // Cluster peers pair adjacent M tiles: schedule M rounded to two tiles.
  auto shape_m = static_cast<std::uint32_t>(align(t, kFp8BmmBlockM * kFp8BmmCluster));
  auto shape_n = static_cast<std::uint32_t>(n), shape_k = static_cast<std::uint32_t>(k);
  compiled.kernel->launch(static_cast<std::uint32_t>(num_sms_), 1, 1,
      {&grouped_layout, &shape_m, &shape_n, &shape_k, &epilogue, &map_a, &map_b, &map_sfa,
       &map_sfb, &map_d},
      reinterpret_cast<CUstream>(c10::cuda::getCurrentCUDAStream(device_index_).stream()),
      compiled.shared_bytes);
}

}  // namespace qvac_grid
