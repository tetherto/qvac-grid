// SM100/SM103 block-FP8 GEMM of sgl-deep-gemm 0.2.8 (the release the compile
// sidecar uses): packed UE8M0 scales, recipe (1, 1, 128), the 1D1D kernel.
// This file mirrors DeepGEMM's host side: the layout check for packed scales,
// the SM100 configuration heuristic, the instantiation, the TMA descriptors
// and the launch. The kernel is compiled at run time by the sidecar like every
// other DeepGEMM kernel; nothing is packaged.
#include "qvac_grid/kernels/deep_gemm_aot.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/kernels/triton_cubin.h"

#include <c10/cuda/CUDAStream.h>
#include <cuda.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <mutex>
#include <numeric>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace qvac_grid {
namespace {

constexpr std::int64_t kSm100SharedCapacity = 232448;  // SM100ArchSpec::smem_capacity
constexpr std::int64_t kGranK = 128;                    // recipe (1, 1, 128)
constexpr std::int64_t kLayoutAdM = 128;
constexpr std::int64_t kUmmaStepN = 16;
constexpr std::int64_t kNumMaxStages = 32;
constexpr std::int64_t kUtccpAlignedElems = 128;
constexpr std::int64_t kMxfp8SfGranK = 32;  // get_sf_gran_k(MmaKind::MXFP8FP4)

std::int64_t ceil_div(std::int64_t a, std::int64_t b) { return (a + b - 1) / b; }
std::int64_t align_up(std::int64_t a, std::int64_t b) { return ceil_div(a, b) * b; }

// heuristics/utils.hpp get_swizzle_mode.
std::int64_t swizzle_mode(std::int64_t block, std::int64_t element_bytes) {
  for (const std::int64_t mode : {128, 64, 32, 16})
    if (block * element_bytes % mode == 0) return mode;
  throw std::logic_error("DeepGEMM swizzle mode unreachable");
}

struct Layout {
  std::int64_t swap_ab, block_m, block_n, block_k, cluster_m, cluster_n;
  [[nodiscard]] std::int64_t cluster_size() const { return cluster_m * cluster_n; }
};

struct LayoutInfo {
  std::int64_t num_waves, last_wave_util;
  Layout layout;
};

// The GemmDesc fields the heuristic reads for fp8_gemm_nt: FP8 e4m3 A/B
// (MmaKind::MXFP8FP4, block K 128), K-major, BF16 D, Normal, 1 group.
struct Desc {
  std::int64_t m, n, k, num_sms;
};

// SM100ArchSpec::get_storage_config (pack factor 1, one-byte A/B, BF16 D).
DeepGemmSm100Fp8GemmConfig storage(const Layout& layout) {
  DeepGemmSm100Fp8GemmConfig config;
  config.swap_ab = layout.swap_ab;
  config.block_m = layout.block_m;
  config.block_n = layout.block_n;
  config.block_k = layout.block_k;
  config.cluster_m = layout.cluster_m;
  config.cluster_n = layout.cluster_n;
  config.load_block_m = layout.block_m / layout.cluster_n;
  config.load_block_n = layout.block_n / layout.cluster_m;
  config.store_block_m = layout.swap_ab ? kUmmaStepN : std::min(kLayoutAdM, layout.block_m);
  config.store_block_n = layout.block_n;
  config.swizzle_a = swizzle_mode(layout.block_k, 1);
  config.swizzle_b = swizzle_mode(layout.block_k, 1);
  config.swizzle_cd = swizzle_mode(config.store_block_n, 2);
  return config;
}

// SM100ArchSpec::get_layout_candidates for the non-grouped, BF16-output case
// (no preferred non-overlapping layouts, no FP8 D filter), heuristics runtime
// defaults (block M/N multiple of 1).
std::vector<Layout> layout_candidates(const Desc& desc) {
  const std::int64_t block_k = 128 * 8 / 8;
  std::vector<Layout> candidates;
  for (std::int64_t swap_ab = 0; swap_ab < 2; ++swap_ab) {
    std::vector<std::int64_t> block_m_candidates;
    std::vector<std::int64_t> block_n_candidates;
    if (swap_ab) {
      const std::int64_t step = std::lcm<std::int64_t>(16, 1);
      for (std::int64_t i = step; i <= 256; i += step) block_m_candidates.push_back(i);
      block_n_candidates = {128};
    } else {
      if (desc.m <= 32) block_m_candidates = {32};
      else if (desc.m <= 64) block_m_candidates = {64};
      else block_m_candidates = {128};
      block_n_candidates.push_back(16);  // 16 % block_n_multiple_of == 0
      const std::int64_t step = std::lcm<std::int64_t>(32, 1);
      const std::int64_t end = desc.k <= 256 ? 128 : 256;
      for (std::int64_t i = step; i <= end; i += step) block_n_candidates.push_back(i);
    }
    for (std::int64_t cluster_m = 1; cluster_m <= 2; ++cluster_m) {
      if (swap_ab == 1 && cluster_m > 1) continue;
      for (std::int64_t cluster_n = 1; cluster_n <= 2; ++cluster_n) {
        if (cluster_m * cluster_n > 2) continue;
        if (swap_ab == 0 && cluster_n > 1) continue;
        if (desc.num_sms % (cluster_m * cluster_n) != 0) continue;
        for (const std::int64_t block_m : block_m_candidates) {
          // K-major A: base MMA shape requirement 8.
          if ((block_m / cluster_n) % 8 != 0) continue;
          if (ceil_div(desc.m, block_m) % cluster_m != 0) continue;
          for (const std::int64_t block_n : block_n_candidates) {
            if ((block_n / cluster_m) % 8 != 0) continue;
            if (ceil_div(desc.n, block_n) % cluster_n != 0) continue;
            if (swap_ab && block_n != kLayoutAdM) continue;
            // Tensor memory capacity.
            const std::int64_t sf_block_m = align_up(block_m, kUtccpAlignedElems);
            const std::int64_t sf_block_n = align_up(block_n, kUtccpAlignedElems);
            const std::int64_t tmem_sf_cols =
                (sf_block_m + sf_block_n) * (block_k / (kMxfp8SfGranK * 4)) / 32;
            const std::int64_t umma_n = swap_ab ? block_m : block_n;
            if (umma_n + tmem_sf_cols > 512) continue;
            const Layout layout{swap_ab, block_m, block_n, block_k, cluster_m, cluster_n};
            // K-major A and B: 128B swizzle on both.
            const auto config = storage(layout);
            if (config.swizzle_a != 128 || config.swizzle_b != 128) continue;
            candidates.push_back(layout);
          }
        }
      }
    }
  }
  if (candidates.empty()) throw std::logic_error("DeepGEMM SM100 FP8 GEMM has no layout candidate");
  return candidates;
}

LayoutInfo layout_info(const Desc& desc, const Layout& layout) {
  const std::int64_t num_blocks =
      ceil_div(desc.m, layout.block_m) * ceil_div(desc.n, layout.block_n) * 1;
  const std::int64_t num_waves = ceil_div(num_blocks, desc.num_sms);
  const std::int64_t num_last_blocks = num_blocks % desc.num_sms;
  return {num_waves, num_last_blocks == 0 ? desc.num_sms : num_last_blocks, layout};
}

// SM100ArchSpec::compare: whether `a` is better than `b`.
bool better(const LayoutInfo& a, const LayoutInfo& b) {
  if ((a.num_waves == 1 || b.num_waves == 1) && a.num_waves != b.num_waves)
    return a.num_waves < b.num_waves;
  if (a.layout.cluster_size() != b.layout.cluster_size())
    return a.layout.cluster_size() > b.layout.cluster_size();
  if (a.num_waves != b.num_waves) return a.num_waves < b.num_waves;
  if (a.last_wave_util != b.last_wave_util) return a.last_wave_util > b.last_wave_util;
  if (a.layout.block_m + a.layout.block_n != b.layout.block_m + b.layout.block_n)
    return a.layout.block_m + a.layout.block_n < b.layout.block_m + b.layout.block_n;
  return a.layout.block_m * a.layout.block_n < b.layout.block_m * b.layout.block_n;
}

// runtime_utils.hpp make_tma_2d_desc (no swizzle base, no TF32, FP8/BF16/int32).
CUtensorMap make_tma_2d(void* data, std::int64_t element_bytes, CUtensorMapDataType type,
                        std::int64_t gmem_inner, std::int64_t gmem_outer,
                        std::int64_t smem_inner, std::int64_t smem_outer,
                        std::int64_t gmem_outer_stride, std::int64_t swizzle) {
  if (reinterpret_cast<std::uintptr_t>(data) % 16 != 0 ||
      (gmem_outer_stride * element_bytes) % 16 != 0)
    throw std::invalid_argument("DeepGEMM TMA base and stride must be 16-byte aligned");
  if (swizzle != 0) smem_inner = swizzle / element_bytes;
  CUtensorMapSwizzle mode;
  switch (swizzle) {
    case 0: case 16: mode = CU_TENSOR_MAP_SWIZZLE_NONE; break;
    case 32: mode = CU_TENSOR_MAP_SWIZZLE_32B; break;
    case 64: mode = CU_TENSOR_MAP_SWIZZLE_64B; break;
    case 128: mode = CU_TENSOR_MAP_SWIZZLE_128B; break;
    default: throw std::invalid_argument("unsupported DeepGEMM TMA swizzle");
  }
  CUtensorMap map{};
  const cuuint64_t dims[2] = {static_cast<cuuint64_t>(gmem_inner),
                              static_cast<cuuint64_t>(gmem_outer)};
  const cuuint64_t strides[1] = {static_cast<cuuint64_t>(gmem_outer_stride * element_bytes)};
  const cuuint32_t box[2] = {static_cast<cuuint32_t>(smem_inner),
                             static_cast<cuuint32_t>(smem_outer)};
  constexpr cuuint32_t element_strides[2] = {1, 1};
  const CUresult result = cuTensorMapEncodeTiled(
      &map, type, 2, data, dims, strides, box, element_strides, CU_TENSOR_MAP_INTERLEAVE_NONE,
      mode, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (result != CUDA_SUCCESS) {
    const char* name = nullptr;
    cuGetErrorName(result, &name);
    throw std::runtime_error(std::string("cuTensorMapEncodeTiled(DeepGEMM SM100 FP8 GEMM): ") +
                             (name ? name : "CUDA_ERROR"));
  }
  return map;
}

// deep_gemm/common/types.cuh EpilogueOperatorArgs (DeepGEMM 0.2.8), the
// state of epilogue::operators::Identity (a kernel argument by value).
struct EpilogueArgs {
  std::uint32_t* sfd = nullptr;
  std::uint32_t sfd_stride = 0;
  std::uint32_t sfd_mn_tile_stride = 0;
  std::uint32_t shape_m = 0, shape_n = 0;
  float alpha = 1.0f;
  float clamp_value = 0.0f;
  std::uint32_t* clamped_count = nullptr;
  std::uint32_t* clamp_count_ready = nullptr;
};
static_assert(sizeof(EpilogueArgs) == 48 && offsetof(EpilogueArgs, alpha) == 24 &&
              offsetof(EpilogueArgs, clamped_count) == 32);

// check_sf_layout(sf, mn, k, 1, 128, nullopt, tma_stride_check=true,
// type_check=int): packed UE8M0, MN-major and TMA-aligned.
bool packed_sf_ok(const at::Tensor& sf, std::int64_t mn, std::int64_t k) {
  return sf.scalar_type() == at::kInt && sf.dim() == 2 && sf.size(0) == mn &&
         sf.size(1) == ceil_div(k, kGranK * 4) && (sf.stride(0) == 1 || mn == 1) &&
         sf.stride(1) == align_up(mn, 4);
}

}  // namespace

namespace {
DeepGemmSm100Fp8GemmConfig config_of(const Layout& layout);
}  // namespace

std::vector<DeepGemmSm100Fp8Layout> deep_gemm_sm100_fp8_layouts(std::int64_t m, std::int64_t n,
                                                                std::int64_t k, std::int64_t num_sms) {
  if (num_sms % 2 != 0) throw std::invalid_argument("DeepGEMM SM100 needs an even SM count");
  std::vector<DeepGemmSm100Fp8Layout> layouts;
  for (const auto& l : layout_candidates(Desc{m, n, k, num_sms}))
    layouts.push_back({l.swap_ab, l.block_m, l.block_n, l.cluster_m, l.cluster_n});
  return layouts;
}

DeepGemmSm100Fp8GemmConfig deep_gemm_sm100_fp8_config(std::int64_t m, std::int64_t n, std::int64_t k,
                                                       std::int64_t num_sms,
                                                       const DeepGemmSm100Fp8Layout& layout) {
  if (num_sms % 2 != 0) throw std::invalid_argument("DeepGEMM SM100 needs an even SM count");
  for (const auto& l : layout_candidates(Desc{m, n, k, num_sms}))
    if (DeepGemmSm100Fp8Layout{l.swap_ab, l.block_m, l.block_n, l.cluster_m, l.cluster_n} == layout)
      return config_of(l);
  throw std::invalid_argument("DeepGEMM SM100 FP8 GEMM: the layout is not a candidate for this shape");
}

DeepGemmSm100Fp8GemmConfig deep_gemm_sm100_fp8_config(std::int64_t m, std::int64_t n,
                                                       std::int64_t k, std::int64_t num_sms) {
  // GemmDesc::check_validity.
  if (num_sms % 2 != 0) throw std::invalid_argument("DeepGEMM SM100 needs an even SM count");
  const Desc desc{m, n, k, num_sms};
  const auto candidates = layout_candidates(desc);
  Layout layout = candidates[0];
  LayoutInfo info = layout_info(desc, layout);
  for (std::size_t i = 1; i < candidates.size(); ++i) {
    const LayoutInfo candidate = layout_info(desc, candidates[i]);
    if (better(candidate, info)) layout = candidates[i], info = candidate;
  }
  return config_of(layout);
}

namespace {
DeepGemmSm100Fp8GemmConfig config_of(const Layout& layout) {
  DeepGemmSm100Fp8GemmConfig config = storage(layout);
  // get_pipeline_config: two TMA store stages (not K-grouped).
  config.tma_store_stages = 2;
  const std::int64_t smem_cd =
      (layout.swap_ab ? config.store_block_m * config.store_block_n * 2
                      : config.store_block_m * config.swizzle_cd) *
      config.tma_store_stages;
  const std::int64_t smem_barriers = kNumMaxStages * 8 * 3 + 2 * 8 * 3 + 8;
  const std::int64_t smem_tmem_ptr = 4;
  config.sf_block_m = align_up(layout.block_m, kUtccpAlignedElems);
  config.sf_block_n = align_up(layout.block_n, kUtccpAlignedElems);
  config.sf_block_k = layout.block_k / 128;
  const std::int64_t smem_a = config.load_block_m * layout.block_k;
  const std::int64_t smem_b = config.load_block_n * layout.block_k;
  const std::int64_t smem_sfa = config.sf_block_m * layout.block_k / 32;
  const std::int64_t smem_sfb = config.sf_block_n * layout.block_k / 32;
  const std::int64_t smem_extra = smem_cd + smem_barriers + smem_tmem_ptr;
  const std::int64_t smem_per_stage = smem_a + smem_b + smem_sfa + smem_sfb;
  config.stages = std::min((kSm100SharedCapacity - smem_extra) / smem_per_stage, kNumMaxStages);
  config.shared_bytes = smem_extra + config.stages * smem_per_stage;
  // get_launch_config.
  config.threads = 256;
  config.non_epilogue_threads = 128;
  config.epilogue_threads = 128;
  return config;
}
}  // namespace

std::vector<std::string> deep_gemm_sm100_fp8_template_arguments(
    const DeepGemmSm100Fp8GemmConfig& config, std::int64_t num_sms) {
  const auto s = [](std::int64_t v) { return std::to_string(v); };
  return {"cute::UMMA::Major::K", "cute::UMMA::Major::K",
          s(kGranK), s(kGranK), s(kGranK),  // gran_k_a, gran_k_b, k_alignment (= gran_k_a)
          "0", "0", "0",                     // compiled_dims ''
          s(config.block_m), s(config.block_n), s(config.block_k),
          "1",                               // num_groups
          s(config.swizzle_a), s(config.swizzle_b), s(config.swizzle_cd),
          s(config.stages), s(config.tma_store_stages),
          s(config.non_epilogue_threads), s(config.epilogue_threads),
          s(config.cluster_size()), config.cluster_n > 1 ? "true" : "false",
          s(num_sms),
          config.swap_ab ? "true" : "false", "true",  // swap_ab, ensure_zero_padding
          "GemmType::Normal", "false",       // with_accumulation
          "cutlass::float_e4m3_t", "cutlass::float_e4m3_t", "cutlass::bfloat16_t",
          "epilogue::operators::Identity", "true"};  // use_padded_sf_layout
}

const DeepGemmAot::Sm100Fp8Kernel& DeepGemmAot::sm100_fp8_kernel(std::int64_t m, std::int64_t n,
                                                                 std::int64_t k) {
  std::lock_guard lock(mutex_);
  const std::array<std::int64_t, 3> key{m, n, k};
  if (const auto found = sm100_fp8_kernels_.find(key); found != sm100_fp8_kernels_.end())
    return found->second;
  auto config = deep_gemm_sm100_fp8_config(m, n, k, num_sms_);
  std::optional<DeepGemmSm100Fp8Layout> preferred = sm100_fp8_layout_override_;
  if (!preferred)
    for (const auto& rule : sm100_fp8_layout_rules_)
      if (rule.n == n && rule.k == k && m >= rule.m_min && m <= rule.m_max) preferred = rule.layout;
  if (preferred) {
    const auto layouts = deep_gemm_sm100_fp8_layouts(m, n, k, num_sms_);
    if (std::find(layouts.begin(), layouts.end(), *preferred) != layouts.end())
      config = deep_gemm_sm100_fp8_config(m, n, k, num_sms_, *preferred);
  }
  const auto arguments = deep_gemm_sm100_fp8_template_arguments(config, num_sms_);
  auto compiled = sm100_fp8_compiled_.find(arguments);
  if (compiled == sm100_fp8_compiled_.end()) {
    auto& kernel = compile("deep_gemm/impls/sm100_fp8_fp4_gemm_1d1d.cuh",
                           "sm100_fp8_fp4_gemm_1d1d_impl", arguments, config.threads,
                           config.cluster_size(), config.shared_bytes);
    compiled = sm100_fp8_compiled_
                   .emplace(arguments, CompiledKernel{&kernel, static_cast<std::uint32_t>(
                                                                   config.shared_bytes)})
                   .first;
  }
  return sm100_fp8_kernels_.emplace(key, Sm100Fp8Kernel{config, compiled->second}).first->second;
}

void DeepGemmAot::set_sm100_fp8_layout_override(std::optional<DeepGemmSm100Fp8Layout> layout) {
  std::lock_guard lock(mutex_);
  sm100_fp8_layout_override_ = layout;
  sm100_fp8_kernels_.clear();
}

void DeepGemmAot::set_sm100_fp8_layout_rules(std::vector<Sm100Fp8LayoutRule> rules) {
  std::lock_guard lock(mutex_);
  sm100_fp8_layout_rules_ = std::move(rules);
  sm100_fp8_kernels_.clear();
}

void DeepGemmAot::precompile_fp8_ue8m0(std::int64_t n, std::int64_t k) {
  std::vector<std::int64_t> m_list;
  {
    std::lock_guard lock(mutex_);
    if (fp8_precompile_m_list_.empty() || !sm100_fp8_precompiled_.insert({n, k}).second) return;
    m_list = fp8_precompile_m_list_;
  }
  const auto start = std::chrono::steady_clock::now();
  std::set<std::vector<std::string>> seen;
  for (const std::int64_t m : m_list)
    seen.insert(deep_gemm_sm100_fp8_template_arguments(
        deep_gemm_sm100_fp8_config(m, n, k, num_sms_), num_sms_));
  std::cerr << "DeepGEMM JIT pre-compile: GEMM_NT_F8F8BF16 N=" << n << ", K=" << k
            << ", num_groups=1, " << m_list.size() << " Ms: " << seen.size() << " kernels\n";
  for (const std::int64_t m : m_list) (void)sm100_fp8_kernel(m, n, k);
  std::cerr << "DeepGEMM JIT pre-compile: N=" << n << ", K=" << k << " done in "
            << std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count()
            << " s\n";
}

at::Tensor DeepGemmAot::fp8_gemm_ue8m0(const at::Tensor& a, const at::Tensor& sfa,
                                       const at::Tensor& b, const at::Tensor& sfb) {
  int major = 0;
  if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device_index_) !=
          cudaSuccess ||
      major != 10)
    throw std::runtime_error(
        "DeepGEMM fp8_gemm_nt with packed UE8M0 scales exists for SM100-family devices only "
        "(arch major 10)");
  const auto on = [&](const at::Tensor& t) {
    return t.is_cuda() && t.get_device() == device_index_;
  };
  if (!on(a) || !on(b) || !on(sfa) || !on(sfb) || a.scalar_type() != at::kFloat8_e4m3fn ||
      b.scalar_type() != at::kFloat8_e4m3fn || a.dim() != 2 || b.dim() != 2 ||
      !a.is_contiguous() || !b.is_contiguous())
    throw std::invalid_argument(
        "DeepGEMM fp8_gemm_ue8m0 takes contiguous K-major FP8 e4m3 A [M,K] and B [N,K] on the "
        "DeepGEMM device");
  const std::int64_t m = a.size(0), k = a.size(1), n = b.size(0);
  if (b.size(1) != k || m > std::numeric_limits<std::int32_t>::max() ||
      n > std::numeric_limits<std::int32_t>::max() ||
      k > std::numeric_limits<std::int32_t>::max())
    throw std::invalid_argument("DeepGEMM fp8_gemm_ue8m0: mismatched or oversized shapes");
  at::Tensor output = at::empty({m, n}, a.options().dtype(at::kBFloat16));
  // early_return: nothing to compute.
  if (m == 0 || n == 0) return output;
  if (k == 0) return output.zero_();
  if (!packed_sf_ok(sfa, m, k) || !packed_sf_ok(sfb, n, k))
    throw std::invalid_argument(
        "DeepGEMM fp8_gemm_ue8m0: scales must be int32 [MN, ceil(K/512)] packed UE8M0, "
        "MN-major and TMA-aligned (stride (1, align(MN, 4)))");
  precompile_fp8_ue8m0(n, k);
  const Sm100Fp8Kernel& selected = sm100_fp8_kernel(m, n, k);
  const auto& config = selected.config;
  CUtensorMap map_a = make_tma_2d(a.data_ptr(), 1, CU_TENSOR_MAP_DATA_TYPE_UINT8, k, m,
                                  config.block_k, config.load_block_m, a.stride(0),
                                  config.swizzle_a);
  CUtensorMap map_b = make_tma_2d(b.data_ptr(), 1, CU_TENSOR_MAP_DATA_TYPE_UINT8, k, n,
                                  config.block_k, config.load_block_n, b.stride(0),
                                  config.swizzle_b);
  CUtensorMap map_cd = make_tma_2d(output.data_ptr(), 2, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, n, m,
                                   config.store_block_n, config.store_block_m, output.stride(0),
                                   config.swizzle_cd);
  const std::int64_t sf_k = ceil_div(k, kGranK * 4);
  CUtensorMap map_sfa = make_tma_2d(sfa.data_ptr(), 4, CU_TENSOR_MAP_DATA_TYPE_INT32,
                                    align_up(m, 4), sf_k, config.sf_block_m, config.sf_block_k,
                                    align_up(m, 4), 0);
  CUtensorMap map_sfb = make_tma_2d(sfb.data_ptr(), 4, CU_TENSOR_MAP_DATA_TYPE_INT32,
                                    align_up(n, 4), sf_k, config.sf_block_n, config.sf_block_k,
                                    align_up(n, 4), 0);
  void* grouped_layout = nullptr;
  std::uint32_t m_u32 = static_cast<std::uint32_t>(m);
  std::uint32_t n_u32 = static_cast<std::uint32_t>(n);
  std::uint32_t k_u32 = static_cast<std::uint32_t>(k);
  EpilogueArgs epilogue;
  selected.compiled.kernel->launch(
      static_cast<std::uint32_t>(num_sms_), 1, 1,
      {&grouped_layout, &m_u32, &n_u32, &k_u32, &epilogue, &map_a, &map_b, &map_sfa, &map_sfb,
       &map_cd},
      reinterpret_cast<CUstream>(c10::cuda::getCurrentCUDAStream(device_index_).stream()),
      selected.compiled.shared_bytes);
  return output;
}

}  // namespace qvac_grid
