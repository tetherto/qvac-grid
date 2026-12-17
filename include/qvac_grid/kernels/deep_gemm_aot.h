#pragma once

#include "qvac_grid/kernels/aot_kernel_package.h"

#include <ATen/ATen.h>

#include <array>
#include <cstdint>
#include <map>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <vector>

namespace qvac_grid {

class PackageKernels;
class TritonCubin;

// Configuration the sgl-deep-gemm SM90 heuristic (get_best_config over
// SM90ArchSpec) picks for a K-major GEMM with BF16 output,
// D[m,n] = A[m,k] @ B[n,k]^T, per group.
struct DeepGemmSm90GemmConfig {
  std::int64_t block_m{};
  std::int64_t block_n{};
  std::int64_t block_k{};
  std::int64_t cluster_m{};
  std::int64_t cluster_n{};
  std::int64_t swizzle_a{};
  std::int64_t swizzle_b{};
  std::int64_t swizzle_cd{};
  std::int64_t stages{};
  std::int64_t shared_bytes{};
  std::int64_t tma_threads{};
  std::int64_t math_threads{};
};
// The BF16 NT GEMM without scale factors (GemmType::Normal).
[[nodiscard]] DeepGemmSm90GemmConfig deep_gemm_sm90_bf16_config(
    std::int64_t m, std::int64_t n, std::int64_t k, std::int64_t num_sms);
// The 1D2D block-FP8 GEMM: GemmType::Normal for fp8_gemm_nt
// (num_groups 1), GemmType::Batched for fp8_einsum's batched GEMM.
// sf_granularity=32 is supported only for dense, non-batched GEMM.
[[nodiscard]] DeepGemmSm90GemmConfig deep_gemm_sm90_fp8_config(
    std::int64_t m, std::int64_t n, std::int64_t k, std::int64_t num_groups,
    bool batched, std::int64_t num_sms, std::int64_t sf_granularity = 128);
// sm90_fp8_gemm_1d2d_impl's template arguments for `config` (128-element
// or 32-element scale blocks). `sfb_mn_major` is the B scales' layout: the
// kernel reads them K-major (contiguous) or MN-major (contiguous after
// transposing), as the call's scale tensor is stored.
[[nodiscard]] std::vector<std::string> deep_gemm_sm90_fp8_template_arguments(
    const DeepGemmSm90GemmConfig& config, std::int64_t num_groups, bool batched,
    std::int64_t n, std::int64_t k, std::int64_t num_sms,
    std::int64_t sf_granularity = 128, bool sfb_mn_major = false);

// Configuration sgl-deep-gemm's SM100 heuristic (get_best_config over
// SM100ArchSpec, csrc/jit_kernels/heuristics/sm100.hpp) picks for
// fp8_gemm_nt's 1D1D kernel (sm100_fp8_fp4_gemm_1d1d) on K-major FP8 e4m3 A
// and B with packed UE8M0 scales (recipe (1, 1, 128)), BF16 D, no
// accumulation, GemmType::Normal and the default heuristics runtime.
struct DeepGemmSm100Fp8GemmConfig {
  // Layout
  std::int64_t swap_ab{};
  std::int64_t block_m{};
  std::int64_t block_n{};
  std::int64_t block_k{};
  std::int64_t cluster_m{};
  std::int64_t cluster_n{};
  // StorageConfig
  std::int64_t load_block_m{};
  std::int64_t load_block_n{};
  std::int64_t store_block_m{};
  std::int64_t store_block_n{};
  std::int64_t swizzle_a{};
  std::int64_t swizzle_b{};
  std::int64_t swizzle_cd{};
  // PipelineConfig
  std::int64_t shared_bytes{};
  std::int64_t stages{};
  std::int64_t tma_store_stages{};
  // LaunchConfig
  std::int64_t threads{};
  std::int64_t non_epilogue_threads{};
  std::int64_t epilogue_threads{};
  // get_sf_block_config: UTCCP-aligned SF block sizes and SF K blocks.
  std::int64_t sf_block_m{};
  std::int64_t sf_block_n{};
  std::int64_t sf_block_k{};
  [[nodiscard]] std::int64_t cluster_size() const noexcept { return cluster_m * cluster_n; }
};
[[nodiscard]] DeepGemmSm100Fp8GemmConfig deep_gemm_sm100_fp8_config(
    std::int64_t m, std::int64_t n, std::int64_t k, std::int64_t num_sms);
// A layout of the heuristic's candidate set: {swap_ab, block_m, block_n,
// cluster_m, cluster_n}.
using DeepGemmSm100Fp8Layout = std::array<std::int64_t, 5>;
// Every layout the heuristic may choose for the shape, and the configuration
// of one of them (throws when `layout` is not a candidate).
[[nodiscard]] std::vector<DeepGemmSm100Fp8Layout> deep_gemm_sm100_fp8_layouts(
    std::int64_t m, std::int64_t n, std::int64_t k, std::int64_t num_sms);
[[nodiscard]] DeepGemmSm100Fp8GemmConfig deep_gemm_sm100_fp8_config(
    std::int64_t m, std::int64_t n, std::int64_t k, std::int64_t num_sms,
    const DeepGemmSm100Fp8Layout& layout);
// SM100FP8FP4Gemm1D1DRuntime::compile_and_launch's template arguments for
// `config` (fp8_gemm_nt's compiled_dims '' compiles no dimension in).
[[nodiscard]] std::vector<std::string> deep_gemm_sm100_fp8_template_arguments(
    const DeepGemmSm100Fp8GemmConfig& config, std::int64_t num_sms);

// The token counts (M) the DeepGEMM pre-compile walks for the scheduler's
// chunked_prefill_size (below 1 when chunking is off), or none when the
// pre-compile is off. SGLANG_JIT_DEEPGEMM_PRECOMPILE (default true) and
// SGLANG_JIT_DEEPGEMM_FAST_WARMUP (default false) select it.
[[nodiscard]] std::vector<std::int64_t> deep_gemm_precompile_m_list(
    std::int64_t chunked_prefill_size);
[[nodiscard]] std::vector<std::int64_t> deep_gemm_precompile_m_list(
    std::int64_t chunked_prefill_size, bool fast_warmup);

// Native launch adapter for the DeepGEMM kernels. It derives each kernel's C++
// template instantiation from the call's shapes and the device (its SM count
// included), and gets the kernel from the runtime sidecar, which compiles it on
// first use (PackageKernels::deep_gemm_cubin). Serving never imports DeepGEMM
// or compiles a kernel in process; no package ships DeepGEMM kernels.
class DeepGemmAot final {
 public:
  // DeepGEMM on the device of `kernels`, whose sidecar compiles its kernels.
  explicit DeepGemmAot(const PackageKernels& kernels);

  // The package kernels this DeepGEMM runs with (the activation quantizer
  // in front of its block-FP8 GEMM comes from the same package).
  [[nodiscard]] const PackageKernels& kernels() const noexcept { return *kernels_; }

  // The SM count kernels are configured and launched for: the device's
  // multiprocessor count.
  [[nodiscard]] std::int64_t num_sms() const noexcept { return num_sms_; }
  // Layout measurements: every later SM100 FP8 GEMM uses `layout` where it is
  // a candidate for its shape (the heuristic's choice otherwise); nullopt
  // restores the heuristic. Drops the per-shape kernel choices.
  void set_sm100_fp8_layout_override(std::optional<DeepGemmSm100Fp8Layout> layout);
  // Measured layouts for a weight shape and row range (a package's
  // kernel_dispatch block_fp8_gemm.sm100_layouts): used in place of the
  // heuristic's choice where the layout is a candidate for the launch.
  struct Sm100Fp8LayoutRule {
    std::int64_t n, k, m_min, m_max;
    DeepGemmSm100Fp8Layout layout;
  };
  void set_sm100_fp8_layout_rules(std::vector<Sm100Fp8LayoutRule> rules);
  [[nodiscard]] int arch_major() const noexcept { return arch_major_; }

  // Pre-compile on the node's first rank: the first fp8_gemm of each (N, K)
  // compiles the kernel of every M in `m_list` before it runs, so serving never
  // waits for one. Empty turns it off (the default). Call it before the first
  // fp8_gemm.
  void set_fp8_precompile(std::vector<std::int64_t> m_list);

  // DeepGEMM get_mn_major_tma_aligned_tensor fast path. Input is contiguous
  // FP32 [MN,K] or [B,MN,K]; output has K-major/TMA-aligned strides.
  [[nodiscard]] at::Tensor transpose_fp32(const at::Tensor& input);

  // DeepGEMM SM90 1D2D block-FP8 GEMM (fp8_gemm_nt): [M,K] @ [N,K]^T -> [M,N].
  // sfa is the fp32 [M,K/sf_granularity] activation scale, MN-major and
  // TMA-aligned (used as is) or contiguous row-major, which is first made
  // MN-major with transpose_fp32 as DeepGEMM's get_mn_major_tma_aligned_tensor
  // does. sfb is [ceil(N/sf_granularity),K/sf_granularity], contiguous
  // (K-major) or contiguous after transposing (MN-major); the kernel reads it
  // in that layout. Recipes (1,128,128) and (1,32,32) use FP32 scales. On SM90
  // the configuration is deep_gemm_sm90_fp8_config's.
  [[nodiscard]] at::Tensor fp8_gemm(
      const at::Tensor& a, const at::Tensor& sfa,
      const at::Tensor& b, const at::Tensor& sfb, std::int64_t sf_granularity = 128);

  // DeepGEMM's SM100 fp8_gemm_nt with packed UE8M0 scales (its
  // default recipe (1, 1, 128) for int32 scales, sm100_fp8_fp4_gemm_1d1d):
  // [M,K] @ [N,K]^T -> BF16 [M,N]. a and b are contiguous FP8 e4m3; sfa
  // and sfb are int32 [MN, ceil(K/512)] (four UE8M0 bytes per word, one per
  // 128 K), MN-major and TMA-aligned (stride (1, align(MN, 4))), as
  // per_token_group_quant_fp8_packed_ue8m0 and requant_weight_ue8m0 make
  // them; transform_sf_into_required_layout only checks such scales.
  // Throws unless the device is SM100-family.
  [[nodiscard]] at::Tensor fp8_gemm_ue8m0(
      const at::Tensor& a, const at::Tensor& sfa,
      const at::Tensor& b, const at::Tensor& sfb);

  // Exact DeepGEMM fp8_einsum("bhr,hdr->bhd") Hopper path. The activation
  // scale is the column-major [B*H,K/128] tensor returned by the
  // per-token-group quantizer; weights use [H,N,K] and [H,N/128,K/128].
  [[nodiscard]] at::Tensor fp8_einsum_bhr_hdr_bhd(
      const at::Tensor& a, const at::Tensor& sfa,
      const at::Tensor& b, const at::Tensor& sfb);

  // DeepGEMM's BF16 GEMM for the batch-invariant matmul: contiguous BF16 a
  // [M,K] times the contiguous BF16 weight b [N,K], transposed, into a new
  // BF16 [M,N]. No split-K: every output element reduces over K in the same
  // order whatever M and the selected configuration are, which makes it batch
  // invariant. The configuration is deep_gemm_sm90_bf16_config's.
  [[nodiscard]] at::Tensor bf16_gemm(const at::Tensor& a, const at::Tensor& b);

  struct HcPrenormOutput {
    at::Tensor dot;
    at::Tensor square_sum;
  };
  // DeepGEMM's TF32 HC pre-norm GEMM on Hopper: BF16 residual [M,K] times the
  // FP32 mixing weight [N,K] (N at most 32), split over K into `num_splits`
  // partial products, plus the per-split row square sums.
  [[nodiscard]] HcPrenormOutput hc_prenorm(
      const at::Tensor& residual, const at::Tensor& mixing_weight,
      std::int64_t num_splits);

  // DeepGEMM 0.2.8's SM100 Mega mHC, shifted form with a BF16 output: the
  // post of a sublayer (new_residual = post_mix * x + comb_mix^T residual),
  // the next sublayer's pre (TF32 projection of new_residual by fn, RMS
  // statistics, Sinkhorn: new_prev/post/comb mixes) and the RMSNorm of
  // prev_mix applied to new_residual into y, in one persistent kernel.
  // Shapes: x, y [T,H] BF16; residual, new_residual [T,hc,H] BF16; prev,
  // post, new_prev, new_post [T,hc] FP32; comb, new_comb [T,hc,hc] FP32; fn
  // [hc*(hc+2),hc*H] FP32; scales [3], bases [hc*(hc+2)] FP32; norm [H] BF16.
  struct MegaMhcEps {
    float hc_norm{}, hc_pre{}, post_scale{}, sinkhorn{}, norm{};
    int sinkhorn_iters{};
  };
  [[nodiscard]] static bool mega_mhc_supported(int arch_major, std::int64_t hidden, std::int64_t hc);
  [[nodiscard]] bool mega_mhc_supported(std::int64_t hidden, std::int64_t hc) const {
    return mega_mhc_supported(arch_major_, hidden, hc);
  }
  void mega_mhc_shifted(
      const at::Tensor& x, const at::Tensor& residual, const at::Tensor& prev_mix,
      const at::Tensor& post_mix, const at::Tensor& comb_mix, const at::Tensor& fn,
      const at::Tensor& scales, const at::Tensor& bases, const at::Tensor& norm_weight,
      const MegaMhcEps& eps, const at::Tensor& new_residual, const at::Tensor& new_prev_mix,
      const at::Tensor& new_post_mix, const at::Tensor& new_comb_mix, const at::Tensor& y);

  // Exact SM90 non-paged weighted-ReLU MQA, with 32 or 64 query heads.
  // max_seqlen_k > 0 selects compressed logits relative to key_start;
  // zero selects uncompressed key-token columns. Unwritten columns are
  // unspecified by default; clean_logits selects in-kernel cleaning for
  // uncompressed pooled-ragged prefill.
  [[nodiscard]] at::Tensor fp8_mqa_logits(
      const at::Tensor& query, const at::Tensor& key,
      const at::Tensor& key_scale, const at::Tensor& weights,
      const at::Tensor& key_start, const at::Tensor& key_end,
      std::int64_t max_seqlen_k = 0, bool clean_logits = false);
  // Largest supported group of consecutive queries sharing a page table
  // that evenly divides each request's verify block.
  [[nodiscard]] std::int64_t paged_mqa_query_group(std::int64_t queries_per_request) const;
  // Returns [batch * next_n, max_context_length]. Each group's last
  // context length must cover the earlier queries in that group.
  // `schedule_metadata` is [num_sms() + 1, 2] (get_paged_mqa_logits_metadata
  // for this SM count).
  [[nodiscard]] at::Tensor fp8_paged_mqa_logits(
      const at::Tensor& query, const at::Tensor& fused_key_cache,
      const at::Tensor& weights, const at::Tensor& context_lengths,
      const at::Tensor& block_table, const at::Tensor& schedule_metadata,
      std::int64_t max_context_length, at::ScalarType logits_dtype = at::kFloat);
  // SM90 schedule kernel (64-token pages, no varlen indices).
  // Context lengths are [batch,next_n]. Optional output lets
  // the backend update retained CUDA graph metadata at a stable address.
  [[nodiscard]] at::Tensor get_paged_mqa_logits_metadata(
      const at::Tensor& context_lengths, at::Tensor output = {});

  // ---- SM100 MXFP4 index logits (deep_gemm_fp4_indexer.cpp) ----
  // FP4 operands are packed int8; ue8m0 scales are packed int32 per 128 values.
  // Weights and logits are BF16. These calls require an SM100-family device.

  // fp8_fp4_mqa_logits uses sm100_bf16_mqa_logits with BF16 logits.
  // q [rows,H,64] and kv [n,64] are packed int8; their scales are int32.
  // Weights are [rows,H] BF16; key bounds are [rows] int32. The BF16 output
  // is [rows,max_seqlen_k] with 1024-byte row alignment. Columns past each
  // row's key_end - key_start are undefined.
  [[nodiscard]] at::Tensor fp8_fp4_mqa_logits(
      const at::Tensor& q, const at::Tensor& q_sf, const at::Tensor& kv,
      const at::Tensor& kv_sf, const at::Tensor& weights,
      const at::Tensor& key_start, const at::Tensor& key_end,
      std::int64_t max_seqlen_k);
  // fp8_fp4_paged_mqa_logits uses packed int8 q [B,next_n,H,64] and int32
  // scales [B,next_n,H]. The uint8 index cache has page_kv*64 payload bytes
  // followed by page_kv int32 scales per page. Weights are [B*next_n,H] BF16;
  // context_lengths [B,next_n], block_table [B,*] and schedule
  // [num_sms()+1,2] are int32. Output is BF16 [B*next_n,max_context_length].
  [[nodiscard]] at::Tensor fp8_fp4_paged_mqa_logits(
      const at::Tensor& q, const at::Tensor& q_sf, const at::Tensor& index_cache,
      std::int64_t page_kv, const at::Tensor& weights,
      const at::Tensor& context_lengths, const at::Tensor& block_table,
      const at::Tensor& schedule, std::int64_t max_context_length);
  // get_paged_sparse_mqa_logits_metadata builds the uint8 schedule for
  // fp8_fp4_paged_sparse_mqa_logits. Its zeroed per-stream workspace must
  // be created before CUDA graph capture.
  [[nodiscard]] at::Tensor get_paged_sparse_mqa_logits_metadata(
      const at::Tensor& context_lengths, const at::Tensor& block_table,
      const at::Tensor& request_ids, std::int64_t page_kv,
      const at::Tensor& sparse_blocks, std::int64_t sparse_block_kv);
  // fp8_fp4_paged_sparse_mqa_logits takes q [N,1,32,64] packed int8,
  // scales [N,1,32] int32 and weights [N,32] BF16. BF16 output rows have
  // 1024-byte alignment.
  [[nodiscard]] at::Tensor fp8_fp4_paged_sparse_mqa_logits(
      const at::Tensor& q, const at::Tensor& q_sf, const at::Tensor& index_cache,
      std::int64_t page_kv, const at::Tensor& weights, const at::Tensor& metadata,
      std::int64_t num_max_sparse_blocks, std::int64_t sparse_block_kv);
  // DeepGEMM 0.2.8 SM100 fp8_einsum("bhr,hdr->bhd", recipe (1,1,32)) with FP8
  // output: a [T,G,K], b [G,N,K], d [T,G,N] E4M3; sfa int32 packed UE8M0
  // [T,G,K/128] MN-major over align(T,4) rows; sfb int32 [G,N,K/128] with
  // strides (N*K/128, 1, N); sfd_u8 wo_b's flat 128x4 UE8M0 scales for d as
  // [T, G*N] (padded rows are not written).
  void fp8_bmm_bhr_hdr_fp8out(const at::Tensor& a, const at::Tensor& sfa,
      const at::Tensor& b, const at::Tensor& sfb, at::Tensor& d, at::Tensor& sfd_u8);

 private:
  // A kernel compiled at run time and the dynamic shared memory its
  // launches use.
  struct CompiledKernel {
    TritonCubin* kernel{};
    std::uint32_t shared_bytes{};
    // DeepGEMM 0.2.8 SM100 HC prenorm: kernel takes tensor_map_b2/d2 too.
    bool takes_b2_d2{};
  };
  // An FP8 GEMM shape's configuration and kernel.
  struct Fp8Kernel {
    DeepGemmSm90GemmConfig config;
    CompiledKernel compiled;
  };

  // The kernel the sidecar compiles for `function<arguments>` from `header`
  // (the generated kernel.cu source), with `shared_bytes` reserved.
  [[nodiscard]] TritonCubin& compile(std::string_view header, std::string_view function,
                                     const std::vector<std::string>& arguments,
                                     std::int64_t threads, std::int64_t cluster_size,
                                     std::int64_t shared_bytes);
  [[nodiscard]] TritonCubin& transpose_kernel(std::int64_t sf_k, std::int64_t shared_bytes);
  // num_groups > 1 or batched: the batched kernel of fp8_einsum.
  [[nodiscard]] const Fp8Kernel& fp8_kernel(std::int64_t num_groups, bool batched,
                                            std::int64_t m, std::int64_t n, std::int64_t k,
                                            std::int64_t sf_granularity = 128,
                                            bool sfb_mn_major = false);
  [[nodiscard]] const CompiledKernel& bf16_kernel(const DeepGemmSm90GemmConfig& config);
  // The pre-compile of fp8_gemm's (N, K), once, when it is on.
  void precompile_fp8(std::int64_t n, std::int64_t k, std::int64_t sf_granularity);

  const PackageKernels* kernels_{};
  int device_index_{};
  std::int64_t num_sms_{};
  int arch_major_{};
  // Guards the kernel maps: model layers may resolve kernels from several
  // host threads.
  std::mutex mutex_;
  std::unordered_map<std::int64_t, TritonCubin*> transpose_kernels_;
  std::map<std::array<std::int64_t, 3>, CompiledKernel> fp8_bmm_fp8out_kernels_;
  // Keyed by (num_groups, batched, m, n, k, sf_granularity, sfb_mn_major).
  std::map<std::array<std::int64_t, 7>, Fp8Kernel> fp8_kernels_;
  // Keyed by (block_m, block_n, cluster_m, cluster_n).
  std::unordered_map<std::uint64_t, CompiledKernel> bf16_kernels_;
  // Keyed by (n, k, num_splits).
  std::map<std::array<std::int64_t, 3>, CompiledKernel> hc_prenorm_kernels_;
  // Mega mHC: keyed by (hidden, num_splits); split barriers zeroed once per stream.
  std::map<std::array<std::int64_t, 2>, CompiledKernel> mega_mhc_kernels_;
  std::map<std::uintptr_t, at::Tensor> mega_mhc_barriers_;
  // Non-paged: (heads, compressed, clean_logits). Paged: heads. Existing 64-head callers
  // retain exactly their previous instantiations and launch configuration.
  std::map<std::array<std::int64_t, 3>, CompiledKernel> fp8_mqa_logits_kernels_;
  std::map<std::tuple<std::int64_t, std::int64_t, at::ScalarType>, CompiledKernel> fp8_paged_mqa_logits_kernels_;
  std::map<std::int64_t, CompiledKernel> paged_mqa_metadata_kernels_;
  // The pre-compile's M list and the (N, K, sf_granularity) it has covered.
  std::vector<std::int64_t> fp8_precompile_m_list_;
  std::set<std::array<std::int64_t, 3>> fp8_precompiled_;

  // ---- SM100 block-FP8 GEMM (deep_gemm_sm100_fp8_gemm.cpp) ----
  struct Sm100Fp8Kernel {
    DeepGemmSm100Fp8GemmConfig config;
    CompiledKernel compiled;
  };
  [[nodiscard]] const Sm100Fp8Kernel& sm100_fp8_kernel(std::int64_t m, std::int64_t n,
                                                       std::int64_t k);
  // The pre-compile of fp8_gemm_ue8m0's (N, K), once, when it is on.
  void precompile_fp8_ue8m0(std::int64_t n, std::int64_t k);
  // Keyed by the template arguments (one instantiation per configuration).
  std::map<std::vector<std::string>, CompiledKernel> sm100_fp8_compiled_;
  // Keyed by (m, n, k).
  std::map<std::array<std::int64_t, 3>, Sm100Fp8Kernel> sm100_fp8_kernels_;
  std::optional<DeepGemmSm100Fp8Layout> sm100_fp8_layout_override_;
  std::vector<Sm100Fp8LayoutRule> sm100_fp8_layout_rules_;
  std::set<std::array<std::int64_t, 2>> sm100_fp8_precompiled_;

  // ---- SM100 MXFP4 index logits (deep_gemm_fp4_indexer.cpp) ----
  void require_sm100_fp4_indexer(const char* operation) const;
  // Keyed by (heads, block_q).
  std::map<std::array<std::int64_t, 2>, CompiledKernel> fp4_mqa_logits_kernels_;
  // Keyed by (next_n, heads, page_kv).
  std::map<std::array<std::int64_t, 3>, CompiledKernel> fp4_paged_mqa_logits_kernels_;
  // Keyed by (num_max_sparse_blocks, page_kv, sparse_block_kv).
  std::map<std::array<std::int64_t, 3>, CompiledKernel> sparse_mqa_metadata_kernels_;
  // Keyed by (page_kv, sparse_block_kv).
  std::map<std::array<std::int64_t, 2>, CompiledKernel> fp4_paged_sparse_mqa_logits_kernels_;
  // get_sparse_mqa_logits_workspace keeps one zeroed workspace per stream.
  std::map<std::uintptr_t, at::Tensor> sparse_mqa_workspaces_;
};

}  // namespace qvac_grid
