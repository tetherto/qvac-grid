#pragma once
#include "qvac_grid/kernels/package_kernels.h"
#include <ATen/ATen.h>
#include <cstdint>
#include <map>
#include <mutex>
#include <string>
#include <utility>
namespace qvac_grid {
// Fused V4.1 attention kernels from the package: Q RoPE, inverse RoPE + WO-A,
// ratio-1/2 compression and the FP4 index-K store. Each is used only when the
// package has its module for this geometry. Frequencies are interleaved
// real/imag [max_pos, rope].
class DeepseekV41FusedKernels {
 public:
  // Compressed caches use deepseek_v4 KVLayout::V4.
  static constexpr const char* kLayout = "V4";
  // Most rows the fused WO-A kernel takes, and the only WO-A rank it supports.
  static constexpr std::int64_t kWoAMaxTokens = 32;
  static constexpr std::int64_t kWoARank = 1024;

  explicit DeepseekV41FusedKernels(const PackageKernels& kernels):kernels_(&kernels) {}

  // RoPE of the last rope_dim features of every head of q into a (possibly
  // head-padded) output.
  [[nodiscard]] bool has_q_rope(std::int64_t head_dim,std::int64_t rope_dim) const;
  void q_rope_out(const at::Tensor& q,at::Tensor out,const at::Tensor& freqs,
                  const at::Tensor& positions) const;

  // Inverse RoPE + grouped BF16 WO-A in one launch,
  // for 1..kWoAMaxTokens rows. x [T,G,K] (row stride free), weight [G,R,K].
  [[nodiscard]] bool has_rope_wo_a(std::int64_t groups,std::int64_t rank) const;
  [[nodiscard]] at::Tensor rope_wo_a(const at::Tensor& x,const at::Tensor& weight,
      const at::Tensor& freqs,const at::Tensor& positions) const;

  // Ratio-1 (c1_decode) or ratio-2 (c2) compression, page_size being
  // the compressed pool's slots per page.
  [[nodiscard]] bool has_low_ratio_compress(std::int64_t ratio,std::int64_t head_dim,
      std::int64_t rope_dim,std::int64_t page_size) const;
  at::Tensor c1_decode_norm_rope_store(const at::Tensor& kv_input,
      const at::Tensor& norm_weight,const at::Tensor& positions,const at::Tensor& out_loc,
      double eps,const at::Tensor& freqs,at::Tensor k_cache,std::int64_t page_size) const;
  at::Tensor c2_decode_norm_rope_store(const at::Tensor& kv_input,at::Tensor kv_state,
      const at::Tensor& norm_weight,const at::Tensor& positions,const at::Tensor& req,
      const at::Tensor& raw_out_loc,double eps,const at::Tensor& freqs,at::Tensor k_cache,
      std::int64_t page_size,std::int64_t ring_size,std::int64_t draft_len=1) const;
  at::Tensor c2_prefill_norm_rope_store(const at::Tensor& kv_input,at::Tensor kv_state,
      const at::Tensor& norm_weight,const at::Tensor& positions,const at::Tensor& req,
      const at::Tensor& raw_out_loc,double eps,const at::Tensor& freqs,at::Tensor k_cache,
      const at::Tensor& extend_start_loc,const at::Tensor& extend_seq_lens,
      std::int64_t page_size,std::int64_t ring_size) const;

  // Normalizes, rotates, quantizes to FP4 and stores index keys; page_size is
  // the index cache's slots per page (cache.size(1) / 68 for a 128-wide key).
  [[nodiscard]] bool has_index_k(std::int64_t head_dim,std::int64_t rope_dim,
      std::int64_t page_size,std::int64_t ratio) const;
  void index_k_norm_rope_pack_store(const at::Tensor& input,const at::Tensor& norm_weight,
      double eps,const at::Tensor& freqs,const at::Tensor& positions,const at::Tensor& loc,
      at::Tensor cache,std::int64_t ratio) const;

 private:
  // Find the package operation for a JIT module stem and its template
  // arguments, including trailing pdl when required. Empty if absent.
  [[nodiscard]] const std::string& find(const std::string& stem,bool pdl_suffix) const;
  [[nodiscard]] const std::string& require(const std::string& stem,bool pdl_suffix) const;
  const PackageKernels* kernels_;
  mutable std::mutex mutex_;
  mutable std::map<std::string,std::string> found_;
};
}  // namespace qvac_grid
