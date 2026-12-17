#pragma once
#include "qvac_grid/models/deepseek_v41/deepseek_v41_parameters.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/layers/tiny_gemm.h"
namespace qvac_grid {
at::Tensor deepseek_v41_rope_fake_quant(const PackageKernels& kernels,
    const at::Tensor& input, const at::Tensor& freqs_real, std::int64_t rope_dim,
    bool compressed_kv = false);
class DeepseekV41Indexer {
 public:
  DeepseekV41Indexer(DeepseekV41Parameters& parameters,const json::Value& config,
                    const PackageKernels& kernels,std::int64_t layer, bool fused_prefill = false);
  at::Tensor queries(const at::Tensor& q_lora,const at::Tensor& freqs_real) const;
  // wq_b(q_lora) before RoPE and quantization: [rows, heads, index_head_dim].
  at::Tensor query_projection(const at::Tensor& q_lora) const;
  std::int64_t heads() const { return heads_; }
  std::int64_t head_dim() const { return dim_; }
  std::int64_t rope_dim() const { return rope_; }
  // Scale the head weights by the softmax scale divided by the square root of the head count.
  double head_weight_scale() const;
  at::Tensor index_keys(const at::Tensor& latent,const at::Tensor& freqs_real) const;
  void store_index_keys(const at::Tensor& latent,const at::Tensor& freqs_real,
      const at::Tensor& positions,const at::Tensor& locations,
      const at::Tensor& cache,std::int64_t ratio) const;
  // Key projection before k_norm, for the fused index-K store.
  at::Tensor key_projection(const at::Tensor& latent) const;
  const at::Tensor& key_norm_weight() const { return key_norm_; }
  double key_norm_eps() const { return eps_; }
  at::Tensor head_weights_raw(const at::Tensor& hidden) const;
  at::Tensor head_weights(const at::Tensor& hidden) const;
  at::Tensor scores(const at::Tensor& q,const at::Tensor& k,const at::Tensor& weights,
                    bool retain_bf16 = false) const;
  // A consumer row's scores over its candidate
  // columns only ([rows, blocks*block_size] in block order, -inf where masked),
  // used when can_use_candidate_scores holds for the request.
  static bool can_use_candidate_scores(const at::Tensor& q,const at::Tensor& k,
      const at::Tensor& weights,std::int64_t candidate_width,std::int64_t lc);
  at::Tensor candidate_scores(const at::Tensor& q,const at::Tensor& k,const at::Tensor& weights,
      const at::Tensor& blocks,const at::Tensor& lens,std::int64_t block_size, bool retain_bf16 = false) const;
 private:
  at::Tensor reduce_head_scores(const at::Tensor& per_head, const at::Tensor& weights,
                                bool retain_bf16) const;
  at::Tensor small_linear(const at::Tensor& x,const at::Tensor& weight) const;
  const PackageKernels* kernels_;
  std::string fused_kernel_;
  std::int64_t tile_rows_{}, tile_keys_{};
  LinearBase *query_, *weights_;
  at::Tensor key_weight_, key_norm_;
  std::int64_t heads_, dim_, rope_;
  double eps_;
  mutable std::map<std::pair<std::int64_t,std::int64_t>,std::unique_ptr<TinyGemm>> tiny_gemms_;
};
}  // namespace qvac_grid
