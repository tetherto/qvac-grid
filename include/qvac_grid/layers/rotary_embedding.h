#pragma once

#include <ATen/ATen.h>
#include "qvac_grid/utils/json.h"
#include <memory>
#include <optional>
#include <string_view>
#include <vector>

namespace qvac_grid {
class PackageKernels;

// In-place table RoPE. Q/K are [tokens,heads,D] views; D may be a rotary slice
// of a larger head. Modules are AOT specializations selected by dtype, rotary
// width and layout from the package.
void table_rope_inplace(const PackageKernels&, at::Tensor q, at::Tensor k,
    const at::Tensor& cos_sin_cache, const at::Tensor& positions, bool is_neox);

// Optional unweighted head norm, complex rotary tail, and a caller-owned
// (possibly head-padded) output in one launch.
void complex_rope_out(const PackageKernels& kernels, const at::Tensor& input,
    at::Tensor output, const at::Tensor& freqs, const at::Tensor& positions,
    std::optional<double> norm_eps = {});

// Table construction only. Applying rotary embeddings stays with the caller's
// kernels. Device is explicit instead of a default-device scope.
struct RotaryEmbeddingOptions {
  std::int64_t head_size = 0, rotary_dim = 0, max_position = 0;
  double base = 10000;
  bool is_neox_style = true;
  json::Value rope_scaling;
  at::ScalarType dtype = at::kFloat;
  double partial_rotary_factor = 1.0;
  json::Value dual_chunk_attention_config;
  at::Device device = at::kCPU;
};

class RotaryEmbedding {
 public:
  explicit RotaryEmbedding(RotaryEmbeddingOptions options);
  virtual ~RotaryEmbedding() = default;
  virtual std::string_view class_name() const { return "RotaryEmbedding"; }
  at::Tensor cos_sin_cache;
  at::Tensor axis_map;
  const RotaryEmbeddingOptions options;
  // The memory defaults count every RoPE cache as expanded before memory
  // profiling. Account for the omitted expansion from the cache's own shape
  // and dtype.
  std::int64_t omitted_resident_bytes(std::int64_t context_length,
      std::int64_t speculative_steps = 0, std::int64_t speculative_drafts = 0) const;
  // Incremental, aligned extension. Existing rows stay identical.
  virtual void ensure_cos_sin_cache_length(std::int64_t needed_max_pos);
 protected:
  RotaryEmbedding(RotaryEmbeddingOptions options, bool defer);
  virtual at::Tensor _compute_inv_freq() const;
  virtual at::Tensor _compute_cos_sin_cache() const;
  void initialize();
  void extend_cache(std::int64_t needed_max_pos, double magnitude);
};

class MRotaryEmbedding final : public RotaryEmbedding {
 public:
  explicit MRotaryEmbedding(RotaryEmbeddingOptions options);
  std::string_view class_name() const override { return "MRotaryEmbedding"; }
  std::vector<std::int64_t> mrope_section;
  bool mrope_interleaved = false, mrope_interleaved_glm = false;
 private:
  at::Tensor _build_axis_map() const;
};

class YaRNScalingRotaryEmbedding : public RotaryEmbedding {
 public:
  explicit YaRNScalingRotaryEmbedding(RotaryEmbeddingOptions options);
  std::string_view class_name() const override { return "YaRNScalingRotaryEmbedding"; }
  void ensure_cos_sin_cache_length(std::int64_t needed_max_pos) override;
 protected:
  YaRNScalingRotaryEmbedding(RotaryEmbeddingOptions options, bool legacy_magnitude_ratio);
  at::Tensor _compute_inv_freq() const override;
  at::Tensor _compute_cos_sin_cache() const override;
  double scaling_factor_, extrapolation_factor_, beta_fast_, beta_slow_, mscale_;
  bool truncate_;
};

class DeepseekScalingRotaryEmbedding final : public YaRNScalingRotaryEmbedding {
 public:
  explicit DeepseekScalingRotaryEmbedding(RotaryEmbeddingOptions options);
  std::string_view class_name() const override { return "DeepseekScalingRotaryEmbedding"; }
};

// precompute_freqs_cis on the loading device; the interleaved kernel view
// aliases the complex storage. A separate real cos/sin cache is read only on
// NPU and is not built.
class ComplexRotaryEmbedding final : public RotaryEmbedding {
 public:
  explicit ComplexRotaryEmbedding(RotaryEmbeddingOptions options);
  std::string_view class_name() const override { return "ComplexRotaryEmbedding"; }
  void ensure_cos_sin_cache_length(std::int64_t needed_max_pos) override;
  at::Tensor freqs_cis;
 private:
  at::Tensor _compute_cos_sin_cache() const override;
};

[[nodiscard]] std::shared_ptr<RotaryEmbedding> get_rope(RotaryEmbeddingOptions options);
}  // namespace qvac_grid
