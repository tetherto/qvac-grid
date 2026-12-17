#pragma once

#include "qvac_grid/utils/json.h"
#include "qvac_grid/layers/linear/linear.h"
#include "qvac_grid/layers/quantization/quantization_config.h"
#include "qvac_grid/layers/quantization/nvfp4_marlin.h"

#include <filesystem>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace qvac_grid {

class ModelOptFp8Linear;
class ModelOptFp4Linear;

// ModelOptQuantConfig: the exclusions shared by the ModelOpt configs. A linear
// layer excluded by is_layer_skipped (packed shards must agree) or
// is_layer_excluded (glob patterns, also per dotted part and without
// "language_model.") gets UnquantizedLinearMethod.
class ModelOptQuantConfig : public QuantizationConfig {
 public:
  void apply_weight_name_mapper(const WeightsMapper& mapper) override;
  [[nodiscard]] std::unique_ptr<BaseKVCacheMethod> get_quant_method(
      const RadixAttention&, std::string_view) const override {
    return kv_cache_quant_algo_ && !kv_cache_quant_algo_->empty()
        ? std::make_unique<BaseKVCacheMethod>() : nullptr;
  }
  [[nodiscard]] const std::optional<std::string>& kv_cache_quant_algo() const noexcept {
    return kv_cache_quant_algo_;
  }
  [[nodiscard]] const std::vector<std::string>& exclude_modules() const noexcept {
    return exclude_modules_;
  }
  [[nodiscard]] bool is_layer_excluded(std::string_view prefix) const;
  // utils.is_layer_skipped with this config's packed_modules_mapping.
  [[nodiscard]] bool is_layer_skipped(std::string_view prefix) const;

 protected:
  ModelOptQuantConfig(std::optional<std::string> kv_cache_quant_algo,
                      std::vector<std::string> exclude_modules,
                      PackedModulesMapping packed_modules_mapping);

  std::optional<std::string> kv_cache_quant_algo_;
  std::vector<std::string> exclude_modules_;
  PackedModulesMapping packed_modules_mapping_;
};

// ModelOptFp8Config: static per-tensor FP8 W8A8 (quant_algo "FP8").
class ModelOptFp8Config final : public ModelOptQuantConfig {
 public:
  ModelOptFp8Config(bool is_checkpoint_fp8_serialized,
                    std::optional<std::string> kv_cache_quant_algo,
                    std::vector<std::string> exclude_modules,
                    PackedModulesMapping packed_modules_mapping);
  [[nodiscard]] static std::unique_ptr<ModelOptFp8Config> from_config(const json::Value& config);
  [[nodiscard]] std::string get_name() const override { return "modelopt_fp8"; }
  [[nodiscard]] std::unique_ptr<LinearMethodBase> get_quant_method(
      const LinearBase& layer, std::string_view prefix) const override;
  [[nodiscard]] bool is_checkpoint_fp8_serialized() const noexcept {
    return is_checkpoint_fp8_serialized_;
  }

 private:
  bool is_checkpoint_fp8_serialized_;
};

// ModelOptFp4Config: NVFP4 (W4A4), NVFP4_AWQ and W4A16_NVFP4 checkpoints.
// Serialized NVFP4 storage supports W4A4 CUTLASS and W4A16 Marlin.
// The package binding selects the backend before weight preparation.
class ModelOptFp4Config final : public ModelOptQuantConfig {
 public:
  ModelOptFp4Config(bool is_checkpoint_nvfp4_serialized,
                    std::optional<std::string> kv_cache_quant_algo,
                    std::optional<std::int64_t> group_size,
                    std::vector<std::string> exclude_modules,
                    PackedModulesMapping packed_modules_mapping, bool is_awq = false);
  [[nodiscard]] static std::unique_ptr<ModelOptFp4Config> from_config(const json::Value& config);
  [[nodiscard]] std::string get_name() const override { return "modelopt_fp4"; }
  [[nodiscard]] std::unique_ptr<LinearMethodBase> get_quant_method(
      const LinearBase& layer, std::string_view prefix) const override;
  [[nodiscard]] std::unique_ptr<FusedMoEMethodBase> get_quant_method(
      const FusedMoE& layer, std::string_view prefix) const override;
  [[nodiscard]] bool is_checkpoint_nvfp4_serialized() const noexcept {
    return is_checkpoint_nvfp4_serialized_;
  }
  [[nodiscard]] std::int64_t group_size() const;
  [[nodiscard]] bool is_awq() const noexcept { return is_awq_; }
  bool is_w4a16 = false;
  // Resolved --fp4-gemm-backend, supplied before model construction. Existing
  // SM12x callers retain CUTLASS; a Marlin package is an explicit binding,
  // never inferred from a model name or a hard-coded device generation.
  void set_linear_backend(std::string backend);
  const std::string& linear_backend() const noexcept { return linear_backend_; }

 private:
  bool is_checkpoint_nvfp4_serialized_;
  std::optional<std::int64_t> group_size_;
  bool is_awq_;
  std::string linear_backend_ = "auto";
};

// ModelOptMixedPrecisionConfig: quant_algo "MIXED_PRECISION", each module's
// algorithm from quantized_layers (resolve_quant_algo).
class ModelOptMixedPrecisionConfig final : public ModelOptQuantConfig {
 public:
  void apply_weight_name_mapper(const WeightsMapper& mapper) override;
  [[nodiscard]] static std::unique_ptr<ModelOptMixedPrecisionConfig> from_config(
      const json::Value& config);
  [[nodiscard]] std::string get_name() const override { return "modelopt_mixed"; }
  [[nodiscard]] std::unique_ptr<LinearMethodBase> get_quant_method(
      const LinearBase& layer, std::string_view prefix) const override;
  [[nodiscard]] std::unique_ptr<FusedMoEMethodBase> get_quant_method(
      const FusedMoE& layer, std::string_view prefix) const override;
  // The upper-case algorithm of `prefix`, if any.
  [[nodiscard]] std::optional<std::string> resolve_quant_algo(std::string_view prefix) const;

 private:
  ModelOptMixedPrecisionConfig(std::optional<std::string> kv_cache_quant_algo,
                               std::vector<std::string> exclude_modules,
                               PackedModulesMapping packed_modules_mapping,
                               std::map<std::string, std::string, std::less<>> quantized_layers,
                               std::int64_t group_size, std::int64_t fp8_block_size);

  // quantized_layers: prefix -> upper-case quant_algo.
  std::map<std::string, std::string, std::less<>> quantized_layers_;
  // Block size of the FP8_PB_WO / FP8_BLOCK_SCALES layers (fp8_block_config).
  std::int64_t fp8_block_size_;
  std::unique_ptr<ModelOptFp8Config> fp8_config_;
  std::unique_ptr<ModelOptFp4Config> nvfp4_config_;
};

// ModelOptFp8LinearMethod: FP8 weight [N, K] with per-shard weight and input
// scales; process_weights_after_loading requantizes the shards to the
// largest weight scale (requantize_with_max_scale) and takes the largest
// input scale; apply quantizes the input and runs the GEMM ModelOptFp8Linear
// selects for the package.
class ModelOptFp8LinearMethod final : public LinearMethodBase {
 public:
  explicit ModelOptFp8LinearMethod(const ModelOptFp8Config& quant_config);
  ~ModelOptFp8LinearMethod() override;
  void create_weights(LinearBase& layer, std::int64_t input_size_per_partition,
                      const std::vector<std::int64_t>& output_partition_sizes,
                      std::int64_t input_size, std::int64_t output_size,
                      at::ScalarType params_dtype) override;
  void process_weights_after_loading(LinearBase& layer) override;
  [[nodiscard]] at::Tensor apply(const LinearBase& layer, const at::Tensor& x,
                                 const std::optional<at::Tensor>& bias) const override;
  [[nodiscard]] std::string_view name() const noexcept override {
    return "ModelOptFp8LinearMethod";
  }
  [[nodiscard]] const QuantizationConfig* quant_config() const noexcept override {
    return &quant_config_;
  }
  // The processed layer, for fixtures.
  [[nodiscard]] const ModelOptFp8Linear& linear() const;

 private:
  const ModelOptFp8Config& quant_config_;
  std::unique_ptr<ModelOptFp8Linear> linear_;
};

// ModelOptFp4LinearMethod: packed e2m1 weight [N, K/2], e4m3 block
// scales [N, K/group], per-shard weight_scale_2 and input_scale; after
// loading, alpha = max(input_scale) * max(weight_scale_2) and the block
// scales are swizzled for CUTLASS, or repacked with global scales for Marlin
// when the resolved backend binding selects it (execution still unavailable).
class ModelOptFp4LinearMethod : public LinearMethodBase {
 public:
  // `backend` is the resolved --fp4-gemm-backend.
  ModelOptFp4LinearMethod(const ModelOptFp4Config& quant_config,
                          std::string backend = "flashinfer_cutlass");
  ~ModelOptFp4LinearMethod() override;
  void create_weights(LinearBase& layer, std::int64_t input_size_per_partition,
                      const std::vector<std::int64_t>& output_partition_sizes,
                      std::int64_t input_size, std::int64_t output_size,
                      at::ScalarType params_dtype) override;
  void process_weights_after_loading(LinearBase& layer) override;
  [[nodiscard]] at::Tensor apply(const LinearBase& layer, const at::Tensor& x,
                                 const std::optional<at::Tensor>& bias) const override;
  [[nodiscard]] std::string_view name() const noexcept override {
    return "ModelOptFp4LinearMethod";
  }
  [[nodiscard]] const QuantizationConfig* quant_config() const noexcept override {
    return &quant_config_;
  }
  // The processed layer: its quantizer and pre-quantized forward feed the
  // fused SiLU x mul + NVFP4 quantization into down_proj.
  [[nodiscard]] const ModelOptFp4Linear& linear() const;

 private:
  const ModelOptFp4Config& quant_config_;
  std::string backend_;
  std::unique_ptr<ModelOptFp4Linear> linear_;
};

// Marlin backend of ModelOptFp4LinearMethod. Reuse its checkpoint
// parameters/loaders; existing CUTLASS forwards stay unchanged.
class ModelOptFp4MarlinLinearMethod final : public ModelOptFp4LinearMethod {
 public:
  explicit ModelOptFp4MarlinLinearMethod(const ModelOptFp4Config& config)
      : ModelOptFp4LinearMethod(config), config_(config) {}
  void process_weights_after_loading(LinearBase& layer) override;
  at::Tensor apply(const LinearBase& layer, const at::Tensor& x,
                   const std::optional<at::Tensor>& bias) const override;
  const Nvfp4MarlinWeights& marlin_weights() const;
 private:
  const ModelOptFp4Config& config_;
  std::optional<Nvfp4MarlinWeights> marlin_;
};

}  // namespace qvac_grid
