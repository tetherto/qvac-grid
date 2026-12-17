#pragma once

#include "qvac_grid/utils/json.h"
#include "qvac_grid/model_loader/weights_mapper.h"

#include <ATen/ATen.h>

#include <array>
#include <filesystem>
#include <map>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace qvac_grid {

class LinearBase;
class QuantizationConfig;
class FusedMoE;
class FusedMoEMethodBase;
class RadixAttention;

// A model class's packed_modules_mapping: fused module name -> the
// checkpoint modules it stacks (qkv_proj -> q_proj, k_proj, v_proj).
using PackedModulesMapping = std::map<std::string, std::vector<std::string>, std::less<>>;

class QuantizeMethodBase {
 public:
  virtual ~QuantizeMethodBase() = default;
  virtual void process_weights_after_loading(LinearBase& layer) { (void)layer; }
};

// Checkpoint-owned per-tensor cache scales, including the default unit scales
// when the checkpoint does not provide them.
class BaseKVCacheMethod : public QuantizeMethodBase {
 public:
  void create_weights(RadixAttention& layer, at::Device device) const;
  void process_weights_after_loading(RadixAttention& layer) const;
};

// Quantization method of a linear layer. create_weights registers the layer's
// parameters with `weight_loader` as their loader; apply runs the layer.
class LinearMethodBase : public QuantizeMethodBase {
 public:
  // The parameters' loader is layer.method_weight_loader(): weight_loader_v2
  // when uses_weight_loader_v2(), else weight_loader.
  virtual void create_weights(LinearBase& layer, std::int64_t input_size_per_partition,
                              const std::vector<std::int64_t>& output_partition_sizes,
                              std::int64_t input_size, std::int64_t output_size,
                              at::ScalarType params_dtype) = 0;
  [[nodiscard]] virtual at::Tensor apply(const LinearBase& layer, const at::Tensor& x,
                                         const std::optional<at::Tensor>& bias) const = 0;
  // The method's class name, which also decides the weight loader: the
  // methods in WEIGHT_LOADER_V2_SUPPORTED load their parameters through
  // weight_loader_v2.
  [[nodiscard]] virtual std::string_view name() const noexcept = 0;
  [[nodiscard]] virtual bool uses_weight_loader_v2() const;
  // quant_method.quant_config, or nullptr (UnquantizedLinearMethod).
  [[nodiscard]] virtual const QuantizationConfig* quant_config() const noexcept {
    return nullptr;
  }
};

class QuantizationConfig {
 public:
  virtual ~QuantizationConfig() = default;
  virtual void apply_weight_name_mapper(const WeightsMapper&) {}
  [[nodiscard]] virtual std::string get_name() const = 0;
  // The method for the linear layer `prefix` (its full checkpoint name), or
  // nullptr when the config does not quantize that kind of layer.
  [[nodiscard]] virtual std::unique_ptr<LinearMethodBase> get_quant_method(
      const LinearBase& layer, std::string_view prefix) const = 0;
  [[nodiscard]] virtual std::unique_ptr<FusedMoEMethodBase> get_quant_method(
      const FusedMoE& layer, std::string_view prefix) const;
  [[nodiscard]] virtual std::unique_ptr<BaseKVCacheMethod> get_quant_method(
      const RadixAttention&, std::string_view) const { return nullptr; }
  // Fp8Config.weight_block_size, which the merged/QKV loaders read for
  // BlockQuantScaleParameter shards.
  [[nodiscard]] virtual std::optional<std::array<std::int64_t, 2>> weight_block_size() const {
    return std::nullopt;
  }
};

// get_quantization_config + from_config: builds the config registered as
// `quantization` in BASE_QUANTIZATION_METHODS (the CUDA registry) from the
// checkpoint's quantization config. A registered but unimplemented name and
// an unregistered name both refuse to start with a message naming the method.
using QuantizationConfigFactory =
    std::function<std::unique_ptr<QuantizationConfig>(const json::Value& config)>;
[[nodiscard]] std::unique_ptr<QuantizationConfig> get_quantization_config(
    std::string_view quantization, const json::Value& config);
// Every known quantization method name, and whether it is supported.
struct QuantizationMethodEntry {
  std::string_view name;
  QuantizationConfigFactory factory;  // empty: not supported
};
[[nodiscard]] const std::vector<QuantizationMethodEntry>& quantization_methods();

// Whether `prefix` is in `ignored_layers` on dotted module boundaries; a fused
// module (from `fused_mapping`, else qkv_proj / gate_up_proj) requires its
// shards to agree.
[[nodiscard]] bool is_layer_skipped(std::string_view prefix,
                                    const std::vector<std::string>& ignored_layers,
                                    const PackedModulesMapping& fused_mapping);

// The checkpoint's quantization config, resolved without --quantization:
// config.json's quantization_config, else hf_quant_config.json; a ModelOpt
// quant_algo names the method; from_config with the model's
// packed_modules_mapping. nullptr for an unquantized checkpoint. An
// unimplemented method refuses to start.
[[nodiscard]] std::unique_ptr<QuantizationConfig> get_quant_config(
    const std::filesystem::path& model_directory,
    const PackedModulesMapping& packed_modules_mapping,
    const WeightsMapper* hf_to_native_mapper = nullptr);

}  // namespace qvac_grid
