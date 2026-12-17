// Replays tools/upstream_reference/linear_weight_loader_differential.py's
// cases through the native linear layers and requires the same
// construction and load errors and byte-identical parameters.
//
//   linear_weight_loader_replay <harness output directory>

#include "qvac_grid/utils/json.h"
#include "qvac_grid/layers/linear/linear.h"
#include "qvac_grid/model_loader/torch_checkpoint.h"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>

namespace {

using namespace qvac_grid;

std::int64_t ceil_div(std::int64_t a, std::int64_t b) { return (a + b - 1) / b; }

// The harness's ParameterProbeMethod: one parameter of each
// BasevLLMParameter class, loaded through weight_loader_v2.
class ParameterProbeMethod final : public LinearMethodBase {
 public:
  explicit ParameterProbeMethod(const QuantizationConfig& config) : config_(config) {}
  void create_weights(LinearBase& layer, std::int64_t input_size_per_partition,
                      const std::vector<std::int64_t>& output_partition_sizes, std::int64_t,
                      std::int64_t, at::ScalarType) override {
    const auto loader = layer.method_weight_loader();
    std::int64_t rows = 0;
    for (const auto size : output_partition_sizes) rows += size;
    const auto block = *config_.weight_block_size();
    const auto options = at::TensorOptions().dtype(at::kFloat);
    layer.register_parameter("weight", std::make_unique<ModelWeightParameter>(
        at::empty({rows, input_size_per_partition}, options), 1, 0, loader));
    auto scale = std::make_unique<PerTensorScaleParameter>(
        at::empty({static_cast<std::int64_t>(output_partition_sizes.size())}, options), loader);
    scale->needs_scalar_to_array = true;
    layer.register_parameter("weight_scale", std::move(scale));
    layer.register_parameter("weight_scale_inv", std::make_unique<BlockQuantScaleParameter>(
        at::empty({ceil_div(rows, block[0]), ceil_div(input_size_per_partition, block[1])},
                  options),
        1, 0, loader));
    layer.register_parameter("channel_scale", std::make_unique<ChannelQuantScaleParameter>(
        at::empty({rows, 1}, options), 0, loader));
    layer.register_parameter("row_scale", std::make_unique<RowvLLMParameter>(
        at::empty({input_size_per_partition}, options), 0, loader));
  }
  at::Tensor apply(const LinearBase&, const at::Tensor&,
                   const std::optional<at::Tensor>&) const override {
    throw std::logic_error("probe method has no forward");
  }
  std::string_view name() const noexcept override { return "ParameterProbeMethod"; }
  bool uses_weight_loader_v2() const override { return true; }
  const QuantizationConfig* quant_config() const noexcept override { return &config_; }

 private:
  const QuantizationConfig& config_;
};

class ProbeConfig final : public QuantizationConfig {
 public:
  explicit ProbeConfig(std::array<std::int64_t, 2> block) : block_(block) {}
  std::string get_name() const override { return "parameter_probe"; }
  std::unique_ptr<LinearMethodBase> get_quant_method(const LinearBase&,
                                                     std::string_view) const override {
    return std::make_unique<ParameterProbeMethod>(*this);
  }
  std::optional<std::array<std::int64_t, 2>> weight_block_size() const override {
    return block_;
  }

 private:
  std::array<std::int64_t, 2> block_;
};

std::unique_ptr<LinearBase> build(const json::Value& spec, const json::Value& method,
                                  const QuantizationConfig* config, LinearParallelGroup group) {
  LinearOptions options;
  options.bias = method.at("bias").boolean();
  options.params_dtype = at::kFloat;
  options.quant_config = config;
  options.prefix = "layer";
  options.tp_group = group;
  const auto& kind = spec.at("kind").string();
  if (kind == "replicated")
    return std::make_unique<ReplicatedLinear>(spec.at("input_size").integer(),
                                              spec.at("output_size").integer(), options);
  if (kind == "column")
    return std::make_unique<ColumnParallelLinear>(spec.at("input_size").integer(),
                                                  spec.at("output_size").integer(), options);
  if (kind == "merged") {
    std::vector<std::int64_t> sizes;
    for (const auto& size : spec.at("output_sizes").array()) sizes.push_back(size.integer());
    return std::make_unique<MergedColumnParallelLinear>(spec.at("input_size").integer(),
                                                        sizes, options);
  }
  if (kind == "qkv") {
    const auto& object = spec.object();
    std::optional<std::int64_t> v_head_size;
    if (const auto found = object.find("v_head_size");
        found != object.end() && !found->second.is_null())
      v_head_size = found->second.integer();
    return std::make_unique<QKVParallelLinear>(
        spec.at("hidden_size").integer(), spec.at("head_size").integer(),
        spec.at("total_num_heads").integer(), spec.at("total_num_kv_heads").integer(), options,
        v_head_size);
  }
  if (kind == "row")
    return std::make_unique<RowParallelLinear>(spec.at("input_size").integer(),
                                               spec.at("output_size").integer(), options, true,
                                               false);
  throw std::invalid_argument("unknown layer kind " + kind);
}

LoadedShardId shard_id(const json::Value& value) {
  if (value.is_null()) return std::monostate{};
  if (value.is_string()) return value.string();
  if (value.is_array()) {
    std::vector<std::int64_t> ids;
    for (const auto& id : value.array()) ids.push_back(id.integer());
    return ids;
  }
  return value.integer();
}

bool has(const json::Value& value, std::string_view key) {
  return value.object().find(key) != value.object().end();
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::cerr << "usage: linear_weight_loader_replay <harness output directory>\n";
    return 2;
  }
  try {
    const std::filesystem::path directory = argv[1];
    std::ifstream file(directory / "cases.json");
    std::stringstream text;
    text << file.rdbuf();
    const auto cases = json::parse(text.str());
    TorchCheckpoint tensors(directory);
    std::vector<std::string> failures;
    std::int64_t loads = 0, rejected = 0, compared = 0;
    for (const auto& c : cases.array()) {
      const auto id = std::to_string(c.at("id").integer());
      const auto group = std::to_string(c.at("group").integer());
      const auto& method = c.at("method");
      std::unique_ptr<ProbeConfig> config;
      if (method.at("method").string() == "probe") {
        const auto& block = method.at("weight_block_size").array();
        config = std::make_unique<ProbeConfig>(
            std::array<std::int64_t, 2>{block[0].integer(), block[1].integer()});
      }
      std::unique_ptr<LinearBase> layer;
      std::string construct_error;
      try {
        layer = build(c.at("layer"), method, config.get(),
                      {c.at("tp_rank").integer(), c.at("tp_size").integer()});
      } catch (const std::exception& error) {
        construct_error = error.what();
      }
      if (has(c, "construct_error") != !construct_error.empty()) {
        failures.push_back("case " + id + ": construction " +
                           (construct_error.empty() ? "succeeded, upstream raised " +
                                                          c.at("construct_error").string()
                                                    : "raised: " + construct_error));
        continue;
      }
      if (!layer) continue;
      for (const auto& name : layer->parameter_names()) layer->param(name).data.fill_(-7.0);
      const auto& calls = c.at("calls").array();
      for (std::size_t index = 0; index < calls.size(); ++index) {
        const auto& call = calls[index];
        auto& param = layer->param(call.at("param").string());
        std::string error;
        try {
          ++loads;
          param.weight_loader(param, tensors.load("in." + group + "." + std::to_string(index)),
                              shard_id(call.at("shard_id")));
        } catch (const std::exception& raised) {
          error = raised.what();
        }
        if (!error.empty()) ++rejected;
        if (has(call, "error") != !error.empty())
          failures.push_back("case " + id + " call " + std::to_string(index) + " (" +
                             call.at("param").string() + "): " +
                             (error.empty() ? "loaded, upstream raised " + call.at("error").string()
                                            : "raised: " + error.substr(0, 200)));
      }
      std::vector<std::string> upstream_names;
      for (const auto& name : c.at("params").array()) upstream_names.push_back(name.string());
      std::sort(upstream_names.begin(), upstream_names.end());
      if (upstream_names != layer->parameter_names()) {
        failures.push_back("case " + id + ": parameter names differ");
        continue;
      }
      for (const auto& name : upstream_names) {
        const auto expected = tensors.load("out." + id + "." + name);
        const auto& actual = layer->param(name).data;
        ++compared;
        if (actual.sizes() != expected.sizes() || actual.scalar_type() != expected.scalar_type() ||
            !at::equal(actual.contiguous().view(at::kByte), expected.view(at::kByte)))
          failures.push_back("case " + id + ": " + name + " differs");
      }
    }
    for (const auto& failure : failures) std::cout << "FAIL " << failure << '\n';
    std::cout << cases.array().size() << " cases, " << loads << " loads (" << rejected
              << " rejected), " << compared << " parameters compared, " << failures.size()
              << " failures\n";
    return failures.empty() ? 0 : 1;
  } catch (const std::exception& error) {
    std::cerr << "linear_weight_loader_replay: " << error.what() << '\n';
    return 1;
  }
}
