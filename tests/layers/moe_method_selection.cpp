#include "qvac_grid/layers/quantization/fp8.h"
#include "qvac_grid/layers/quantization/modelopt_quant.h"
#include "qvac_grid/layers/moe/quant_methods.h"
#include "qvac_grid/layers/moe/mxfp4_flashinfer.h"
#include "qvac_grid/layers/moe/mxfp4_humming.h"
#include "qvac_grid/layers/moe/mxfp4_flashinfer_trtllm.h"
#include <iostream>

using namespace qvac_grid;
namespace {
struct Selected { std::string name; };
void routing_contract() {
  TopKConfig c;
  c.top_k = 2; c.scoring_func = "sqrtsoftplus";
  c.sqrtsoftplus_log1p = true; c.routed_scaling_factor = 2.0;
  bool logarithmic = false;
  TopKDeviceOps ops;
  ops.sqrtsoftplus = [&](const at::Tensor& logits, const at::Tensor&, int64_t k, double scale, bool log1p) {
    logarithmic = log1p;
    return std::pair{at::ones({logits.size(0), k}) * scale, at::zeros({logits.size(0), k}, at::kInt)};
  };
  ops.hash = [](const at::Tensor& logits, const at::Tensor&, const at::Tensor&, double) {
    return std::pair{at::ones({logits.size(0), 2}), at::zeros({logits.size(0), 2}, at::kInt)};
  };
  auto hidden = at::zeros({1, 4}), logits = at::zeros({1, 4});
  TopK topk(c, ops);
  if (!at::equal(topk.forward(hidden, logits).topk_weights, at::full({1,2}, 2.0)) || !logarithmic)
    throw std::runtime_error("TopK lost its log1p/scaling binding");
  c.sqrtsoftplus_log1p = false;
  HashTopK hash(c, 4, 3, ops, at::zeros({3,2}, at::kInt));
  if (!at::equal(hash.forward(hidden, logits, at::zeros({1}, at::kLong)).topk_weights, at::full({1,2}, 2.0)))
    throw std::runtime_error("HashTopK lost its scaling binding");
  bool rejected = false;
  try { (void)topk.forward(hidden, logits, 1); }
  catch (const std::invalid_argument&) { rejected = true; }
  if (!rejected) throw std::runtime_error("unsupported routing bound accepted");
}
// Observe the production virtual factory before allocating weights or loading
// any GPU module. No alternative selection implementation lives in the test.
class Probe final : public QuantizationConfig {
 public:
  explicit Probe(const QuantizationConfig& config) : config_(config) {}
  std::string get_name() const override { return config_.get_name(); }
  std::unique_ptr<LinearMethodBase> get_quant_method(const LinearBase&, std::string_view) const override { return {}; }
  std::unique_ptr<FusedMoEMethodBase> get_quant_method(const FusedMoE& layer, std::string_view prefix) const override {
    auto method = config_.get_quant_method(layer, prefix);
    std::string name = "UnquantizedFusedMoEMethod";
    if (dynamic_cast<Fp8MoEMethod*>(method.get())) name = "Fp8MoEMethod";
    else if (dynamic_cast<Mxfp4MarlinMoEMethod*>(method.get())) name = "Mxfp4MarlinMoEMethod";
    else if (dynamic_cast<Mxfp4FlashinferCutlassMoEMethod*>(method.get())) name = "Mxfp4FlashinferCutlassMoEMethod";
    else if (dynamic_cast<Mxfp4HummingMoEMethod*>(method.get())) name = "Mxfp4HummingMoEMethod";
    else if (dynamic_cast<Mxfp4FlashinferTrtllmMoEMethod*>(method.get())) name = "Mxfp4FlashinferTrtllmMoEMethod";
    else if (dynamic_cast<ModelOptNvFp4FusedMoEMethod*>(method.get())) name = "ModelOptNvFp4FusedMoEMethod";
    // The ModelOptNvFp4FusedMoEMethod TRT-LLM branch is a separate native class.
    else if (dynamic_cast<ModelOptNvFp4TrtllmMoEMethod*>(method.get())) name = "ModelOptNvFp4FusedMoEMethod";
    else if (method) throw std::runtime_error("unknown quantization method");
    throw Selected{name};
  }
 private:
  const QuantizationConfig& config_;
};
}
int main() {
  try { routing_contract(); }
  catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
  std::string line;
  while (std::getline(std::cin, line)) {
    try {
      const auto row = json::parse(line);
      const auto capability = row.at("capability").integer();
      if (row.at("kind").string() == "linear") {
        std::cout << resolve_fp4_gemm_backend(row.at("backend").string(), capability) << '\n';
        continue;
      }
      auto quant = get_quantization_config(row.at("quantization").string(), row.at("config"));
      if (auto* fp8 = dynamic_cast<Fp8Config*>(quant.get())) fp8->is_fp4_experts = row.at("fp4_experts").boolean();
      Probe probe(*quant);
      MoeMethodConfig binding;
      binding.runner_backend = row.at("backend").string();
      binding.capability = capability;
      FusedMoE layer({}, &probe, row.at("prefix").string(), binding);
      return 1; // The observer must run before weight allocation.
    } catch (const Selected& selected) { std::cout << selected.name << '\n'; }
    catch (const std::exception& error) { std::cout << "error:" << error.what() << '\n'; }
  }
}
