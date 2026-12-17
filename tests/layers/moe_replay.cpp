#include "qvac_grid/utils/json.h"
#include "qvac_grid/layers/moe/fused_moe.h"
#include "qvac_grid/model_loader/torch_checkpoint.h"
#include <ATen/Parallel.h>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
using namespace qvac_grid;
namespace {
void require(bool ok, const std::string &msg) {
  if (!ok)
    throw std::runtime_error(msg);
}
void same(const at::Tensor &a, const at::Tensor &b, const std::string &name) {
  require(a.sizes() == b.sizes() && a.scalar_type() == b.scalar_type() &&
              (!a.numel() ||
               std::memcmp(a.contiguous().const_data_ptr(),
                           b.contiguous().const_data_ptr(), a.nbytes()) == 0),
          name);
}
void contracts() {
  for (const std::string backend :
       {"triton", "marlin", "flashinfer_cutlass", "deep_gemm",
        "flashinfer_mxfp4", "unknown"}) {
    bool rejected = false;
    try {
      MoeRunner r(backend, {});
    } catch (const std::invalid_argument &e) {
      rejected = std::string(e.what()).find(backend) != std::string::npos;
    }
    require(rejected, "missing runner must refuse " + backend);
  }
  {
    TopKConfig c;
    c.top_k = 2;
    auto mapping = at::tensor({0, 1, 2, 3}, at::kInt).reshape({2, 2});
    auto logits = at::ones({1, 4});
    auto hidden = at::ones({1, 3});
    auto tokens = at::zeros({1}, at::kLong);
    int calls = 0;
    HashTopK router(c, 4, 2,
        [&](const at::Tensor& h, const at::Tensor& r, const at::Tensor& ids,
            const at::Tensor& map, const TopKConfig& config, std::optional<int64_t> live) {
          require(h.is_same(hidden) && r.is_same(logits) && ids.is_same(tokens) &&
                  map.is_same(mapping) && config.top_k == 2 && live == 1,
                  "HashTopK device adapter arguments and checkpoint aliases");
          ++calls;
          return StandardTopKOutput{at::ones({1, 2}), map.narrow(0, 0, 1), r};
        }, mapping);
    auto out = router.forward(hidden, logits, tokens, 1);
    require(calls == 1 && out.router_logits.is_same(logits), "HashTopK adapter dispatch");
    bool rejected = false;
    try { router.forward(hidden, logits, at::zeros({2}, at::kLong)); }
    catch (const std::invalid_argument&) { rejected = true; }
    require(rejected && calls == 1, "HashTopK rejects invalid input before device dispatch");
    rejected = false;
    try { HashTopK invalid(c, 4, 2, HashTopKKernel{}, at::zeros({2, 3}, at::kInt)); }
    catch (const std::invalid_argument&) { rejected = true; }
    require(rejected, "HashTopK rejects wrong checkpoint mapping shape");
  }
  struct Quant : MoeQuantInfo {
  } quant;
  MoeRunnerFunctions f;
  int called = 0;
  f.fused = [&](const StandardDispatchOutput &d, const MoeQuantInfo &,
                const MoeRunnerConfig &) {
    ++called;
    return StandardCombineInput{d.hidden_states};
  };
  MoeRunner r("marlin", {}, f);
  auto x = at::ones({2, 3});
  require(r.run({x, {}}, quant).hidden_states.is_same(x) && called == 1,
          "fused dispatch aliases input");
  struct Input : RunnerInput {
    at::Tensor x;
  };
  struct Output : RunnerOutput {
    at::Tensor x;
  };
  struct Core : MoeRunnerCore {
    std::string runner_backend() const override { return "triton"; }
    std::unique_ptr<RunnerOutput> run(const RunnerInput &i,
                                      const MoeQuantInfo &) override {
      auto o = std::make_unique<Output>();
      o->x = dynamic_cast<const Input &>(i).x;
      return o;
    }
  };
  std::string order;
  f.fused = {};
  f.pre_permute = [&](const StandardDispatchOutput &d, const MoeQuantInfo &,
                      const MoeRunnerConfig &) {
    order += "pre";
    auto i = std::make_unique<Input>();
    i->x = d.hidden_states;
    return i;
  };
  f.post_permute = [&](const RunnerOutput &o, const MoeQuantInfo &,
                       const MoeRunnerConfig &) {
    order += "post";
    return StandardCombineInput{dynamic_cast<const Output &>(o).x};
  };
  MoeRunner core("triton", {}, f, std::make_unique<Core>());
  require(core.run({x, {}}, quant).hidden_states.is_same(x) &&
              order == "prepost",
          "core dispatch contract");
  struct Method : FusedMoEMethodBase {
    std::string &events;
    explicit Method(std::string &e) : events(e) {}
    void create_weights(FusedMoE &) override { events += "weights "; }
    void process_weights_after_loading(FusedMoE &) override {
      events += "loaded ";
    }
    void create_moe_runner(FusedMoE &, const MoeRunnerConfig &) override {
      events += "runner ";
    }
    StandardCombineInput apply(FusedMoE &,
                               const StandardDispatchOutput &d) override {
      events += "apply ";
      return {d.hidden_states};
    }
  };
  MoeRunnerConfig cfg;
  cfg.num_experts = 4;
  cfg.num_local_experts = 4;
  cfg.hidden_size = 3;
  cfg.intermediate_size_per_partition = 8;
  cfg.top_k = 2;
  std::string events;
  FusedMoE layer(cfg, std::make_unique<Method>(events));
  StandardTopKOutput t{at::ones({2, 2}), at::zeros({2, 2}, at::kInt), {}};
  bool refused = false;
  try {
    layer.forward(x, t);
  } catch (const std::logic_error &) {
    refused = true;
  }
  require(refused, "weights lifecycle refusal");
  layer.process_weights_after_loading();
  require(layer.forward(x, t).is_same(x) &&
              events == "weights runner loaded apply ",
          "FusedMoE lifecycle");
  // Standard EP dispatch must preserve global IDs for fused backends and
  // remap foreign experts to -1 without touching weights or input storage.
  StandardDispatcher dispatcher;
  dispatcher.set_local_expert_mapping(at::tensor({-1, -1, 0, 1}, at::kInt));
  StandardTopKOutput global{at::ones({2, 2}),
      at::tensor({0, 2, 3, 1}, at::kInt).reshape({2, 2}), {}};
  auto dispatched = dispatcher.dispatch(x, global);
  same(std::get<StandardTopKOutput>(dispatched.topk_output).topk_ids,
       at::tensor({-1, 0, 1, -1}, at::kInt).reshape({2, 2}), "EP mapping");
  // Mapping to local experts keeps the -1 drop sentinel (MLP-sync padding
  // rows) instead of indexing the mapping with it.
  StandardTopKOutput dropped{at::ones({2, 2}),
      at::tensor({-1, 3, 2, -1}, at::kInt).reshape({2, 2}), {}};
  same(std::get<StandardTopKOutput>(dispatcher.dispatch(x, dropped).topk_output).topk_ids,
       at::tensor({-1, 1, 0, -1}, at::kInt).reshape({2, 2}), "EP mapping keeps -1");
  require(dispatched.global_topk_ids.is_same(global.topk_ids) &&
          std::get<StandardTopKOutput>(dispatched.topk_output).topk_weights.is_same(global.topk_weights) &&
          dispatched.hidden_states.is_same(x), "EP aliases");
  cfg.num_local_experts = 2;
  FusedMoE ep_layer(cfg, std::make_unique<Method>(events), dispatcher.local_expert_mapping());
  ep_layer.process_weights_after_loading();
  require(ep_layer.forward(x, global).is_same(x), "EP layer dispatch");
  // The TRT-LLM default carries logits through TopK and standard
  // dispatch without running a standalone router or fabricating expert IDs.
  TopKConfig bypass_config;
  bypass_config.top_k = 2;
  bypass_config.output_format = TopKOutputFormat::Bypassed;
  bypass_config.correction_bias = at::zeros({4});
  int routing_calls = 0;
  TopK bypass_router(bypass_config,
      [&](const at::Tensor&, const at::Tensor&, const TopKConfig&, std::optional<int64_t>) {
        ++routing_calls;
        return t;
      });
  auto logits = at::ones({2, 4});
  auto bypass_output = bypass_router.forward_output(x, logits, 1);
  const auto& bypassed = std::get<BypassedTopKOutput>(bypass_output);
  require(!routing_calls && bypassed.hidden_states.is_same(x) &&
      bypassed.router_logits.is_same(logits) && bypassed.num_token_non_padded == 1 &&
      bypassed.topk_config.correction_bias.is_same(bypass_config.correction_bias),
      "bypassed TopK aliases and live count");
  const auto bypass_dispatch = StandardDispatcher{}.dispatch(x, bypass_output);
  require(!bypass_dispatch.global_topk_ids.defined() &&
      std::get<BypassedTopKOutput>(bypass_dispatch.topk_output).router_logits.is_same(logits),
      "standard dispatcher preserves bypassed payload");
  // The fused router selects over every expert; the kernel maps the rank's
  // block itself, so an expert mapping leaves the payload alone too.
  const auto bypass_ep = dispatcher.dispatch(x, bypass_output);
  require(!bypass_ep.global_topk_ids.defined() &&
      std::get<BypassedTopKOutput>(bypass_ep.topk_output).router_logits.is_same(logits),
      "expert-parallel dispatcher preserves bypassed payload");
  refused = false;
  try { layer.forward(x, bypass_output); }
  catch (const std::invalid_argument&) { refused = true; }
  require(refused, "standard quant method refuses bypassed routing");
  struct BypassedMethod : Method {
    using Method::Method;
    TopKOutputFormat topk_output_format() const override { return TopKOutputFormat::Bypassed; }
    StandardCombineInput apply(FusedMoE&, const StandardDispatchOutput& d) override {
      const auto& b = std::get<BypassedTopKOutput>(d.topk_output);
      require(b.hidden_states.is_same(d.hidden_states) && !d.global_topk_ids.defined(),
          "bypassed method sees original payload");
      return {d.hidden_states};
    }
  };
  cfg.num_local_experts = 4;
  FusedMoE bypass_layer(cfg, std::make_unique<BypassedMethod>(events));
  bypass_layer.process_weights_after_loading();
  require(bypass_layer.forward(x, bypass_output).is_same(x), "bypassed FusedMoE dispatch");
  auto invalid_bypass = bypassed;
  invalid_bypass.topk_config.top_k = 3;
  refused = false;
  try { bypass_layer.forward(x, invalid_bypass); }
  catch (const std::invalid_argument&) { refused = true; }
  require(refused, "bypassed FusedMoE validates routing geometry");
  // forward_deferred_finalize: only methods that return the do_finalize=False
  // triple accept it; the layer marks the dispatch and returns the triple.
  refused = false;
  try { bypass_layer.forward_deferred_finalize(x, bypass_output); }
  catch (const std::invalid_argument&) { refused = true; }
  require(refused && !bypass_layer.supports_deferred_finalize(),
      "deferred finalize refused by non-supporting method");
  struct DeferredMethod : BypassedMethod {
    using BypassedMethod::BypassedMethod;
    bool supports_deferred_finalize() const override { return true; }
    StandardCombineInput apply(FusedMoE&, const StandardDispatchOutput& d) override {
      require(d.defer_finalize, "deferred dispatch flag");
      return {{}, DeferredFinalizeOutput{d.hidden_states, at::ones({2, 2}),
          at::zeros({4}, at::kInt), 2}};
    }
    at::Tensor finalize_deferred(const DeferredFinalizeOutput& o, const at::Tensor& shared) override {
      return o.gemm2_out + shared;
    }
  };
  FusedMoE deferred_layer(cfg, std::make_unique<DeferredMethod>(events));
  deferred_layer.process_weights_after_loading();
  const auto triple = deferred_layer.forward_deferred_finalize(x, bypass_output);
  require(triple.gemm2_out.is_same(x) && triple.top_k == 2 &&
      deferred_layer.finalize_deferred(triple, x).equal(x + x), "deferred finalize triple");
  refused = false;
  try { deferred_layer.forward_deferred_finalize(x, t); }
  catch (const std::invalid_argument&) { refused = true; }
  require(refused, "deferred finalize requires bypassed routing");
  TopKConfig v;
  v.top_k = 2;
  v.scoring_func = "sqrtsoftplus";
  v.sqrtsoftplus_log1p = true;
  auto extreme = at::tensor({-100.f, -90.f, 21.f, 80.f}).reshape({1, 4});
  auto actual = TopK(v).forward(at::zeros({1, 3}), extreme);
  auto expected =
      at::tensor({std::sqrt(80.f), std::sqrt(21.f)}).reshape({1, 2});
  expected = expected / expected.sum(-1, true);
  same(actual.topk_weights, expected, "V4.1 log1p threshold");
  v.renormalize = false;
  auto negative = at::tensor({-90.f, -80.f, -70.f}).reshape({1, 3});
  auto small = TopK(v).forward(at::zeros({1, 3}), negative);
  require(small.topk_weights.min().item<float>() > 0,
          "log1p preserves small scores");
  auto nan = at::tensor({std::numeric_limits<float>::quiet_NaN(), 1.f, 2.f})
                 .reshape({1, 3});
  require(TopK(v).forward(at::zeros({1, 3}), nan).topk_ids[0][0].item<int>() ==
              0,
          "V4.1 NaNs rank first");
  bool device_refused = false;
  try {
    TopK(v).forward(at::empty({1, 3}, at::TensorOptions().device(at::kMeta)),
                    at::empty({1, 3}, at::TensorOptions().device(at::kMeta)));
  } catch (const std::invalid_argument &e) {
    device_refused = std::string(e.what()).find("kernel") != std::string::npos;
  }
  require(device_refused, "no device fallback");
  for (int mode = 0; mode < 3; ++mode) {
    auto invalid = v;
    if (mode == 0)
      invalid.top_k = 0;
    if (mode == 1)
      invalid.scoring_func = "unknown";
    if (mode == 2)
      invalid.shared_experts.use_waterfill = true;
    bool rejected = false;
    try {
      TopK router(invalid);
    } catch (const std::invalid_argument &) {
      rejected = true;
    }
    require(rejected, "unsupported routing configuration");
  }
}
} // namespace
int main(int argc, char **argv) {
  if (argc != 2)
    return 2;
  try {
    at::set_num_threads(1);
    contracts();
    if (std::string(argv[1]) == "--contracts") {
      std::cout
          << "MoE runner, layer, routing edge and refusal contracts passed\n";
      return 0;
    }
    std::filesystem::path dir(argv[1]);
    std::ifstream file(dir / "cases.json");
    std::stringstream text;
    text << file.rdbuf();
    auto cases = json::parse(text.str());
    TorchCheckpoint tensors(dir);
    int count = 0;
    for (const auto &c : cases.array()) {
      auto id = c.at("id").string();
      auto kind = c.at("kind").string();
      const auto &k = c.at("kwargs");
      TopKConfig cfg;
      cfg.top_k = k.at("topk").integer();
      if (k.object().contains("scoring_func"))
        cfg.scoring_func = k.at("scoring_func").string();
      else if (kind == "biased")
        cfg.scoring_func = "sigmoid";
      if (k.object().contains("renormalize"))
        cfg.renormalize = k.at("renormalize").boolean();
      if (k.object().contains("num_fused_shared_experts"))
        cfg.shared_experts.num_fused_shared_experts =
            k.at("num_fused_shared_experts").integer();
      if (k.object().contains("routed_scaling_factor"))
        cfg.routed_scaling_factor = k.at("routed_scaling_factor").number();
      if (k.object().contains("apply_routed_scaling_factor_on_output"))
        cfg.apply_routed_scaling_factor_on_output =
            k.at("apply_routed_scaling_factor_on_output").boolean();
      cfg.use_grouped_topk = kind == "group" || kind == "biased";
      if (cfg.use_grouped_topk) {
        cfg.num_expert_group = k.at("num_expert_group").integer();
        cfg.topk_group = k.at("topk_group").integer();
      }
      if (c.at("bias").boolean())
        cfg.correction_bias = tensors.load(id + ".bias");
      std::optional<int64_t> live;
      if (!c.at("live").is_null())
        live = c.at("live").integer();
      auto logits = tensors.load(id + ".logits"),
           hidden = at::zeros({logits.size(0), 3});
      StandardTopKOutput out;
      if (kind == "hash") {
        HashTopK router(cfg, logits.size(1), 31);
        if (c.at("default_map").boolean())
          same(router.tid2eid, tensors.load(id + ".map"),
               "default hash map " + id);
        router.tid2eid = tensors.load(id + ".map");
        out = router.forward(hidden, logits, tensors.load(id + ".tokens"),
                                 live);
      } else
        out = TopK(cfg).forward(hidden, logits, live);
      same(out.topk_weights, tensors.load(id + ".weights"),
           "weights case " + id);
      same(out.topk_ids, tensors.load(id + ".ids"), "ids case " + id);
      require(out.router_logits.is_same(logits), "router logits alias");
      ++count;
    }
    std::cout << count
              << " byte-identical upstream routing cases; runner and layer "
                 "contracts passed\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
