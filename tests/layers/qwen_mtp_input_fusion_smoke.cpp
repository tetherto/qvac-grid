#include "qvac_grid/kernels/batch_invariant_ops.h"
#include "qvac_grid/model_executor/piecewise_cuda_graph.h"
#include "qvac_grid/models/qwen3_5/qwen3_5_config.h"
#include "qvac_grid/models/qwen3_5/qwen3_5_mtp_model.h"
#include "qvac_grid/models/qwen4_exp/qwen_model_config.h"
#include "qvac_grid/models/qwen4_exp/qwen_decoder_layer.h"
#include "qvac_grid/models/qwen4_exp/qwen_package_kernels.h"
#include "qvac_grid/model_executor/runtime_options.h"

#include <iostream>

using namespace qvac_grid;
struct ProbeDecoder {
  at::Tensor forward(const at::Tensor& input) { return input * 0.5; }
};
class MTPModelProbe final : public Qwen3_5ForCausalLMMTP<ProbeDecoder> {
public:
  using Qwen3_5ForCausalLMMTP<ProbeDecoder>::set_embed_and_head;
  at::Tensor run_ids(const at::Tensor& ids, const at::Tensor& hidden) const {
    return forward(ids, hidden, [](auto& decoder, HiddenStates inputs) {
      return decoder.forward(inputs.front());
    });
  }
  static void check_decoder_lifecycle() {
    struct Probe : Qwen3_5ForCausalLMMTP<ProbeDecoder> {
      using Qwen3_5ForCausalLMMTP<ProbeDecoder>::set_decoder;
      using Qwen3_5ForCausalLMMTP<ProbeDecoder>::decoder;
      using Qwen3_5ForCausalLMMTP<ProbeDecoder>::set_embed_and_head;
    };
    Probe model;
    bool missing = false, null = false, duplicate = false;
    try { (void)model.decoder(); } catch (const std::logic_error&) { missing = true; }
    try { model.set_decoder(nullptr); } catch (const std::invalid_argument&) { null = true; }
    bool missing_head = false, missing_embed = false, null_binding = false;
    try { (void)model.compute_logits({}); }
    catch (const std::logic_error&) { missing_head = true; }
    try { (void)model.forward({}, {}, [](auto&, auto) { return at::Tensor{}; }); }
    catch (const std::logic_error&) { missing_embed = true; }
    try { model.set_embed_and_head({}, {}); }
    catch (const std::invalid_argument&) { null_binding = true; }
    if (!missing_head || !missing_embed || !null_binding)
      throw std::runtime_error("MTP shared target binding validation failed");
    auto owned = std::make_unique<ProbeDecoder>();
    const auto* identity = owned.get();
    model.set_decoder(std::move(owned));
    try { model.set_decoder(std::make_unique<ProbeDecoder>()); }
    catch (const std::logic_error&) { duplicate = true; }
    if (!missing || !null || !duplicate || &model.decoder() != identity)
      throw std::runtime_error("MTP decoder ownership contract failed");
  }
  MTPModelProbe(const at::Device &device,
                std::unique_ptr<Qwen3_5MTPInputFusion> fusion,
                std::unique_ptr<Qwen3_5ModelOutput> output) {
    set_decoder(std::make_unique<ProbeDecoder>());
    add_input_fusion(device, std::move(fusion));
    add_output_layer(std::move(output));
  }
  at::Tensor run(const at::Tensor &embedding, const at::Tensor &hidden) const {
    return forward_model(embedding, hidden, [](auto& decoder, HiddenStates inputs) {
      if (inputs.size() != 1)
        throw std::runtime_error("wrong MTP rank count");
      // A decoder invocation consuming the fused inputs, with an observable
      // result and no captured references to the original model inputs.
      return decoder.forward(inputs.front());
    });
  }
};
int main(int argc, char** argv) {
  if (argc != 4) return 2;
  try {
    MTPModelProbe::check_decoder_lifecycle();
    const bool hc = std::string(argv[3]) == "hc";
    const at::Device device(at::kCUDA, 0);
    const std::filesystem::path manifest(argv[2]);
    auto package = std::make_shared<AotKernelPackage>(
        KernelManifest::from_file(manifest), manifest.parent_path());
    PackageKernels kernels(package, 0);
    if (hc) (void)qwen_package_kernels(0, manifest);
    TorchCheckpoint checkpoint(argv[1]);
    std::int64_t hidden_size, hc_count = 1;
    double eps;
    std::int64_t hc_lowrank = 0;
    if (hc) {
      const auto config = QwenModelConfig::from_model_directory(argv[1]);
      hidden_size = config.hidden_size; hc_count = config.hc_count; eps = config.rms_norm_eps;
      hc_lowrank = config.hc_lowrank;
    } else {
      const auto config = Qwen3_5TextConfig::from_model_directory(argv[1]);
      hidden_size = config.hidden_size; eps = config.rms_norm_eps;
    }
    if (hc) {
      set_deterministic_inference(true);
      Qwen4ExpLayerExtensionMixin extension;
      extension.attention_hyperconnections.push_back(std::make_unique<QwenHyperConnection>(
          checkpoint, "mtp.layers.0.attn_hyper_connection.", device, true,
          hc_count, hidden_size, hc_lowrank, eps, true));
      QwenHyperConnection reference(checkpoint, "mtp.layers.0.attn_hyper_connection.",
          device, true, hc_count, hidden_size, hc_lowrank, eps, true);
      bool missing_input = false, missing_residual = false;
      try { (void)extension.attn_mix({}); }
      catch (const std::invalid_argument&) { missing_input = true; }
      try { (void)extension.attn_combine({at::Tensor{}}, {}); }
      catch (const std::invalid_argument&) { missing_residual = true; }
      if (!missing_input || !missing_residual)
        throw std::runtime_error("decoder HC accepted mismatched ranks");
      int extension_cases = 0;
      for (std::int64_t rows : {1, 4, 8, 33}) {
        auto input = at::randn({rows, hc_count * hidden_size},
            at::TensorOptions().device(device).dtype(at::kBFloat16));
        auto attention = at::randn({rows, hidden_size}, input.options());
        for (bool capture : {false, true}) {
          PiecewiseCudaGraph graph;
          const auto run = [&] {
            const auto call = [&](const auto& in) {
              auto prepared = extension.attn_mix({in[0]});
              auto combined = extension.attn_combine({in[1]}, prepared.mix);
              return PiecewiseCudaGraph::Tensors{prepared.hidden[0], combined[0]};
            };
            return capture ? graph.run({input, attention}, call)
                           : call(PiecewiseCudaGraph::Tensors{input, attention});
          };
          for (int repeat = 0; repeat < 2; ++repeat) {
            input.normal_(); attention.normal_();
            auto actual = run();
            auto mixed = reference.mix(input);
            if (!at::equal(actual[0], mixed.mixed) ||
                !at::equal(actual[1], reference.combine(attention, mixed.residuals)))
              throw std::runtime_error("decoder extension HC eager/replay differs");
            ++extension_cases;
          }
        }
      }
      std::cout << "decoder extension: " << extension_cases << " exact HC cases\n";
    }
    GemmaRmsNorm embedding_norm(checkpoint, "mtp.pre_fc_norm_embedding.weight", eps, kernels, device);
    GemmaRmsNorm hidden_norm(checkpoint, "mtp.pre_fc_norm_hidden.weight", eps, kernels, device);
    const auto fc_embedding = checkpoint.load(hc_count > 1 ? "mtp.fc_embedding.weight" : "mtp.fc.weight", device);
    const auto fc_hidden = hc_count > 1 ? checkpoint.load("mtp.fc_hidden.weight", device) : at::Tensor{};
    std::unique_ptr<GemmaRmsNorm> reference_norm;
    std::unique_ptr<QwenHyperConnection> reference_mixer;
    if (hc) reference_mixer = std::make_unique<QwenHyperConnection>(
        checkpoint, "mtp.hyper_connection_mixer.", device, false,
        hc_count, hidden_size, hc_lowrank, eps, true);
    else reference_norm = std::make_unique<GemmaRmsNorm>(
        checkpoint, "mtp.norm.weight", eps, kernels, device);
    int cases = 0, output_cases = 0, binding_cases = 0;
    for (bool deterministic : {false, true}) {
      set_deterministic_inference(deterministic);
      const auto* gemm = deterministic ? &kernels : nullptr;
      ModelWeights weights;
      if (hc) weights.name_mapper = [](std::string name) {
        return qwen3_5_parameter_name(std::move(name), true);
      };
      std::unique_ptr<Qwen3_5MTPInputFusion> fusion;
      if (hc) fusion = std::make_unique<Qwen4ExpMTPInputFusion>(
          checkpoint, hidden_size, hc_count, eps, kernels, device, gemm, &weights);
      else {
        fusion = std::make_unique<Qwen3_5MTPInputFusion>(weights, hidden_size, eps, kernels, device);
        for (auto& [name, parameter] : weights.parameters)
          parameter->data.copy_(checkpoint.load(name, device));
      }
      std::unique_ptr<Qwen3_5ModelOutput> output;
      if (hc) output = std::make_unique<Qwen4ExpModelOutput>(
          checkpoint, "mtp", device, hc_count, hidden_size, hc_lowrank, eps, &weights);
      else {
        output = std::make_unique<Qwen3_5ModelOutput>(
            weights, "mtp", hidden_size, eps, kernels, device);
        for (auto& [name, parameter] : weights.parameters)
          parameter->data.copy_(checkpoint.load(name, device));
      }
      if (hc) qwen3_5_load_weights(weights, [&](auto&& visit) {
        for (const auto& name : checkpoint.tensor_names())
          if (name.starts_with("mtp.") && !name.starts_with("mtp.layers."))
            visit(name, [&] { return checkpoint.view(name); });
      }, true);
      MTPModelProbe model(device, std::move(fusion), std::move(output));
      for (std::int64_t rows : {1, 4, 8, 33}) {
        const auto options = at::TensorOptions().device(device).dtype(at::kBFloat16);
        auto embedding = at::randn({rows, hidden_size}, options);
        auto hidden = at::randn({rows, hc_count * hidden_size}, options);
        const auto reference = [&] {
          if (hc_count == 1)
            return batch_invariant::linear(at::cat({embedding_norm.forward(embedding),
                hidden_norm.forward(hidden)}, -1), fc_embedding, gemm);
          auto e = batch_invariant::linear(embedding_norm.forward(embedding), fc_embedding, gemm);
          auto h = batch_invariant::linear(hidden_norm.forward(hidden).view({rows, hc_count, hidden_size}),
                                           fc_hidden, gemm);
          return (e.unsqueeze(1) + h).view_as(hidden);
        };
        if (!at::equal(model.run(embedding, hidden), reference() * 0.5))
          throw std::runtime_error("MTP input fusion differs from pre-refactor path");
        PiecewiseCudaGraph graph;
        const auto run = [&] {
          return graph.run({embedding, hidden}, [&](const auto &inputs) {
            return PiecewiseCudaGraph::Tensors{model.run(inputs[0], inputs[1])};
          })[0];
        };
        (void)run();
        embedding.normal_(); hidden.normal_();
        if (!at::equal(run(), reference() * 0.5))
          throw std::runtime_error("MTP input fusion graph replay differs");
        cases += 2;
        // Target storage stays shared: edits after binding must be visible
        // in eager execution and replay, including reordered/repeated rows.
        auto target_embedding = at::randn({17, hidden_size}, options);
        auto target_head = at::randn({7, hidden_size}, options);
        model.set_embed_and_head(
            [&](const auto& ids) { return at::embedding(target_embedding, ids); },
            [&](const auto& h, const auto& indices) {
              const auto selected = indices.defined() ? h.index_select(0, indices) : h;
              return at::linear(selected, target_head).to(at::kFloat);
            });
        const auto ids = at::arange(rows, options.dtype(at::kLong)).remainder(17);
        const auto indices = at::tensor({rows - 1, std::int64_t{0}, rows - 1},
                                        options.dtype(at::kLong));
        const auto bound_forward = [&](const auto& input) {
          return PiecewiseCudaGraph::Tensors{
              model.run_ids(ids, input[0]), model.compute_logits(input[1]),
              model.compute_logits(input[1], indices)};
        };
        const auto check_bound = [&](const auto& actual) {
          if (!at::equal(actual[0], model.run(at::embedding(target_embedding, ids), hidden)) ||
              !at::equal(actual[1], at::linear(embedding, target_head).to(at::kFloat)) ||
              !at::equal(actual[2], at::linear(embedding.index_select(0, indices),
                                              target_head).to(at::kFloat)))
            throw std::runtime_error("MTP target embedding/head sharing differs");
        };
        check_bound(bound_forward(PiecewiseCudaGraph::Tensors{hidden, embedding}));
        PiecewiseCudaGraph binding_graph;
        (void)binding_graph.run({hidden, embedding}, bound_forward);
        target_embedding.normal_(); target_head.normal_();
        hidden.normal_(); embedding.normal_();
        check_bound(binding_graph.run({hidden, embedding}, bound_forward));
        binding_cases += 2;
        // Final normalization / HC mixing, captured-state preservation and row
        // selection are checked independently from the input-fusion reference.
        // The default small-row HC mixer uses atomic accumulation. Exact
        // output/replay checks must select its supported deterministic mode.
        if (hc) set_deterministic_inference(true);
        for (bool selected : {false, true}) {
          const auto selection = selected
              ? at::tensor({rows - 1, std::int64_t{0}},
                           at::TensorOptions().dtype(at::kLong).device(device))
              : at::Tensor{};
          auto residual = hc ? at::Tensor{} : at::randn_like(hidden);
          const auto expected_output = [&] {
            auto h = hidden.clone();
            at::Tensor logits;
            if (hc) logits = reference_mixer->mix(h).mixed;
            else {
              auto r = residual.clone();
              reference_norm->forward_residual(h, r);
              logits = h;
            }
            if (selected) {
              logits = logits.index_select(0, selection);
              h = h.index_select(0, selection);
            }
            return QwenModelOutput{logits, h};
          };
          const auto check_output = [&](const auto& actual) {
            const auto expected = expected_output();
            if (!at::equal(actual[0], expected.logits_hidden) ||
                !at::equal(actual[1], expected.hidden))
              throw std::runtime_error("MTP model output or selected hidden states differ");
          };
          const auto output_forward = [&](const auto& inputs) {
            auto result = model.forward_output(inputs[0].clone(),
                hc ? at::Tensor{} : inputs[1].clone(), selection);
            return PiecewiseCudaGraph::Tensors{result.logits_hidden, result.hidden};
          };
          auto inputs = [&] {
            return hc ? PiecewiseCudaGraph::Tensors{hidden}
                      : PiecewiseCudaGraph::Tensors{hidden, residual};
          };
          check_output(output_forward(inputs()));
          PiecewiseCudaGraph output_graph;
          (void)output_graph.run(inputs(), output_forward);
          hidden.normal_();
          if (residual.defined()) residual.normal_();
          check_output(output_graph.run(inputs(), output_forward));
          output_cases += 2;
        }
        set_deterministic_inference(deterministic);
      }
    }
    std::cout << "MTP model forward: " << cases
              << " exact input and " << output_cases
              << " exact output and " << binding_cases
              << " exact target-binding eager/replay comparisons\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n'; return 1;
  }
}
