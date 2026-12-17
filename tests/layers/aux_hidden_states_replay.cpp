#include "qvac_grid/layers/aux_hidden_states.h"
#include "qvac_grid/layers/logits_processor.h"
#include "qvac_grid/model_loader/torch_checkpoint.h"
#include "qvac_grid/utils/json.h"
#include <ATen/Parallel.h>
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/core/InferenceMode.h>
#include <fstream>
#include <iostream>
#include <sstream>

using namespace qvac_grid;
int main(int argc, char** argv) {
  if (argc != 3) return 2;
  try {
    at::set_num_threads(1);
    c10::InferenceMode inference;
    const at::Device device(argv[2]);
    std::optional<c10::cuda::CUDAStreamGuard> guard;
    if (device.is_cuda()) guard.emplace(c10::cuda::getStreamFromPool(false, device.index()));
    TorchCheckpoint fixture(argv[1]);
    std::ifstream input(std::filesystem::path(argv[1]) / "cases.json");
    std::stringstream text; text << input.rdbuf();
    auto cases = json::parse(text.str());
    std::size_t checks = 0;
    for (const auto& c : cases.array()) {
      const auto id = c.at("id").string();
      const auto n = c.at("n").integer(), rows = c.at("rows").integer();
      const bool packed = c.at("packed").boolean(), supplied = c.at("supplied").boolean();
      auto original = fixture.load(id + ".input", device);
      auto source = original.clone();
      auto final = fixture.load(id + ".0.final", device);
      auto external = supplied ? at::empty({rows, n * 8}, source.options()) : at::Tensor{};
      AuxHiddenStates captures;
      at::Tensor result;
      LogitsProcessorOutput output, disabled;
      LogitsProcessor processor({8});
      auto run = [&] {
        // Reinitialize mutable input on replay; the producer's later writes
        // must never alter snapshots of borrowed views.
        auto work = source.clone();
        AuxHiddenStateList list;
        AuxHiddenStatePacker packer(n, external);
        for (std::int64_t k = 0; k < n; ++k) {
          auto value = work.slice(1, 0, 16, 2);
          if (k % 2) value = value + k;
          if (packed) packer.capture(value, k % 2);
          else list.capture(value, k % 2);
          work.add_(2);
        }
        captures = packed ? AuxHiddenStates{packer.finalize()} : AuxHiddenStates{list.values};
        result = pack_aux_hidden_states(captures);
        if (packed && supplied && !result.is_same(external))
          throw std::runtime_error("packer replaced supplied storage");
        if (!packed && n == 1 && !result.is_same(list.values.front()))
          throw std::runtime_error("singleton pack allocated storage");
        LogitsMetadata metadata;
        metadata.forward_mode = ForwardMode::DECODE;
        metadata.capture_hidden_mode = CaptureHiddenMode::FULL;
        LogitsProcessor::LMHeads heads{[](const at::Tensor& x) { return x; }};
        output = processor.forward(final, metadata, heads, {}, captures);
        metadata.capture_hidden_mode = CaptureHiddenMode::NULL_MODE;
        disabled = processor.forward(final, metadata, heads, {}, captures);
      };
      auto check = [&](int change) {
        auto compare = [&](const at::Tensor& actual, const std::string& suffix) {
          const auto expected = fixture.load(id + "." + std::to_string(change) + suffix, device);
          if (!at::equal(actual, expected) || actual.scalar_type() != expected.scalar_type())
            throw std::runtime_error("aux fixture " + id + " differs: " + suffix);
          ++checks;
        };
        compare(result, ".capture"); compare(output.hidden_states, ".stored");
        TORCH_CHECK(at::equal(output.next_token_logits, final.to(at::kFloat)), "head consumed auxiliary states");
        TORCH_CHECK(at::equal(disabled.next_token_logits, output.next_token_logits), "capture changed logits");
        TORCH_CHECK(!disabled.hidden_states.defined(), "disabled capture returned hidden");
        ++checks;
      };
      run(); check(0);
      if (device.is_cuda()) {
        at::cuda::CUDAGraph graph;
        graph.capture_begin(); run(); graph.capture_end();
        for (int change : {1, 0}) {
          source.copy_(original + change);
          final.copy_(fixture.load(id + "." + std::to_string(change) + ".final", device));
          graph.replay(); check(change);
        }
      } else {
        source.copy_(original + 1);
        final.copy_(fixture.load(id + ".1.final", device));
        run(); check(1);
      }
    }
    int rejects = 0;
    for (const auto& name : {"empty", "partial", "shape", "dtype", "excess", "empty_list"}) {
      try {
        const std::string kind(name);
        auto x = at::ones({2, 8}, at::TensorOptions().device(device));
        auto out = kind == "shape" ? at::empty({2, 15}, x.options()) :
            kind == "dtype" ? at::empty({2, 16}, x.options().dtype(at::kBFloat16)) : at::Tensor{};
        AuxHiddenStatePacker packer(kind == "empty" ? 0 : 2, out);
        if (kind == "empty_list") (void)pack_aux_hidden_states(std::vector<at::Tensor>{});
        if (kind != "empty") packer.append(x);
        if (kind == "excess") packer.extend({x, x});
        (void)packer.finalize();
      } catch (const std::exception&) { ++rejects; }
    }
    TORCH_CHECK(rejects == 6, "aux rejection mismatch");
    std::cout << "PASS " << cases.array().size() << " capture fixtures, " << checks
              << " comparisons, " << rejects << " rejects\n";
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
