#include "qvac_grid/models/dflash/dflash_model.h"
#include "qvac_grid/speculative/dflash_worker_v2.h"
#include "qvac_grid/model_loader/safetensors.h"
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAFunctions.h>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
using namespace qvac_grid;
namespace {
struct Fixture {
  SafetensorsFile file;
  explicit Fixture(const std::filesystem::path& p) : file(p) {}
  at::Tensor get(const std::string& name) const {
    const auto& t = file.tensor(name);
    auto dtype = t.dtype == "BF16" ? at::kBFloat16 : t.dtype == "F32" ? at::kFloat : at::kLong;
    auto host = at::empty(t.shape, at::TensorOptions().dtype(dtype));
    auto data = file.data(name);
    if (data.size() != host.nbytes()) throw std::runtime_error("fixture dtype mismatch");
    std::memcpy(host.data_ptr(), data.data(), data.size());
    return host.to(at::Device(at::kCUDA, 0));
  }
};
void save(const std::filesystem::path& path, const at::Tensor& t) {
  auto cpu = t.cpu().contiguous();
  std::ofstream out(path, std::ios::binary);
  out.write(static_cast<const char*>(cpu.data_ptr()), cpu.nbytes());
  if (!out) throw std::runtime_error("cannot write selector receipt");
}
// Record the random-input boundary without replacing production RNG or math.
struct Observe final : DFlashSelectorHooks {
  DFlash2DraftModel& model;
  mutable at::Tensor uniforms, temperatures, greedy, scores, unary, projected;
  explicit Observe(DFlash2DraftModel& m) : model(m) {}
  std::int64_t selector_top_k() const override { return model.selector_top_k(); }
  auto compute_candidates(const at::Tensor& h) -> std::pair<at::Tensor, at::Tensor> override { return model.compute_candidates(h); }
  at::Tensor build_selector_lattice(const at::Tensor& i, const at::Tensor& u,
      const at::Tensor& h, const at::Tensor& a) const override {
    unary = u;
    projected = at::linear(h.reshape({-1, h.size(-1)}),
        model.weights().parameters.at("candidate_selector.hidden_projection.weight")->data)
        .view({h.size(0), h.size(1), -1});
    return model.build_selector_lattice(i, u, h, a);
  }
  auto sample_selector_path(const at::Tensor& i, const at::Tensor& s, const at::Tensor& u,
      const at::Tensor& t, const at::Tensor& g) const -> std::pair<at::Tensor, at::Tensor> override {
    uniforms = u; temperatures = t; greedy = g; scores = s;
    return model.sample_selector_path(i, s, u, t, g);
  }
};
struct Context final : DFlashModelHooks {
  std::size_t context_layer_count() const override { return 0; }
  const DFlashContextAttention& context_attention(std::size_t) const override { throw std::logic_error("unused"); }
  at::Tensor project_target_hidden(const at::Tensor&) const override { throw std::logic_error("unused"); }
};
}
int main(int argc, char** argv) {
  if (argc != 3) return 2;
  if (!c10::cuda::device_count()) return 77;
  try {
    c10::cuda::CUDAGuard guard(0);
    const at::Device device(at::kCUDA, 0);
    const std::filesystem::path manifest(argv[1]);
    auto package = std::make_shared<AotKernelPackage>(KernelManifest::from_file(manifest), manifest.parent_path());
    PackageKernels kernels(package, 0);
    for (const auto& entry : std::filesystem::directory_iterator(argv[2])) {
      if (!entry.is_directory()) continue;
      std::ifstream f(entry.path() / "config.json"); std::ostringstream text; text << f.rdbuf();
      auto raw = json::parse(text.str()); auto config = DFlashModelConfig::from_json(raw);
      auto block = *config.draft.block_size; const bool enabled = raw.object().at("sampling_enabled").boolean();
      DFlash2DraftModel model(config, LinearOptions{.device = device, .kernels = &kernels});
      ParallelLMHead head(config.vocab_size, config.hidden_size, VocabParallelOptions{.device = device, .kernels = &kernels});
      model.bind_lm_head(head, false);
      Observe observer(model);
      SelectorDraftSampler sampler(observer, block, 8, device, enabled);
      Context context; KVLayerView view; KVLayerRouter router(view, {});
      DFlashWorkerV2 worker(kernels, context, router, device, 0, std::nullopt, 1, block);
      std::array<void*, 6> addresses{sampler.out.data_ptr(), sampler.temperatures.data_ptr(), sampler.greedy_mask.data_ptr(),
          sampler.uniforms.data_ptr(), sampler.candidate_out.data_ptr(), sampler.q_out.data_ptr()};
      for (int version = 0; version < 3; ++version) {
        const auto prefix = entry.path() / std::to_string(version);
        Fixture first(prefix.string() + "-0.safetensors");
        auto hidden = first.get("hidden"), ids = first.get("input_ids");
        const auto bs = hidden.size(0) / block;
        DFlashSelectorSamplingInfo info;
        auto load = [&](int mutation) {
          Fixture current(prefix.string() + "-" + std::to_string(mutation) + ".safetensors");
          hidden.copy_(current.get("hidden")); ids.copy_(current.get("input_ids"));
          auto weight = current.get("head"); head.param("weight").weight_loader(head.param("weight"), weight, {});
          for (auto& [name, p] : model.weights().parameters)
            if (name.starts_with("candidate_selector.")) p->weight_loader(*p, current.get(name), {});
          info.temperatures = current.get("temperatures"); info.top_ks = current.get("top_ks");
          info.is_all_greedy = mutation == 1;
        };
        auto sampling_info = [&](int mutation) -> const DFlashSelectorSamplingInfo* { return mutation == 0 ? nullptr : &info; };
        auto emit = [&](const std::string& name, const at::Tensor& tokens, const at::Tensor& candidates, const at::Tensor& q) {
          auto path = [&](const char* suffix) { return entry.path() / (name + suffix); };
          save(path("-tokens.bin"), tokens); save(path("-uniforms.bin"), observer.uniforms);
          save(path("-temperatures.bin"), observer.temperatures); save(path("-greedy.bin"), observer.greedy);
          save(path("-scores.bin"), observer.scores);
          save(path("-unary.bin"), observer.unary);
          save(path("-projected.bin"), observer.projected.to(at::kFloat));
          if (candidates.defined()) { save(path("-candidates.bin"), candidates); save(path("-q.bin"), q); }
        };
        auto run = [&] { sampler(hidden, ids); };
        auto emit_sampler = [&](int m, const char* mode) {
          observer.uniforms = sampler.uniforms.slice(0, 0, bs);
          observer.temperatures = sampler.temperatures.slice(0, 0, bs);
          observer.greedy = sampler.greedy_mask.slice(0, 0, bs);
          emit(std::to_string(version) + "-" + std::to_string(m) + "-" + mode,
              sampler.out.slice(0, 0, bs * (block - 1)), sampler.candidate_out.slice(0, 0, bs), sampler.q_out.slice(0, 0, bs));
        };
        load(0); sampler.stage_sampling_params(bs, nullptr); run(); emit_sampler(0, "eager");
        C10_CUDA_CHECK(cudaDeviceSynchronize());
        auto stream = c10::cuda::getStreamFromPool(); c10::cuda::CUDAStreamGuard sg(stream);
        run(); at::cuda::CUDAGraph graph; graph.capture_begin(); run(); graph.capture_end();
        const auto captured_scores = observer.scores;
        const auto captured_unary = observer.unary, captured_projected = observer.projected;
        for (int mutation = 0; mutation < 3; ++mutation) {
          load(mutation); sampler.stage_sampling_params(bs, sampling_info(mutation));
          observer.scores = captured_scores;
          observer.unary = captured_unary; observer.projected = captured_projected;
          graph.replay(); emit_sampler(mutation, "graph");
          const auto previous = sampler.uniforms.slice(0, 0, bs).clone();
          graph.replay(); emit_sampler(mutation, "repeat");
          if (at::equal(previous, sampler.uniforms.slice(0, 0, bs))) throw std::runtime_error("graph RNG did not advance");
          auto eager = worker.propose_selector_block(observer, hidden, bs, ids.view({bs, block}).select(1, 0), sampling_info(mutation), enabled);
          if (eager.candidate_ids.defined() != (enabled && mutation == 2)) throw std::runtime_error("eager sparse q lifetime differs");
          emit(std::to_string(version) + "-" + std::to_string(mutation) + "-worker", eager.tokens, eager.candidate_ids, eager.q_rows);
        }
        std::array<void*, 6> now{sampler.out.data_ptr(), sampler.temperatures.data_ptr(), sampler.greedy_mask.data_ptr(),
            sampler.uniforms.data_ptr(), sampler.candidate_out.data_ptr(), sampler.q_out.data_ptr()};
        if (addresses != now) throw std::runtime_error("sampler buffer addresses changed");
      }
    }
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
  return 0;
}
