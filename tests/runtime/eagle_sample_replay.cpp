#include "qvac_grid/speculative/eagle_sample.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/speculative/speculative_aot_ops.h"
#include "qvac_grid/sampling/sampler.h"
#include "qvac_grid/model_loader/torch_checkpoint.h"
#include <c10/cuda/CUDAGuard.h>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
using namespace qvac_grid;
int main(int argc, char** argv) {
  if (argc != 3) return 77;
  try {
    c10::cuda::CUDAGuard guard(0);
    const auto device = at::Device(at::kCUDA, 0);
    const auto root = std::filesystem::path(argv[1]), path = std::filesystem::path(argv[2]);
    auto package = std::make_shared<AotKernelPackage>(KernelManifest::from_file(path / "manifest.json"), path);
    PackageKernels kernels(package, 0);
    SpeculativeAotOps ops(kernels);
    Sampler sampler(kernels, device, 42, SamplingBackend::kFlashInfer);
    TorchCheckpoint tensors(root);
    std::ifstream file(root / "cases.json");
    std::stringstream text; text << file.rdbuf();
    const auto cases = json::parse(text.str());
    std::map<std::int64_t, EagleSampleBuffers> buffers;
    std::size_t checks = 0;
    for (const auto& row : cases.array()) {
      const auto id = row.at("id").string();
      const auto width = row.at("width").integer(), depth = row.at("depth").integer();
      const bool sampled = row.at("sampled").boolean(), chain = row.at("chain").boolean();
      const auto load = [&](const std::string& key) { return tensors.load(id + "." + key); };
      const auto candidates = load("candidates").to(device), logits = load("logits").to(device);
      const auto bs = candidates.size(0);
      auto [it, inserted] = buffers.try_emplace(width);
      if (inserted) it->second = EagleSampleBuffers::allocate(2, width, device);
      const auto temperatures = load("temperatures"), top_ks = load("top_ks"), top_ps = load("top_ps");
      std::vector<ResolvedSamplingParameters> params(bs);
      std::vector<SamplingRow> rows;
      for (std::int64_t i = 0; i < bs; ++i) {
        params[i].temperature = temperatures[i].item<float>();
        params[i].top_k = top_ks[i].item<std::int64_t>();
        params[i].top_p = top_ps[i].item<float>();
        rows.push_back({&params[i], -1, nullptr, static_cast<std::uint64_t>(42 + i),
                        load("seq_lens")[i].item<std::int64_t>()});
      }
      const SamplingBatchInfo sampling(rows, logits.size(1), device, nullptr, true);
      if (sampling.is_all_greedy == sampled) throw std::runtime_error("fixture sampling mode mismatch");
      const EagleSampleInput input{candidates,
          chain ? at::Tensor() : load("retrieve_index").to(device),
          chain ? at::Tensor() : load("next_token").to(device),
          chain ? at::Tensor() : load("next_sibling").to(device), depth};
      int broadcasts = 0;
      const auto result = eagle_sample(input, logits, load("seq_lens").to(device), &sampling, ops,
          &sampler, it->second, &kernels, [&](auto&, auto&, auto&) { ++broadcasts; });
      if (broadcasts != static_cast<int>(sampled)) throw std::runtime_error("wrong acceptance synchronization");
      const auto compare = [&](const at::Tensor& actual, const std::string& key) {
        if (!at::equal(actual.cpu(), load(key))) throw std::runtime_error("eagle_sample differs from T: " + id + "." + key);
        ++checks;
      };
      compare(result.predict.flatten(), "predict");
      compare(result.accept_lens(), "accept_lens");
      compare(result.accept_index, "accept_index");
      if (sampled) {
        const auto probs = sampler.speculative_target_probs(logits, sampling.params, width);
        if (!at::allclose(probs.cpu(), load("probs"), 1e-6, 1e-7))
          throw std::runtime_error("joint top-p/top-k distribution differs from T: " + id);
        ++checks;
      }
    }
    std::cout << cases.array().size() << " eagle_sample cases / " << checks << " T checks pass\n";
  } catch (const std::exception& error) { std::cerr << error.what() << '\n'; return 1; }
}
