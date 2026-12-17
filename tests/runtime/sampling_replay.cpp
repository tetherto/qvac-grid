#include "qvac_grid/sampling/argmax.h"
#include "qvac_grid/sampling/renorm.h"
#include "qvac_grid/speculative/row_argmax.h"
#include "qvac_grid/model_loader/torch_checkpoint.h"
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAGuard.h>
#include <fstream>
#include <iostream>
#include <sstream>

using namespace qvac_grid;
int main(int argc, char** argv) {
  if (argc != 3) return 77;
  try {
    auto pkg = std::make_shared<AotKernelPackage>(KernelManifest::from_file(argv[2]),
        std::filesystem::path(argv[2]).parent_path());
    PackageKernels kernels(pkg, 0);
    if (!has_sampling_argmax(kernels)) throw std::runtime_error("target argmax package missing");
    TorchCheckpoint fixture(argv[1]);
    c10::cuda::CUDAStreamGuard stream(c10::cuda::getStreamFromPool());
    std::ifstream file(std::filesystem::path(argv[1]) / "cases.json");
    std::ostringstream text; text << file.rdbuf();
    const auto cases = json::parse(text.str());
    int checks = 0, failures = 0;
    for (const auto& c : cases.array()) {
      const auto name = c.at("name").string();
      const auto kind = c.at("kind").string();
      auto storage = fixture.view(name + ".0.x").cuda();
      auto x = storage.slice(1, c.at("offset").integer(),
          c.at("offset").integer() + c.at("cols").integer() * c.at("stride").integer(),
          c.at("stride").integer());
      at::Tensor ks, ps;
      const bool deterministic = sampling_renorm_deterministic(
          c.at("tp_size").integer(), c.at("deterministic").boolean());
      if (kind != "argmax") {
        ks = fixture.view(name + ".ks").cuda();
        ps = fixture.view(name + ".ps").cuda();
      }
      auto run = [&]() {
        if (kind == "argmax") return sampling_argmax(kernels, x);
        if (kind == "top_k") return sampling_top_k_renorm(kernels, x, ks, deterministic);
        if (kind == "top_p") return sampling_top_p_renorm(kernels, x, ps, deterministic);
        return sampling_top_k_renorm(kernels,
            sampling_top_p_renorm(kernels, x, ps, deterministic), ks, deterministic);
      };
      auto check = [&](const at::Tensor& out, int i) {
        auto actual = out.cpu();
        auto expected = fixture.view(name + "." + std::to_string(i) + ".expected");
        bool ok = at::equal(actual, expected);
        if (kind != "argmax" && !deterministic) {
          const auto prefix = name + "." + std::to_string(i);
          const auto lower = fixture.view(prefix + ".lower");
          const auto upper = fixture.view(prefix + ".upper");
          const auto spread = fixture.view(prefix + ".spread");
          // Reference same-input repeat envelope, plus float roundoff.
          ok = actual.ge(lower - 1e-7).all().item<bool>() &&
               actual.le(upper + 1e-7).all().item<bool>() &&
               (actual - expected).abs().sum(1).le(spread + 1e-6).all().item<bool>();
        }
        if (!ok) {
          std::cerr << name << " kind=" << kind << " deterministic=" << deterministic
                    << " support differences=" << actual.ne(0).ne(expected.ne(0)).sum().item<std::int64_t>()
                    << " unequal=" << actual.ne(expected).sum().item<std::int64_t>()
                    << " max error=" << (actual - expected).abs().max().item<double>() << '\n';
          if (kind != "argmax")
            std::cerr << "max row-L1 " << (actual - expected).abs().sum(1).max().item<double>() << '\n';
          std::cerr << name << ": target sampling mismatch iteration " << i << '\n';
          ++failures;
        }
        ++checks;
      };
      auto out = run(); check(out, 0);
      if (kind == "argmax") {
        if (!at::equal(speculative_row_argmax(kernels, x), out))
          throw std::runtime_error("speculative argmax differs from sampling.argmax");
      }
      at::cuda::CUDAGraph graph;
      graph.capture_begin(); out = run(); graph.capture_end();
      for (int i = 1; i < 3; ++i) {
        storage.copy_(fixture.view(name + "." + std::to_string(i) + ".x"));
        graph.replay(); check(out, i);
      }
    }
    std::cout << checks << " T sampling tensor/graph comparisons, " << failures << " failures\n";
    if (failures) return 1;
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
