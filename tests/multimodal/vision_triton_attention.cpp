#include "qvac_grid/layers/attention/vision_attention_backend.h"
#include "qvac_grid/model_loader/torch_checkpoint.h"
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/core/InferenceMode.h>
#include <cmath>
#include <fstream>
#include <iostream>

using namespace qvac_grid;
int main(int argc, char** argv) {
  try {
    if (argc != 3) throw std::invalid_argument("expected FIXTURE MANIFEST");
    c10::InferenceMode mode;
    const c10::cuda::CUDAGuard guard(0);
    const c10::cuda::CUDAStreamGuard stream(c10::cuda::getStreamFromPool());
    const std::filesystem::path manifest(argv[2]), root(argv[1]);
    auto package = std::make_shared<AotKernelPackage>(KernelManifest::from_file(manifest), manifest.parent_path());
    PackageKernels kernels(package, 0);
    std::ifstream file(root / "cases.json");
    auto cases = json::parse(std::string(std::istreambuf_iterator<char>(file), {}));
    for (const auto& c : cases.array()) {
      const at::Device device(at::kCUDA, 0);
      TorchCheckpoint fixture(root / c.at("name").string());
      const auto load = [&](const char* n) {
        auto x = fixture.load(n, device);
        auto out = at::empty_strided(x.sizes(), {3*x.size(1)*x.size(2), x.size(2), 1}, x.options());
        out.copy_(x); return out;
      };
      auto q = load("q"), k = load("k"), v = load("v");
      const auto dim = c.at("dim").integer();
      auto attention = make_vision_attention_backend("triton_attn", kernels, {},
          {.dtype=q.scalar_type(), .heads=q.size(1), .kv_heads=k.size(1), .head_dim=dim, .head_dim_v=dim});
      std::vector<std::int32_t> cu{0};
      for (const auto& length : c.at("lengths").array()) cu.push_back(cu.back()+length.integer());
      const auto metadata = prepare_vision_attention_metadata(cu, device);
      const auto compute = [&] { return attention->forward(q, k, v, metadata, 1.0/std::sqrt(double(dim))); };
      const auto expected = fixture.load("output", device);
      const auto check = [&](const at::Tensor& actual) {
        if (!at::equal(actual, expected)) throw std::runtime_error("triton vision differs from pin: " +
            std::to_string((actual.to(at::kFloat)-expected.to(at::kFloat)).abs().max().item<double>()));
      };
      check(compute());
      at::cuda::CUDAGraph graph;
      graph.capture_begin(); auto captured = compute(); graph.capture_end();
      graph.replay(); check(captured);
      std::cout << "EXACT " << c.at("name").string() << " eager/graph " << expected.numel() << " elements\n";
    }
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
