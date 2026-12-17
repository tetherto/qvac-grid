#include "qvac_grid/layers/attention/vision_flash4_attention.h"
#include "qvac_grid/model_loader/torch_checkpoint.h"

#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/core/InferenceMode.h>

#include <algorithm>
#include <fstream>
#include <iostream>

using namespace qvac_grid;
namespace {
void require(bool ok, const std::string& message) {
  if (!ok) throw std::runtime_error(message);
}
template<class F> void rejects(F f) {
  try { f(); } catch (const std::invalid_argument&) { return; }
  throw std::runtime_error("missing VisionFlash4Attention refusal");
}
void gpu(const std::filesystem::path& root, const std::filesystem::path& manifest) {
  const c10::cuda::CUDAGuard guard(0);
  cudaDeviceProp properties{};
  if (cudaGetDeviceProperties(&properties, 0) != cudaSuccess || properties.major != 10) {
    std::cout << "QVAC_GRID_TEST_SKIPPED: claimed SM10x GPU required\n"; return;
  }
  auto package = std::make_shared<AotKernelPackage>(KernelManifest::from_file(manifest), manifest.parent_path());
  PackageKernels kernels(package, 0);
  const at::Device device(at::kCUDA, 0);
  std::ifstream f(root / "cases.json");
  const auto cases = json::parse(std::string(std::istreambuf_iterator<char>(f), {}));
  std::int64_t elements = 0, sets = 0;
  const c10::cuda::CUDAStreamGuard stream_guard(c10::cuda::getStreamFromPool());
  rejects([&] { VisionFlash4Attention invalid(kernels, at::kFloat, 4, 4, 64, 64); });
  rejects([&] { VisionFlash4Attention invalid(kernels, at::kBFloat16, 6, 4, 64, 64); });
  for (const auto& c : cases.array()) {
    const auto name = c.at("name").string();
    const auto dtype = c.at("dtype").string() == "float16" ? at::kHalf : at::kBFloat16;
    const auto heads = c.at("heads").integer(), kv_heads = c.at("kv_heads").integer();
    // One launcher per encoder geometry serves every image size (both q_stage modules).
    const VisionFlash4Attention attention(kernels, dtype, heads, kv_heads,
        c.at("head_dim").integer(), c.at("head_dim_v").integer());
    TorchCheckpoint fixture(root / name);
    const auto scale = c.at("scale").number();
    std::size_t index = 0;
    for (const auto& set : c.at("sets").array()) {
      const auto prefix = "set" + std::to_string(index++) + ".";
      const auto load = [&](const std::string& n) { return fixture.load(prefix + n, device); };
      // Restore the captured Q/K/V layouts, including the strided fused-QKV V.
      const auto strided = [&](const std::string& n) {
        const auto tensor = load(n);
        std::vector<std::int64_t> strides;
        for (const auto& value : c.at(n + "_stride").array()) strides.push_back(value.integer());
        auto out = at::empty_strided(tensor.sizes(), strides, tensor.options()); out.copy_(tensor); return out;
      };
      auto q = strided("q"), k = strided("k"), v = strided("v"), cu = load("cu");
      std::int64_t max_seqlen = 0;
      for (const auto& value : set.at("lengths").array()) max_seqlen = std::max(max_seqlen, value.integer());
      const auto expected = load("output");
      const auto actual = attention.forward(q, k, v, cu, max_seqlen, scale);
      const auto label = name + "/" + prefix + " q_stage" +
          std::to_string(VisionFlash4Attention::q_stage(max_seqlen, heads / kv_heads));
      require(at::isfinite(actual).all().item<bool>() && at::equal(actual, expected),
          label + " eager mismatch vs pin: max_abs=" +
          std::to_string((actual.to(at::kFloat) - expected.to(at::kFloat)).abs().max().item<double>()) +
          ", differing=" + std::to_string(at::ne(actual, expected).sum().item<std::int64_t>()));
      // Kernel modules are resident before capture; the serving process makes
      // this same native call, without Python or a compiler in the capture.
      at::cuda::CUDAGraph graph;
      at::Tensor captured;
      graph.capture_begin(); captured = attention.forward(q, k, v, cu, max_seqlen, scale); graph.capture_end();
      graph.replay();
      require(at::equal(captured, expected), label + " graph mismatch vs pin");
      rejects([&] { (void)attention.forward(q, k, v, cu.to(at::kLong), max_seqlen, scale); });
      rejects([&] { (void)attention.forward(q, k, v, cu, max_seqlen, 0); });
      rejects([&] { (void)attention.forward(q, k, v, cu, 0, scale); });
      rejects([&] { (void)attention.forward(q.slice(0, 0, q.size(0) - 1), k, v, cu, max_seqlen, scale); });
      rejects([&] { (void)attention.forward(q, k.to(at::kFloat), v, cu, max_seqlen, scale); });
      elements += actual.numel(); ++sets;
      std::cout << "PASS " << label << " eager/graph exact " << actual.numel() << " elements, five refusals\n";
    }
  }
  std::cout << "PASS native VisionFlash4Attention: " << cases.array().size() << " geometries, " << sets
            << " length sets, " << elements << " exact elements per eager/graph path\n";
}
}  // namespace
int main(int argc, char** argv) {
  try {
    if (argc != 3) throw std::invalid_argument("expected FIXTURE MANIFEST");
    c10::InferenceMode mode;
    gpu(argv[1], argv[2]);
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
