#include "qvac_grid/sampling/sampler.h"
#include "qvac_grid/model_loader/safetensors.h"
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAFunctions.h>
#include <cstring>
#include <algorithm>
#include <iostream>

using namespace qvac_grid;
namespace {
struct Fixture {
  SafetensorsFile file;
  explicit Fixture(const std::filesystem::path& path) : file(path) {}
  at::Tensor get(const std::string& key, bool host = false) const {
    const auto& info = file.tensor(key);
    auto dtype = info.dtype == "F32" ? at::kFloat : info.dtype == "BF16" ? at::kBFloat16 :
        info.dtype == "I32" ? at::kInt : at::kLong;
    auto t = at::empty(info.shape, at::TensorOptions().dtype(dtype));
    auto bytes = file.data(key);
    TORCH_CHECK(bytes.size() == t.nbytes(), "fixture dtype mismatch");
    std::memcpy(t.data_ptr(), bytes.data(), bytes.size());
    return host ? t : t.to(at::Device(at::kCUDA, 0));
  }
};
void exact(const at::Tensor& a, const at::Tensor& b) {
  TORCH_CHECK(a.scalar_type() == b.scalar_type() && a.sizes() == b.sizes() && at::equal(a, b),
      "compiled retained-mass output differs from T");
}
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
    int checks = 0;
    std::vector<std::filesystem::directory_entry> entries;
    for (const auto& entry : std::filesystem::directory_iterator(argv[2])) entries.push_back(entry);
    std::sort(entries.begin(), entries.end(), [](const auto& a, const auto& b) {
      return std::stoi(a.path().filename()) < std::stoi(b.path().filename());
    });
    for (const auto& entry : entries) {
      Fixture first(entry.path() / "0.safetensors");
      auto cfg = first.get("config", true);
      auto value = [&](int i) { return cfg[i].item<std::int64_t>(); };
      const auto width = value(0), tp = value(1);
      Sampler sampler(kernels, device, 5401, SamplingBackend::kFlashInfer,
          tp > 1 ? std::function<void(at::Tensor&)>([](at::Tensor&) {}) : nullptr);
      SpeculativeVerifySamplingInfo info;
      info.temperatures = first.get("temperatures");
      info.top_ks = first.get("ks"); info.top_ps = first.get("ps");
      info.need_top_k = value(2); info.need_top_p = value(3);
      info.use_sparse_topk = value(4); info.has_sampling_seed = value(5);
      if (value(6)) info.max_top_k = value(7);
      if (value(8)) info.uniform_top_k_value = value(9);
      auto raw = first.get("logits");
      auto logits = at::stack({raw, raw}, -1).select(-1, 0);
      auto stage = [&](const Fixture& f) {
        logits.copy_(f.get("logits")); info.temperatures.copy_(f.get("temperatures"));
        info.top_ks.copy_(f.get("ks")); info.top_ps.copy_(f.get("ps"));
      };
      auto check = [&](const at::Tensor& probs, const Fixture& f) {
        auto expected = f.get("expected");
        TORCH_CHECK(probs.scalar_type() == expected.scalar_type() && probs.sizes() == expected.sizes() &&
            probs.is_contiguous(), "filtered probability layout differs from T");
        // TP1 fast renormalization uses float atomics. TP2 is bit exact.
        bool ok = at::equal(probs, expected);
        if (tp == 1) ok = probs.ge(f.get("lower") - 1e-7).all().item<bool>() &&
            probs.le(f.get("upper") + 1e-7).all().item<bool>() &&
            (probs - expected).abs().sum(-1).le(f.get("spread") + 1e-6).all().item<bool>();
        TORCH_CHECK(ok,
            "filtered probabilities differ from T: ", entry.path().string(),
            " max error=", (probs - expected).abs().max().item<float>());
        ++checks;
      };
      for (int version = 0; version < 2; ++version) {
        Fixture f(entry.path() / (std::to_string(version) + ".safetensors")); stage(f);
        if (value(10)) exact(kernels.inductor_operation("speculative_retained_mass",
            {f.get("selected"), f.get("full"), f.get("repeated_ps")}), f.get("adjusted"));
        check(sampler.build_speculative_verify_target_probs(logits, info, width), f);
      }
      // Known host bounds and warmed compiled shapes are required in capture.
      if (info.need_top_k && info.use_sparse_topk && !info.max_top_k) continue;
      C10_CUDA_CHECK(cudaDeviceSynchronize());
      auto stream = c10::cuda::getStreamFromPool(); c10::cuda::CUDAStreamGuard sg(stream);
      stage(first);
      (void)sampler.build_speculative_verify_target_probs(logits, info, width);
      at::Tensor output; at::cuda::CUDAGraph graph;
      graph.capture_begin();
      output = sampler.build_speculative_verify_target_probs(logits, info, width);
      graph.capture_end();
      for (int version = 0; version < 2; ++version) {
        Fixture f(entry.path() / (std::to_string(version) + ".safetensors")); stage(f);
        graph.replay(); check(output, f);
      }
      stream.synchronize();
    }
    std::cout << checks << " filtered probability comparisons passed\n";
  } catch (const std::exception& error) { std::cerr << error.what() << '\n'; return 1; }
}
