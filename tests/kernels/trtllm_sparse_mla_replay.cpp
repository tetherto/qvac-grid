#include "qvac_grid/layers/attention/trtllm_sparse_mla.h"
#include "qvac_grid/model_loader/torch_checkpoint.h"
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAGuard.h>
#include <cmath>
#include <iostream>

using namespace qvac_grid;
int main(int argc, char** argv) {
  try {
    if (argc != 4) throw std::invalid_argument("usage: trtllm_sparse_mla_replay MANIFEST DEVICE FIXTURE");
    const at::Device device(at::kCUDA, std::stoi(argv[2]));
    c10::cuda::CUDAGuard guard(device);
    c10::cuda::CUDAStreamGuard stream(c10::cuda::getStreamFromPool(false, device.index()));
    auto package = std::make_shared<AotKernelPackage>(KernelManifest::from_file(argv[1]),
        std::filesystem::path(argv[1]).parent_path());
    PackageKernels kernels(package, device.index());
    TorchCheckpoint fixture(argv[3]);
    int cases = 0;
    for (; fixture.contains("case" + std::to_string(cases) + ".meta"); ++cases) {
      const auto prefix = "case" + std::to_string(cases) + ".";
      const auto get = [&](const std::string& name) { return fixture.load(prefix + name, device); };
      auto meta = fixture.load(prefix + "meta", at::kCPU);
      const auto* m = meta.const_data_ptr<std::int64_t>();
      TrtllmSparseMla attention(kernels, m[4], m[1], m[0]);
      auto q = get("query"), cache = get("cache"), topk = get("topk"), lengths = get("lengths");
      const auto check = [&](const at::Tensor& out, const std::string& suffix) {
        auto expected = get("output" + suffix);
        if (out.sizes() != expected.sizes() || out.scalar_type() != expected.scalar_type() ||
            !at::equal(out.contiguous().view(at::kByte), expected.contiguous().view(at::kByte)))
          throw std::runtime_error("TRT-LLM sparse MLA mismatch: " + prefix + suffix);
      };
      check(attention.forward(q, cache, topk, lengths, m[3], std::pow(512.0, -.5)), "");
      at::cuda::CUDAGraph graph;
      graph.capture_begin();
      auto out = attention.forward(q, cache, topk, lengths, m[3], std::pow(512.0, -.5));
      graph.capture_end();
      for (const auto& suffix : {std::string("2"), std::string("")}) {
        q.copy_(get("query" + suffix)); cache.copy_(get("cache" + suffix));
        topk.copy_(get("topk" + suffix)); lengths.copy_(get("lengths" + suffix));
        graph.replay(); check(out, suffix);
      }
    }
    if (!cases) throw std::runtime_error("empty sparse MLA fixture");
    std::cout << "PASS " << cases << " TRT-LLM NoPE sparse MLA eager/changed/restored graph cases\n";
    return 0;
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
