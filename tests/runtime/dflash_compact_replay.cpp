#include "qvac_grid/speculative/dflash_worker_v2.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/model_loader/safetensors.h"
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAFunctions.h>
#include <cstring>
#include <iostream>

using namespace qvac_grid;
namespace {
struct Fixture {
  SafetensorsFile file;
  explicit Fixture(const std::filesystem::path& p) : file(p) {}
  at::Tensor get(const std::string& name, bool host = false) const {
    const auto& info = file.tensor(name);
    auto dtype = info.dtype == "I32" ? at::kInt : at::kLong;
    auto t = at::empty(info.shape, at::TensorOptions().dtype(dtype));
    const auto data = file.data(name);
    if (data.size() != t.nbytes()) throw std::runtime_error("Fixture dtype mismatch");
    std::memcpy(t.data_ptr(), data.data(), data.size());
    return host ? t : t.to(at::Device(at::kCUDA, 0));
  }
};
void check_equal(const at::Tensor& a, const at::Tensor& b, const std::string& label) {
  if (a.scalar_type() != b.scalar_type() || a.sizes() != b.sizes() || !at::equal(a, b))
    throw std::runtime_error(label + " differs from T");
}
// Compact table preparation borrows no model parameters or physical KV cache.
struct Model final : DFlashModelHooks {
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
    Model model; KVLayerView view; KVLayerRouter router(view, {});
    int comparisons = 0;
    for (const auto& entry : std::filesystem::directory_iterator(argv[2])) {
      Fixture initial(entry.path() / "0.safetensors");
      auto cfg = initial.get("config", true);
      auto window = cfg[0].item<std::int64_t>(), page = cfg[1].item<std::int64_t>();
      auto block = cfg[2].item<std::int64_t>();
      bool mapped = cfg[3].item<bool>();
      DFlashWorkerV2 worker(kernels, model, router, device, 0, window, page);
      auto target = initial.get("target"), draft = initial.get("initial");
      auto reqs = initial.get("reqs"), prefix = initial.get("prefix");
      auto verify_storage = initial.get("verify_storage"), verify = verify_storage.slice(1, 0, block);
      auto mapping = mapped ? initial.get("mapping") : at::Tensor{};
      at::Tensor compact;
      auto load = [&](int version) {
        Fixture f(entry.path() / (std::to_string(version) + ".safetensors"));
        target.copy_(f.get("target")); reqs.copy_(f.get("reqs")); prefix.copy_(f.get("prefix"));
        verify_storage.copy_(f.get("verify_storage"));
        if (mapped) mapping.copy_(f.get("mapping"));
        return f;
      };
      auto run = [&] {
        compact = worker.compute_compact_draft_seq_lens(prefix);
        worker.rebuild_compact_draft_cache(draft, target, reqs, prefix, compact, verify, reqs.numel(), block, mapping);
      };
      auto check = [&](const Fixture& f) {
        check_equal(compact, f.get("compact"), "device lengths");
        check_equal(draft, f.get("expected"), "whole draft table including stale rows");
        ++comparisons;
      };
      for (int version = 0; version < 3; ++version) {
        auto f = load(version); run(); check(f);
        auto committed = f.get("committed", true), reserved = f.get("reserved", true);
        auto bound = at::empty_like(committed, committed.options().dtype(at::kInt));
        worker.fill_compact_seq_lens_cpu_bound(committed, reserved, bound);
        check_equal(bound, f.get("bound_batch", true), "committed host bound");
        worker.fill_compact_seq_lens_cpu_bound({}, reserved, bound);
        check_equal(bound, f.get("bound_reserved", true), "reserved host bound");
        worker.fill_compact_seq_lens_cpu_bound({}, {}, bound);
        check_equal(bound, f.get("bound_absent", true), "absent host bound");
        check_equal(worker.gather_req_to_token_segments(target, reqs, prefix - compact, compact), f.get("gather"), "suffix gather");
        check_equal(worker.gather_req_to_token_segments(target, reqs, {}, compact), f.get("gather_origin"), "origin gather");
        auto positions = at::tensor({std::int64_t(0), target.size(1)-1, std::int64_t(1000000)}, prefix.options()).view({1,3}).expand({reqs.numel(),3});
        auto mask = at::tensor({1,1,0}, reqs.options().dtype(at::kInt)).view({1,3}).expand_as(positions);
        check_equal(worker.gather_req_to_token_masked(target, reqs, positions, mask, "test"), f.get("masked"), "masked padding");
      }
      C10_CUDA_CHECK(cudaDeviceSynchronize());
      auto stream = c10::cuda::getStreamFromPool(); c10::cuda::CUDAStreamGuard sg(stream);
      auto f = load(0); draft.copy_(f.get("initial")); run(); check(f);
      at::cuda::CUDAGraph graph; graph.capture_begin(); run(); graph.capture_end();
      draft.copy_(f.get("initial"));
      for (int version = 0; version < 3; ++version) { auto expected = load(version); graph.replay(); check(expected); }
    }
    std::cout << comparisons << " compact-cache eager/graph comparisons PASS\n";
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
  return 0;
}
