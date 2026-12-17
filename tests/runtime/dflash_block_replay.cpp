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
      Fixture initial(entry.path() / "0-0.safetensors");
      auto block = initial.get("config", true)[0].item<std::int64_t>();
      DFlashWorkerV2 worker(kernels, model, router, device, 0, std::nullopt, 1, block);
      std::int64_t previous_cap = 0;
      std::array<void*, 6> previous_pointers{};
      for (int version = 0; version < 6; ++version) {
        auto path = [&](int mutation) { return entry.path() / (std::to_string(version) + "-" + std::to_string(mutation) + ".safetensors"); };
        Fixture f(path(0));
        auto cfg = f.get("config", true);
        auto bs = cfg[1].item<std::int64_t>(), width = cfg[2].item<std::int64_t>();
        auto table_stride = cfg[3].item<std::int64_t>(), vector_stride = cfg[4].item<std::int64_t>();
        auto mask = cfg[5].item<std::int64_t>(), cap = cfg[7].item<std::int64_t>();
        bool fused = cfg[6].item<bool>();
        auto table_storage = f.get("table_storage"), table = table_storage.slice(1, 0, width * table_stride, table_stride);
        auto req_storage = f.get("req_storage"), reqs = req_storage.slice(0, 0, bs * vector_stride, vector_stride);
        auto prefix_storage = f.get("prefix_storage"), prefix = prefix_storage.slice(0, 0, bs * vector_stride, vector_stride);
        auto bonus_storage = f.get("bonus_storage"), bonus = bonus_storage.slice(0, 0, bs * vector_stride, vector_stride);
        DFlashDraftBlock out;
        auto run = [&] { out = worker.prepare_draft_block(bonus, prefix, reqs, table, mask); };
        auto load = [&](int mutation) {
          Fixture v(path(mutation));
          table_storage.copy_(v.get("table_storage")); req_storage.copy_(v.get("req_storage"));
          prefix_storage.copy_(v.get("prefix_storage")); bonus_storage.copy_(v.get("bonus_storage"));
          return v;
        };
        auto check = [&](const Fixture& v) {
          check_equal(out.ids, v.get("ids"), "masked/anchor IDs");
          check_equal(out.positions, v.get("positions"), "absolute positions");
          check_equal(out.verify_cache_locs, v.get("locs"), "reserved verify locations");
          if (worker.uses_triton_prepare_block() != fused) throw std::runtime_error("Sticky block preparation fallback differs from T");
          if (out.tokens.sizes() != out.ids.sizes() || out.end.numel() != bs || out.end.scalar_type() != at::kInt ||
              out.seq_lens_cpu.numel() != bs || !out.seq_lens_cpu.is_cpu() || out.seq_lens_cpu.scalar_type() != at::kInt)
            throw std::runtime_error("Draft scratch-buffer layout differs from T");
          ++comparisons;
        };
        run(); check(f);
        std::array<void*, 6> pointers{out.ids.data_ptr(), out.positions.data_ptr(), out.verify_cache_locs.data_ptr(),
            out.tokens.data_ptr(), out.end.data_ptr(), out.seq_lens_cpu.data_ptr()};
        if (bs && previous_cap == cap && pointers != previous_pointers) throw std::runtime_error("Draft capacity unexpectedly reallocated");
        if (previous_cap && cap > previous_cap && pointers == previous_pointers) throw std::runtime_error("Draft capacity did not grow");
        previous_cap = cap; previous_pointers = pointers;
        auto second = load(1); run(); check(second);
        C10_CUDA_CHECK(cudaDeviceSynchronize());
        auto stream = c10::cuda::getStreamFromPool(); c10::cuda::CUDAStreamGuard sg(stream);
        run();
        at::cuda::CUDAGraph graph; graph.capture_begin(); run(); graph.capture_end();
        for (int mutation = 0; mutation < 2; ++mutation) { auto expected = load(mutation); graph.replay(); check(expected); }
      }
    }
    std::cout << comparisons << " draft-block eager/graph comparisons and growth/reuse checks PASS\n";
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
  return 0;
}
