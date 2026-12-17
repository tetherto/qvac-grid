#include "qvac_grid/models/dflash/dflash_model.h"
#include "qvac_grid/speculative/dflash_worker_v2.h"
#include "qvac_grid/mem_cache/paged_attention_kv_pool.h"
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
    const auto& info = file.tensor(name);
    const auto dtype = info.dtype == "BF16" ? at::kBFloat16 : info.dtype == "F32" ? at::kFloat : at::kLong;
    auto host = at::empty(info.shape, at::TensorOptions().dtype(dtype));
    const auto bytes = file.data(name);
    if (bytes.size() != host.nbytes()) throw std::runtime_error("Fixture dtype mismatch");
    std::memcpy(host.data_ptr(), bytes.data(), bytes.size());
    return host.to(at::Device(at::kCUDA, 0));
  }
};
void check_equal(const at::Tensor& actual, const at::Tensor& expected, const std::string& label) {
  if (actual.sizes() != expected.sizes() || !at::equal(actual, expected))
    throw std::runtime_error(label + " differs from T" + (actual.numel() && actual.sizes() == expected.sizes()
        ? "; max=" + std::to_string((actual.to(at::kFloat) - expected.to(at::kFloat)).abs().max().item<double>()) : ""));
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
    for (const auto& entry : std::filesystem::directory_iterator(argv[2])) {
      if (!entry.is_directory()) continue;
      std::cout << entry.path().filename() << " context starting" << std::endl;
      std::ifstream in(entry.path() / "config.json"); std::ostringstream text; text << in.rdbuf();
      auto config = DFlashModelConfig::from_json(json::parse(text.str()));
      DFlashDraftModel model(config, LinearOptions{.device=device, .kernels=&kernels});
      TorchCheckpoint checkpoint(entry.path() / "0/weights"); model.load_weights(checkpoint);
      PagedAttentionKvPool pool(8, 128, 1, 128, config.head_dim, device);
      for (std::int64_t i = 0; i < config.num_layers; ++i) pool.register_mha_layer(config.num_kv_heads);
      DFlashWorkerV2 worker(kernels, model, pool.layer_router(&kernels), device, 8200);
      worker.init_fused_kv_helper();
      Fixture initial(entry.path() / "0/fixture.safetensors");
      const bool fused = bool(initial.get("ctx_fused").item<std::int64_t>());
      if (worker.uses_fused_kv_materialize() != fused) throw std::runtime_error("fused eligibility differs from T");
      auto target = initial.get("ctx_target"), loc = initial.get("ctx_loc"), positions = initial.get("ctx_positions");
      auto loc_2d = initial.get("ctx_loc_2d"), commit = initial.get("ctx_commit").to(at::kInt);
      auto load = [&](int version) {
        Fixture f(entry.path() / std::to_string(version) / "fixture.safetensors");
        target.copy_(f.get("ctx_target")); loc.copy_(f.get("ctx_loc")); positions.copy_(f.get("ctx_positions"));
        loc_2d.copy_(f.get("ctx_loc_2d")); commit.copy_(f.get("ctx_commit"));
        return f;
      };
      for (const bool prefix : {false, true}) {
        auto run = [&] {
          for (std::int64_t i = 0; i < config.num_layers; ++i) {
            pool.key_cache(i).fill_(.5); pool.value_cache(i).fill_(-.5);
          }
          worker.append_target_hidden_to_draft_kv_by_loc(target, loc, positions,
              prefix ? loc_2d : at::Tensor{}, prefix ? commit : at::Tensor{});
        };
        auto check = [&](const Fixture& f) {
          const std::string mode = prefix ? "prefix" : "ordinary";
          for (std::int64_t i = 0; i < config.num_layers; ++i) {
            check_equal(pool.key_cache(i), f.get("ctx_" + mode + "_k." + std::to_string(i)), mode + " key");
            check_equal(pool.value_cache(i), f.get("ctx_" + mode + "_v." + std::to_string(i)), mode + " value");
          }
          if (worker.uses_fused_kv_materialize() != fused) throw std::runtime_error("unexpected fused fallback");
        };
        for (int version = 0; version < 3; ++version) {
          auto f = load(version); run(); check(f);
          // The worker also accepts host metadata and noncanonical dtypes;
          // conversions must retain identical physical writes.
          worker.append_target_hidden_to_draft_kv_by_loc(target.cpu(), loc.cpu().to(at::kInt),
              positions.cpu().to(at::kInt), prefix ? loc_2d.cpu().to(at::kInt) : at::Tensor{},
              prefix ? commit.cpu().to(at::kLong) : at::Tensor{});
          check(f);
        }
        C10_CUDA_CHECK(cudaDeviceSynchronize());
        auto stream = c10::cuda::getStreamFromPool(); c10::cuda::CUDAStreamGuard sg(stream);
        auto f = load(0); run(); check(f);
        at::cuda::CUDAGraph graph; graph.capture_begin(); run(); graph.capture_end();
        for (int version = 0; version < 3; ++version) { auto expected = load(version); graph.replay(); check(expected); }
      }
      auto f = load(0);
      const auto ones = [&](std::int64_t n) { return at::ones({n}, loc.options()); };
      std::vector<std::function<void()>> invalid{
        [&] { worker.append_target_hidden_to_draft_kv_by_loc({}, loc, positions); },
        [&] { worker.append_target_hidden_to_draft_kv_by_loc(target.flatten(), loc, positions); },
        [&] { worker.append_target_hidden_to_draft_kv_by_loc(target, loc.unsqueeze(0), positions); },
        [&] { worker.append_target_hidden_to_draft_kv_by_loc(target, loc, positions.unsqueeze(0)); },
        [&] { worker.append_target_hidden_to_draft_kv_by_loc(target.slice(0, 0, 1), at::cat({loc, ones(4)}), positions); },
        [&] { worker.append_target_hidden_to_draft_kv_by_loc(target, loc, at::cat({positions, ones(1)})); },
        [&] { worker.append_target_hidden_to_draft_kv_by_loc(target, loc, positions, loc_2d.unsqueeze(0), commit); },
        [&] { worker.append_target_hidden_to_draft_kv_by_loc(target, loc, positions, ones(loc.numel()+1).view({1,-1}), commit); },
        [&] { worker.append_target_hidden_to_draft_kv_by_loc(target, loc, positions, loc_2d); },
        [&] { worker.append_target_hidden_to_draft_kv_by_loc(target, loc, positions, loc_2d, ones(commit.size(0)+1)); },
        [&] { worker.append_target_hidden_to_draft_kv_by_loc(target, loc, positions, {}, {}, ones(loc.numel()+1)); },
        [&] { worker.append_target_hidden_to_draft_kv_by_loc(at::empty({0,2,3}, target.options()), loc.unsqueeze(0), positions); }
      };
      auto expected = f.get("ctx_reject").cpu();
      for (std::size_t i = 0; i < invalid.size(); ++i) {
        int result = 0;
        try { invalid[i](); }
        catch (const std::invalid_argument&) { result = 1; }
        catch (const std::runtime_error&) { result = 2; }
        if (result != expected[i].item<int>()) throw std::runtime_error("Context rejection differs from T: " + std::to_string(i));
      }
      std::cout << entry.path().filename() << " context exact eager/replay PASS" << std::endl;
    }
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
  return 0;
}
