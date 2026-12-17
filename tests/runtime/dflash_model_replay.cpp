#include "qvac_grid/models/dflash/dflash_model.h"
#include "qvac_grid/model_executor/forward_context.h"
#include "qvac_grid/model_loader/safetensors.h"
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAFunctions.h>
#include <fstream>
#include <iostream>
#include <sstream>
#include <cstring>

using namespace qvac_grid;
namespace {
void equal(const at::Tensor& x, const at::Tensor& y, const std::string& label) {
  if (x.sizes() != y.sizes() || !at::equal(x, y))
    throw std::runtime_error(label + " differs from T" + (x.numel() && x.sizes() == y.sizes()
        ? "; max=" + std::to_string((x.to(at::kFloat) - y.to(at::kFloat)).abs().max().item<double>()) : ""));
}
struct Fixture {
  SafetensorsFile file;
  explicit Fixture(const std::filesystem::path& p) : file(p) {}
  at::Tensor get(const std::string& name) const {
    const auto& info = file.tensor(name);
    auto dtype = info.dtype == "BF16" ? at::kBFloat16 : info.dtype == "F32" ? at::kFloat : at::kLong;
    auto host = at::empty(info.shape, at::TensorOptions().dtype(dtype));
    const auto bytes = file.data(name);
    if (bytes.size() != host.nbytes()) throw std::runtime_error("fixture dtype mismatch");
    std::memcpy(host.data_ptr(), bytes.data(), bytes.size());
    return host.to(at::Device(at::kCUDA, 0));
  }
};
struct Boundary final : AttentionBackend {
  std::vector<at::Tensor> outputs, q, k, v;
  explicit Boundary(std::int64_t n) : outputs(n), q(n), k(n), v(n) {}
  at::Tensor forward(const at::Tensor& query, const at::Tensor& key,
      const at::Tensor& value, const RadixAttention& layer, ForwardBatch&, bool,
      const AttentionForwardArgs*) override {
    const auto i = layer.layer_id;
    q.at(i) = query; k.at(i) = key; v.at(i) = value;
    return outputs.at(i);
  }
};
}
int main(int argc, char** argv) {
  if (argc != 3) return 2;
  if (!c10::cuda::device_count()) return 77;
  try {
    c10::cuda::CUDAGuard guard(0);
    const std::filesystem::path manifest(argv[1]);
    auto package = std::make_shared<AotKernelPackage>(KernelManifest::from_file(manifest), manifest.parent_path());
    PackageKernels kernels(package, 0);
    for (const auto& entry : std::filesystem::directory_iterator(argv[2])) {
      if (!entry.is_directory()) continue;
      std::ifstream input(entry.path() / "config.json"); std::ostringstream text; text << input.rdbuf();
      auto config = DFlashModelConfig::from_json(json::parse(text.str()));
      std::cout << "case " << entry.path().filename() << " starting" << std::endl;
      DFlashDraftModel model(config, LinearOptions{.device = at::Device(at::kCUDA, 0), .kernels = &kernels});
      Fixture initial(entry.path() / "0/fixture.safetensors");
      auto hidden = initial.get("hidden"), target = initial.get("target"), positions = initial.get("positions");
      Boundary boundary(config.num_layers);
      ForwardContextScope context({boundary});
      ForwardBatch batch;
      for (std::int64_t i = 0; i < config.num_layers; ++i) {
        boundary.outputs[i] = initial.get("attention." + std::to_string(i));
        const auto& attn = model.layers()[i]->self_attn.descriptor();
        const auto descriptor = initial.get("descriptor." + std::to_string(i)).cpu();
        if (attn.sliding_window_size != descriptor[0].item<std::int64_t>() ||
            (attn.attn_type == AttentionType::DECODER) != bool(descriptor[1].item<std::int64_t>()))
          throw std::runtime_error("attention window/causality differs from T");
      }
      const auto load = [&](int version) {
        const auto path = entry.path() / std::to_string(version);
        Fixture f(path / "fixture.safetensors");
        TorchCheckpoint checkpoint(path / "weights");
        model.load_weights(checkpoint);
        hidden.copy_(f.get("hidden")); target.copy_(f.get("target")); positions.copy_(f.get("positions"));
        for (std::int64_t i = 0; i < config.num_layers; ++i) boundary.outputs[i].copy_(f.get("attention." + std::to_string(i)));
        return f;
      };
      at::Tensor output, projected;
      std::vector<at::Tensor> ctx_k(config.num_layers), ctx_v(config.num_layers), ctx_norm(config.num_layers);
      std::vector<at::Tensor> ctx_rope(config.num_layers);
      const auto run = [&] {
        // Capture original context inputs before forward mutates the residual.
        for (std::int64_t i = 0; i < config.num_layers; ++i) {
          std::tie(ctx_k[i], ctx_v[i]) = model.layers()[i]->self_attn.kv_proj_only(hidden);
          ctx_norm[i] = model.layers()[i]->self_attn.apply_k_norm(ctx_k[i]);
          ctx_rope[i] = model.layers()[i]->self_attn.apply_k_rope(positions, ctx_norm[i].clone());
        }
        projected = model.project_target_hidden(target);
        output = model.forward(positions, batch, hidden);
      };
      const auto check = [&](const Fixture& f) {
        equal(output, f.get("output"), "backbone output");
        equal(projected, f.get("context"), "context projection");
        for (std::int64_t i = 0; i < config.num_layers; ++i) {
          const auto s = std::to_string(i);
          if (hidden.numel()) {
            equal(boundary.q[i], f.get("q." + s), "query " + s);
            equal(boundary.k[i].flatten(1), f.get("k." + s), "key " + s);
            equal(boundary.v[i].flatten(1), f.get("v." + s), "value " + s);
          }
          equal(ctx_k[i], f.get("ctx_k." + s), "context key " + s);
          equal(ctx_v[i], f.get("ctx_v." + s), "context value " + s);
          equal(ctx_norm[i], f.get("ctx_norm." + s), "context norm " + s);
          equal(ctx_rope[i], f.get("ctx_rope." + s), "context rotary " + s);
        }
      };
      auto f = load(0); model.set_block_size(f.get("block").item<std::int64_t>()); run(); check(f);
      C10_CUDA_CHECK(cudaDeviceSynchronize());
      auto stream = c10::cuda::getStreamFromPool(); c10::cuda::CUDAStreamGuard sg(stream);
      for (int version = 0; version < 2; ++version) {
        // A resolved block-size change requires recapture, as in production.
        auto expected = load(version);
        model.set_block_size(expected.get("block").item<std::int64_t>());
        run(); check(expected);
        hidden.copy_(expected.get("hidden"));
        at::cuda::CUDAGraph graph;
        graph.capture_begin(); run(); graph.capture_end();
        for (int replay = 0; replay < 2; ++replay) {
          // Reload storage too; graph pointers must remain valid.
          auto reloaded = load(version == 0 && replay == 1 ? 2 : version);
          graph.replay(); check(reloaded);
        }
      }
      std::cout << "case " << entry.path().filename() << " exact eager/replay/reload PASS" << std::endl;
    }
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
  return 0;
}
