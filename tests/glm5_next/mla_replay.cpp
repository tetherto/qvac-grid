#include "qvac_grid/models/glm5_next/glm5_next_attention.h"
#include "qvac_grid/models/glm5_next/glm5_next_weight_loader.h"
#include "qvac_grid/layers/quantization/modelopt_quant.h"
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAGraph.h>
#include <ATen/Context.h>
#include <c10/cuda/CUDAStream.h>
#include <cstdlib>
#include <iostream>

using namespace qvac_grid;
namespace {
void exact(const at::Tensor& actual, const at::Tensor& expected, const std::string& name) {
  if (actual.sizes() != expected.sizes() || actual.scalar_type() != expected.scalar_type() ||
      !at::equal(actual.contiguous().reshape({-1}).view(at::kByte), expected.contiguous().reshape({-1}).view(at::kByte))) {
    if (actual.sizes() == expected.sizes())
      std::cerr << name << " max_abs=" << (actual.to(at::kFloat) - expected.to(at::kFloat)).abs().max().item<float>() << '\n';
    throw std::runtime_error("pinned MLA differs: " + name);
  }
}
}
int main(int argc, char** argv) {
  try {
    const bool nextn = argc == 2 && std::string(argv[1]) == "--nextn";
    if (argc != 1 && !nextn) throw std::invalid_argument("expected [--nextn]");
    const auto* manifest = std::getenv("QVAC_GRID_TEST_DSA_MANIFEST");
    const auto* dir = std::getenv(nextn ? "QVAC_GRID_TEST_GLM5_NEXT_NEXTN_MLA_FIXTURE" : "QVAC_GRID_TEST_GLM5_NEXT_MLA_FIXTURE");
    if (!manifest || !dir) { std::cout << "QVAC_GRID_TEST_SKIPPED: MLA fixture and manifest required\n"; return 77; }
    const c10::cuda::CUDAGuard guard(0);
    at::globalContext().setAllowTF32CuBLAS(false);
    const at::Device device(at::kCUDA, 0);
    const std::filesystem::path root(dir);
    auto package = std::make_shared<AotKernelPackage>(KernelManifest::from_file(manifest), std::filesystem::path(manifest).parent_path());
    PackageKernels kernels(package, 0);
    auto config = Glm5NextConfig::from_model_directory(root);
    auto quant = ModelOptFp4Config::from_config(config.quantization_config());
    quant->set_linear_backend("marlin");
    const auto layer_id = nextn ? 0 : config.full_attention_layer_ids().front();
    TorchCheckpoint checkpoint(root / "weights");
    int checks = 0;
    for (int tp : {4, 1, 2}) for (int rank = 0; rank < tp; ++rank) {
      if (tp == 2 && rank == 0) continue;
      ModelWeights weights;
      Glm5NextAttention layer(weights, config, nextn ? nullptr : quant.get(),
          nextn ? "model.decoder.self_attn" : "model.layers." + std::to_string(layer_id) + ".self_attn", layer_id,
          kernels, device, {rank, tp}, nextn);
      glm5_next_load_checkpoint(weights, checkpoint, config.integer("num_hidden_layers"), true, 0, 0, nextn);
      TorchCheckpoint fixture(root / ("tp" + std::to_string(tp) + "-rank" + std::to_string(rank)));
      if (nextn) {
        auto selector = at::tensor({int(layer.should_run_indexer()),
            int(layer.should_run_indexer(at::empty({0}, at::TensorOptions().device(device))))}, at::kInt).to(at::kBool);
        exact(selector, fixture.load("indexer_selector", at::kCPU), "NEXTN indexer carry selection");
        ++checks;
      }
      for (int length : {1, 8, 16, 17, 65, 257}) {
        const auto p = "case" + std::to_string(length) + ".";
        const auto get = [&](const std::string& n) { return fixture.load(p + n, device); };
        auto hidden = get("hidden"), attention = get("attention"), dense = get("dense_attention");
        const auto verify = [&](const Glm5NextMlaProjections& projection,
            const at::Tensor& absorbed, const at::Tensor& expanded,
            const at::Tensor& output, const at::Tensor& dense_output) {
          for (const auto& [name, value] : std::vector<std::pair<std::string, at::Tensor>>{
              {"q_lora", projection.q_lora}, {"query", projection.query}, {"latent", projection.latent},
              {"absorbed", absorbed}, {"expanded", expanded}, {"output", output}, {"dense_output", dense_output}})
            exact(value, get(name), p + name + " tp=" + std::to_string(tp) + " rank=" + std::to_string(rank));
          checks += 7;
        };
        auto projection = layer.project(hidden);
        verify(projection, layer.absorb_query(projection.query), layer.expand_kv(projection.latent),
            layer.output_projection(attention, true), layer.output_projection(dense, false));
        const bool has_cached = fixture.contains(p + "cached_latent");
        auto cached = has_cached ? get("cached_latent") : at::Tensor();
        if (has_cached) {
          exact(layer.expand_kv(cached), get("cached_expanded"), p + "cached_expanded");
          ++checks;
        }
        const c10::cuda::CUDAStreamGuard stream(c10::cuda::getStreamFromPool(false, 0));
        C10_CUDA_CHECK(cudaDeviceSynchronize());
        at::cuda::CUDAGraph graph;
        graph.capture_begin(at::cuda::graph_pool_handle(), cudaStreamCaptureModeThreadLocal);
        projection = layer.project(hidden);
        auto absorbed = layer.absorb_query(projection.query), expanded = layer.expand_kv(projection.latent);
        auto output = layer.output_projection(attention, true), dense_output = layer.output_projection(dense, false);
        auto cached_expanded = has_cached ? layer.expand_kv(cached) : at::Tensor();
        graph.capture_end();
        hidden.zero_(); attention.zero_(); dense.zero_();
        if (has_cached) cached.zero_();
        graph.replay();
        for (const auto& value : {projection.q_lora, projection.query, projection.latent,
                                 absorbed, expanded, output, dense_output})
          if (at::count_nonzero(value).item<std::int64_t>())
            throw std::runtime_error("MLA graph ignored changed inputs: " + p);
        if (has_cached && at::count_nonzero(cached_expanded).item<std::int64_t>())
          throw std::runtime_error("MLA graph ignored changed cached FP8 rows: " + p);
        if (has_cached) cached.copy_(get("cached_latent"));
        hidden.copy_(get("hidden")); attention.copy_(get("attention")); dense.copy_(get("dense_attention")); graph.replay();
        verify(projection, absorbed, expanded, output, dense_output);
        if (has_cached) {
          exact(cached_expanded, get("cached_expanded"), p + "cached_expanded graph");
          ++checks;
        }
      }
      std::cout << "PASS MLA TP" << tp << " rank " << rank << '\n';
    }
    std::cout << "PASS " << checks << " byte-exact MLA projection/absorption/output eager and graph checks\n";
    return 0;
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
