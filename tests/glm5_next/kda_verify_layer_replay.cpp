#include "qvac_grid/models/glm5_next/glm5_next_linear_attention.h"
#include "qvac_grid/models/glm5_next/glm5_next_forward_metadata.h"
#include "qvac_grid/kernels/autotune_table.h"
#include "qvac_grid/layers/attention/attention_registry.h"
#include "qvac_grid/model_executor/forward_context.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/model_loader/safetensors.h"
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAGuard.h>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
using namespace qvac_grid;
namespace {
void exact(const at::Tensor& a, const at::Tensor& b, const std::string& name) {
  if (a.sizes() != b.sizes() || a.scalar_type() != b.scalar_type() ||
      !at::equal(a.contiguous().reshape({-1}).view(at::kByte), b.contiguous().reshape({-1}).view(at::kByte)))
    throw std::runtime_error("KDA verify layer differs from pinned upstream: " + name);
}
}
int main() {
  try {
    const auto* manifest = std::getenv("QVAC_GRID_TEST_DSA_MANIFEST");
    const auto* directory = std::getenv("QVAC_GRID_TEST_KDA_VERIFY_LAYER_FIXTURE");
    if (!manifest || !directory) {
      std::cout << "QVAC_GRID_TEST_SKIPPED: package and KDA verify-layer fixture required\n"; return 77;
    }
    const c10::cuda::CUDAGuard guard(0);
    const at::Device device(at::kCUDA, 0);
    auto package = std::make_shared<AotKernelPackage>(KernelManifest::from_file(manifest),
        std::filesystem::path(manifest).parent_path());
    PackageKernels kernels(package, 0);
    AutotuneTable tuning(json::parse("{}"));
    const auto config = Glm5NextConfig::from_model_directory(directory);
    SafetensorsFile fixture(std::filesystem::path(directory) / "fixture.safetensors");
    const auto load = [&](const std::string& name) {
      const auto& t = fixture.tensor(name);
      const auto dtype = t.dtype == "BF16" ? at::kBFloat16 : t.dtype == "F32" ? at::kFloat :
          t.dtype == "I32" ? at::kInt : at::kLong;
      auto host = at::empty(t.shape, at::TensorOptions().dtype(dtype));
      const auto bytes = fixture.data(name);
      if (bytes.size() != static_cast<std::size_t>(host.nbytes())) throw std::runtime_error("fixture byte count differs");
      std::memcpy(host.data_ptr(), bytes.data(), bytes.size()); return host.to(device);
    };
    std::ifstream file(std::filesystem::path(directory) / "cases.json");
    auto cases = json::parse(std::string(std::istreambuf_iterator<char>(file), {}));
    int index = 0, checks = 0, graphs = 0;
    for (const auto& value : cases.array()) {
      const auto& c = value.object();
      const auto rank = c.at("rank").integer(), n = c.at("n").integer(), width = c.at("width").integer();
      const auto layer_id = c.at("layer_id").integer(), rows = n+1;
      const auto tp = c.contains("tp_size") ? c.at("tp_size").integer() : 4;
      const std::string p = "case" + std::to_string(index++) + ".";
      auto get = [&](int variant, const std::string& name) {
        return load(p + "v" + std::to_string(variant) + "." + name);
      };
      ModelWeights weights;
      const std::string module = "model.layers." + std::to_string(layer_id) + ".self_attn";
      Glm5NextLinearAttention layer(weights, config, nullptr, module, layer_id, 0,
          &kernels, &tuning, device, {rank, tp});
      for (auto& [name, param] : weights.parameters)
        param->data.copy_(load("rank" + std::to_string(rank) + ".param." + name.substr(module.size()+1)));
      MambaStatePool pool(2*n+2, device);
      auto descriptor = layer.state_descriptor();
      pool.reserve_kda_layers(1, descriptor); pool.register_kda_layer(descriptor);
      pool.reserve_speculative(rows, width);
      HybridLinearAttnBackend hybrid(std::make_unique<AttentionBackend>(),
          std::make_unique<KDAAttnBackend>(kernels, tuning), {layer_id+1});
      ForwardContextScope context({hybrid});
      ForwardBatch forward;
      forward.forward_mode = ForwardMode::TARGET_VERIFY; forward.batch_size = rows; forward.device = device;
      forward.input_ids = at::zeros({rows*width}, at::TensorOptions().device(device).dtype(at::kLong));
      auto spec = std::make_shared<Glm5NextVerifyInput>();
      spec->draft_token_num = width; spec->real_batch_size = n; forward.spec_info = spec;
      auto make_metadata = [&](int variant) {
        auto req = get(variant, "req").cpu(), map = get(variant, "mapping").cpu();
        forward.req_pool_indices_cpu.clear();
        std::vector<std::int64_t> slots;
        for (int64_t i=0; i<req.numel(); ++i) forward.req_pool_indices_cpu.push_back(req[i].item<int64_t>());
        for (int64_t i=0; i<map.numel(); ++i) slots.push_back(map[i].item<int64_t>());
        return make_glm5_next_forward_metadata(forward, slots, pool.capacity(), descriptor.convolution_length, n);
      };
      auto metadata = make_metadata(0);
      auto hidden = get(0, "hidden"), accept_index = get(0, "accept_index"), lens = get(0, "accept_lens");
      auto bases = get(0, "bases"), destinations = get(0, "destinations");
      const auto reset = [&](int variant) {
        auto next = make_metadata(variant);
        metadata.linear.cache_indices.copy_(next.linear.cache_indices);
        metadata.linear.query_start_loc.copy_(next.linear.query_start_loc);
        exact(metadata.linear.cache_indices, get(variant, "ids"), p+"working slots");
        exact(metadata.linear.intermediate_indices, get(variant, "intermediate"), p+"scratch rows");
        exact(metadata.linear.query_start_loc, get(variant, "cu"), p+"packed query starts"); checks += 3;
        hidden.copy_(get(variant, "hidden"));
        pool.kda_temporal_state(0).copy_(get(variant, "initial_state"));
        pool.kda_convolution_state(0).copy_(get(variant, "initial_conv"));
        pool.gdn_intermediate_temporal(0).fill_(-7);
        pool.gdn_intermediate_convolution_windows(0).fill_(-9);
        accept_index.copy_(get(variant, "accept_index")); lens.copy_(get(variant, "accept_lens"));
        bases.copy_(get(variant, "bases")); destinations.copy_(get(variant, "destinations"));
      };
      const auto run = [&] { return layer.forward(hidden, forward, metadata.linear, pool); };
      const auto check_forward = [&](const at::Tensor& output, int variant) {
        for (const auto& [name, tensor] : std::vector<std::pair<std::string, at::Tensor>>{
            {"output", output.narrow(0, 0, n*width)}, {"after_state", pool.kda_temporal_state(0)},
            {"after_conv", pool.kda_convolution_state(0)}, {"scratch", pool.gdn_intermediate_temporal(0)},
            {"windows", pool.gdn_intermediate_convolution_windows(0)}}) {
          exact(tensor, get(variant, name), p+name); ++checks;
        }
      };
      const auto commit = [&] {
        auto steps = verify_commit_steps(kernels, accept_index, lens, bases, width, 256);
        commit_verify_states(kernels, pool, metadata.linear.cache_indices, steps, destinations);
        return steps;
      };
      const auto check_commit = [&](const VerifyCommitSteps& steps, int variant) {
        exact(steps.last_correct, get(variant, "last"), p+"accepted step");
        exact(steps.track, get(variant, "track"), p+"prefix crossing step");
        exact(pool.kda_temporal_state(0), get(variant, "state"), p+"accepted/prefix recurrence");
        exact(pool.kda_convolution_state(0), get(variant, "conv"), p+"accepted/prefix convolution"); checks += 4;
      };
      for (int variant : {0, 1}) { reset(variant); check_forward(run(), variant); check_commit(commit(), variant); }
      c10::cuda::getCurrentCUDAStream(0).synchronize();
      const c10::cuda::CUDAStreamGuard stream(c10::cuda::getStreamFromPool(false, 0));
      reset(0); c10::cuda::getCurrentCUDAStream(0).synchronize();
      at::cuda::CUDAGraph graph;
      graph.capture_begin(); auto output = run(); graph.capture_end();
      for (int variant : {0, 1}) {
        reset(variant); graph.replay(); check_forward(output, variant);
        // EagleWorker commits after graph replay/acceptance, outside capture.
        check_commit(commit(), variant);
      }
      ++graphs;
    }
    if (index != 12) throw std::runtime_error("expected four TP shards and three verify widths");
    std::cout << "PASS " << checks << " exact target KDA verify-layer/metadata/commit checks; "
        << index << " cases, " << graphs << " changed-input/slot graphs\n";
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
