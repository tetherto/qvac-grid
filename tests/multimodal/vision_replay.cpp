#include "qvac_grid/models/qwen3_vl/qwen3_vl_memory.h"
#include "qvac_grid/models/qwen3_vl/qwen3_vl_vision.h"
#include "qvac_grid/model_executor/memory_defaults.h"
#include "qvac_grid/distributed/nccl_group.h"
#include "qvac_grid/distributed/collective_topology.h"
#include "qvac_grid/distributed/custom_all_reduce_dispatch.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/models/qwen3_vl/qwen_vl_processor.h"
#include "qvac_grid/model_loader/safetensors.h"
#include <ATen/Parallel.h>
#include <c10/cuda/CUDAGuard.h>
#include <chrono>
#include <cstring>
#include <fstream>
#include <iostream>

using namespace qvac_grid;
namespace {
void require(bool ok, const std::string& message) { if (!ok) throw std::runtime_error(message); }
json::Value read(const std::filesystem::path& p) {
  std::ifstream f(p); require(bool(f), "missing fixture: " + p.string());
  return json::parse(std::string(std::istreambuf_iterator<char>(f), {}));
}
at::Tensor tensor(const SafetensorsFile& file, const std::string& name, const at::Device& device) {
  const auto& t = file.tensor(name);
  auto type = t.dtype == "U8" ? at::kByte : t.dtype == "BF16" ? at::kBFloat16 : t.dtype == "F32" ? at::kFloat :
              t.dtype == "I32" ? at::kInt : at::kLong;
  auto h = at::empty(t.shape, at::TensorOptions().dtype(type));
  const auto bytes = file.data(name);
  require(bytes.size() == h.nbytes(), "fixture byte count: " + name);
  std::memcpy(h.data_ptr(), bytes.data(), bytes.size()); return h.to(device);
}
void exact(const at::Tensor& a, const at::Tensor& b, const std::string& field) {
  require(a.sizes() == b.sizes() && a.scalar_type() == b.scalar_type(), field + " shape/dtype");
  if (!at::equal(a, b)) throw std::runtime_error(field + " mismatch: max_abs=" +
      std::to_string((a.to(at::kFloat) - b.to(at::kFloat)).abs().max().item<double>()));
  std::cout << "EXACT " << field << '\n';
}
void self_test() {
  Qwen3VLVisionConfig c{32, 4, 64, 24, 2, 2, 2, 3, 2, 16, "silu", {0}};
  c.validate({1, 2});
  Qwen3VLMoeVisionModel m(c, at::kCPU, {});
  require(m.omitted_resident_bytes(4096, 0, 0) == 0,
      "resident vision RoPE covers short language context");
  require(m.omitted_resident_bytes(16384, 0, 0) == 135168,
      "vision RoPE expansion uses language context and actual head geometry");
  require(m.omitted_resident_bytes(16384, 3, 4) == 137216,
      "vision RoPE includes upstream speculative margin/alignment");
  const auto reduce = [](at::Tensor x) { return x; };
  for (auto& [name, p] : m.weights().parameters) p->data.zero_();
  auto pixels = at::zeros({16, 24}, at::kBFloat16);
  auto p = m.prepare(pixels, {{1, 4, 4}}, reduce);
  require(p.positions.sizes() == at::IntArrayRef({16, 32}), "position shape");
  require(p.cos.sizes() == at::IntArrayRef({16, 4}), "rotary shape");
  require(m.weights().parameters.contains("visual.deepstack_merger_list.0.norm.weight"), "DeepStack ownership");
  int rejected = 0;
  const auto rejects = [&](auto fn) { try { fn(); } catch (const std::exception&) { ++rejected; } };
  rejects([&] { m.prepare(pixels, {}, reduce); });
  rejects([&] { m.prepare(pixels, {{1, 3, 4}}, reduce); });
  rejects([&] { m.prepare(pixels, {{1, 4, 8}}, reduce); });
  rejects([&] { m.prepare(pixels, {{1, 4, 4}}, {}); });
  rejects([&] { m.forward(p, reduce); });
  rejects([&] { c.validate({0, 3}); });
  require(rejected == 6, "missing vision refusal");
  std::cout << "PASS vision config/DeepStack ownership/metadata and 6 explicit refusals\n";
}
}  // namespace
int main(int argc, char** argv) {
  try {
    at::set_num_threads(1);
    if (argc == 2 && std::string_view(argv[1]) == "--self-test") { self_test(); return 0; }
    const bool weights = argc == 5 && std::string_view(argv[1]) == "--weights";
    // --nccl: the model's runtime reduces its TP group over NCCL (its package
    // carries no custom all-reduce).
    const bool nccl = argc == 7 && std::string_view(argv[6]) == "--nccl";
    const bool replay = (argc == 6 || nccl) && std::string_view(argv[1]) == "--gpu";
    if (!weights && !replay) throw std::invalid_argument(
        "usage: vision_replay --self-test | --weights MODEL TP RANK | --gpu MODEL FIXTURE MANIFEST RANK [--nccl]");
    const auto model = std::filesystem::path(argv[2]);
    const auto rank = std::stoi(argv[weights ? 4 : 5]);
    const auto world = weights ? std::stoi(argv[3]) : std::stoi(std::getenv("QVAC_GRID_TP_WORLD_SIZE"));
    const at::Device device = weights ? at::Device(at::kCPU) : at::Device(at::kCUDA, rank);
    std::optional<c10::cuda::CUDAGuard> guard;
    if (!weights) guard.emplace(device);
    std::shared_ptr<AotKernelPackage> package;
    std::unique_ptr<PackageKernels> kernels;
    if (!weights) {
      package = std::make_shared<AotKernelPackage>(KernelManifest::from_file(argv[4]),
          std::filesystem::path(argv[4]).parent_path());
      kernels = std::make_unique<PackageKernels>(package, rank);
    }
    auto config = Qwen3VLVisionConfig::from_model_directory(model);
    require(config.has_value(), "vision checkpoint required");
    Qwen3VLMoeVisionModel visual(*config, device, {rank, world}, kernels.get());
    TorchCheckpoint checkpoint(model); visual.load_weights(checkpoint);
    if (weights) {
      std::int64_t bytes = 0;
      for (const auto& [name, p] : visual.weights().parameters) {
        const auto t = p->data.contiguous(); bytes += t.nbytes();
        std::cout << name << ' ' << t.nbytes() << ' '
          << sha256_hex(std::string_view(static_cast<const char*>(t.const_data_ptr()), t.nbytes()))
          << ' ' << c10::toString(t.scalar_type());
        for (auto d : t.sizes()) std::cout << ' ' << d;
        std::cout << '\n';
      }
      require(bytes == checkpoint_vision_tower_bytes(model, world), "resident parameter byte accounting");
      return 0;
    }
    const auto& manifest = package->manifest();
    const auto architecture = read(model / "config.json").at("architectures").array().at(0).string();
    package->preflight(architecture, manifest.target(), world);
    visual.prepare_attention(*package, {.architecture = architecture, .sm_target = manifest.target(),
        .tensor_parallel_size = world});
    auto group = std::make_shared<NcclGroup>(std::vector<int>{rank}, "", nullptr, 1, config->hidden_size, true);
    if (world > 1 && !nccl) dispatch_custom_allreduce(*group, *package, *kernels,
        collective_group_devices(*group), false, "vision component collective");
    const VisionReduce reduce = [group](at::Tensor x) {
      std::vector<at::Tensor> values{x}; group->all_reduce_sum(values); return values.front();
    };
    const auto dir = std::filesystem::path(argv[3]);
    SafetensorsFile f((dir / ("rank" + std::to_string(rank) + ".safetensors")).string());
    const auto cases = read(dir / "cases.json");
    QwenVLImageProcessor processor(QwenVLProcessorConfig::load(model));
    for (const auto& c : cases.array()) {
      const auto name = c.at("name").string();
      const auto get = [&](const char* suffix) { return tensor(f, name + "." + suffix, device); };
      VisionGrid grid;
      for (const auto& g : c.at("grid").array()) grid.push_back({g.array()[0].integer(), g.array()[1].integer(), g.array()[2].integer()});
      auto pixels = get("pixels");
      std::vector<at::Tensor> images, native_pixels;
      for (std::size_t i = 0; i < grid.size(); ++i)
        images.push_back(tensor(f, name + ".image" + std::to_string(i), at::kCPU));
      const auto artifacts = processor.prepare_artifact_batch(images);
      require(artifacts.size() == grid.size(), name + " processor item count");
      for (std::size_t i = 0; i < artifacts.size(); ++i) {
        const auto& feature = artifacts[i].feature;
        auto data = at::empty(feature.shape, at::kFloat);
        std::memcpy(data.data_ptr(), feature.data.data(), feature.data.size());
        native_pixels.push_back(std::move(data));
        const auto& g = artifacts[i].model_specific_data.at("image_grid_thw");
        require(g.data.size() == sizeof(std::int64_t) * 3 &&
            std::memcmp(g.data.data(), grid[i].data(), g.data.size()) == 0, name + " processor grid");
      }
      exact(at::cat(native_pixels).to(device), pixels, name + " processor pixels");
      auto p = visual.prepare(pixels, grid, reduce);
      exact(p.positions, get("positions"), name + " positions");
      exact(p.cos, get("cos"), name + " cos"); exact(p.sin, get("sin"), name + " sin");
      auto patch = visual.patch_embed(p.patches);
      exact(patch, get("patch"), name + " patch");
      auto x = (patch + p.positions).unsqueeze(1);
      x = visual.block(0, x, p, reduce);
      exact(x, get("block0"), name + " block0");
      exact(visual.merge(x, reduce), get("merger0"), name + " merger0");
      exact(visual.forward(p, reduce), get("tower"), name + " tower");
    }
    group->shutdown();
    std::cout << "PASS Qwen3VL TP" << world << " rank " << rank << " component replay\n";
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
