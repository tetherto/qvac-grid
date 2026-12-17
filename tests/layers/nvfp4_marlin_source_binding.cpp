// ModelOpt NVFP4 Marlin experts bound from a model's checkpoint weight source:
// whole local experts in the checkpoint layout, gate before up, loaded either
// by the model's parameter registry or standalone, repacked once, and the
// registry rebound to the prepared tensors; and the block-FP8 method of the
// export's MTP draft experts. CPU only; the Marlin kernels are recording fakes.
#include "qvac_grid/layers/moe/checkpoint_weights.h"
#include "qvac_grid/layers/moe/quant_methods.h"
#include "qvac_grid/layers/quantization/modelopt_quant.h"
#include "qvac_grid/layers/quantization/nvfp4_marlin.h"
#include "qvac_grid/model_loader/model_weights.h"
#include "qvac_grid/utils/json.h"

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

#include <unistd.h>

using namespace qvac_grid;
namespace {
void require(bool yes, const std::string& message) {
  if (!yes) throw std::runtime_error(message);
}

void write_safetensors(const std::filesystem::path& path,
                       const std::vector<std::pair<std::string, at::Tensor>>& tensors) {
  std::string header = "{", data;
  for (const auto& [name, tensor] : tensors) {
    const auto value = tensor.contiguous();
    const char* dtype = value.scalar_type() == at::kByte ? "U8"
        : value.scalar_type() == at::kFloat8_e4m3fn ? "F8_E4M3" : "F32";
    std::string shape;
    for (const auto size : value.sizes())
      shape += (shape.empty() ? "" : ",") + std::to_string(size);
    const auto begin = data.size();
    data.append(static_cast<const char*>(value.data_ptr()), value.nbytes());
    header += (header.size() > 1 ? "," : "") + std::string("\"") + name +
        "\":{\"dtype\":\"" + dtype + "\",\"shape\":[" + shape + "],\"data_offsets\":[" +
        std::to_string(begin) + "," + std::to_string(data.size()) + "]}";
  }
  header += "}";
  header.append((8 - header.size() % 8) % 8, ' ');
  const std::uint64_t length = header.size();
  std::ofstream out(path, std::ios::binary);
  for (int byte = 0; byte < 8; ++byte) out.put(static_cast<char>((length >> (8 * byte)) & 0xff));
  out << header << data;
  require(static_cast<bool>(out), "cannot write " + path.string());
}

constexpr std::int64_t experts = 4, local = 2, first = 2, h = 128, i = 64;
const std::string prefix = "model.layers.0.mlp.";
const std::vector<std::string> projections{"gate_proj", "up_proj", "down_proj"};

// Expert x projection p stores byte 4x+p; gate/up global scale .5(x+1), down .25(x+1).
std::uint8_t tag(std::int64_t expert, std::size_t projection) {
  return static_cast<std::uint8_t>(4 * expert + projection);
}

struct Recorder {
  std::vector<int> repacked;
  int gemms = 0, atomic = 0, fast = 0;
};

MarlinMoeKernels kernels(Recorder& r) {
  MarlinMoeKernels k;
  k.marlin_repack = [&r](const at::Tensor& w, int64_t sk, int64_t sn) {
    r.repacked.push_back(w.contiguous().view(at::kByte).flatten()[0].item<std::uint8_t>());
    return at::zeros({sk / 16, sn * 2}, at::kInt);
  };
  k.moe_align_single_token = [](const at::Tensor&, int64_t, at::Tensor& s, at::Tensor& ids,
                                at::Tensor& count) { s.zero_(); ids.zero_(); count.fill_(2); };
  k.moe_align_block_size = [](const at::Tensor&, int64_t, int64_t, at::Tensor&, at::Tensor&,
                              at::Tensor&, at::Tensor&, bool, bool, bool) {};
  k.marlin_moe_gemm = [&r](const MarlinMoeGemmCall& call) {
    ++r.gemms;
    r.atomic += call.use_atomic_add;
    call.c.fill_(1);
  };
  k.silu_and_mul = [&r](const at::Tensor&, at::Tensor& y) { ++r.fast; y.fill_(1); };
  // Expert parallelism prepares packed prefill; decode (no forward context)
  // never packs.
  k.prepare_packed_prefill = [](const MoeRunnerConfig&) {};
  k.packed_sum = [](const at::Tensor&, const at::Tensor&, const at::Tensor&, double, const at::Tensor&) {
    throw std::runtime_error("decode must not pack expert rows");
  };
  k.moe_sum_reduce = [](const at::Tensor& x, double scale) {
    require(scale == 1.0, "Qwen-style experts have no routed scaling");
    return (x.to(at::kFloat).sum(1) * scale).to(x.scalar_type());
  };
  return k;
}

std::unique_ptr<FusedMoE> bind(TorchCheckpoint& checkpoint, ModelWeights* registry,
                               int capability, Recorder& recorder) {
  MoeRunnerConfig c;
  c.num_experts = experts;
  c.num_local_experts = local;
  c.hidden_size = h;
  c.intermediate_size_per_partition = i;
  c.top_k = 2;
  MoeMethodConfig b;
  b.runner_backend = "auto";
  b.capability = capability;
  b.source.emplace(MoeWeightSource{checkpoint, prefix, "", at::Device(at::kCPU), first,
                                   nullptr, 1, registry});
  b.marlin = kernels(recorder);
  b.num_sms = 132;
  ModelOptFp4Config quant(true, std::nullopt, 16, {}, {});
  return std::make_unique<FusedMoE>(c, &quant, prefix + "experts", std::move(b),
                                    at::tensor({-1, -1, 0, 1}, at::kInt));
}

void check_prepared(FusedMoE& layer, Recorder& r) {
  require(r.repacked == std::vector<int>{tag(2, 0), tag(3, 0), tag(2, 2), tag(3, 2)},
          "only local experts repacked, gate rows first");
  require(at::equal(layer.w13_weight_scale_2,
                    nvfp4_marlin_process_global_scale(at::tensor({1.5f, 2.f}).to(at::kBFloat16))),
          "gate/up global scale of local experts");
  require(at::equal(layer.w2_weight_scale_2,
                    nvfp4_marlin_process_global_scale(at::tensor({.75f, 1.f}).to(at::kBFloat16))),
          "down global scale of local experts");
  auto x = at::ones({1, h}, at::kBFloat16);
  layer.forward(x, {at::ones({1, 2}), at::tensor({2, 3}, at::kInt).view({1, 2}), {}});
  require(r.gemms == 2 && r.fast == 1, "fused_marlin_moe without a clamp limit");
}
}  // namespace

int main() {
  try {
    const auto directory = std::filesystem::temp_directory_path() /
        ("qvac_grid_nvfp4_marlin_source_" + std::to_string(getpid()));
    std::filesystem::create_directories(directory);
    // Removed after every checkpoint mapping is released (NFS keeps open
    // files until then).
    struct Cleanup {
      std::filesystem::path path;
      ~Cleanup() { std::error_code ignored; std::filesystem::remove_all(path, ignored); }
    } cleanup{directory};
    std::vector<std::pair<std::string, at::Tensor>> tensors;
    for (std::int64_t x = 0; x < experts; ++x)
      for (std::size_t p = 0; p < projections.size(); ++p) {
        const bool down = p == 2;
        const auto rows = down ? h : i, cols = down ? i : h;
        const auto name = prefix + "experts." + std::to_string(x) + "." + projections[p] + ".";
        tensors.emplace_back(name + "weight", at::full({rows, cols / 2}, tag(x, p), at::kByte));
        tensors.emplace_back(name + "weight_scale",
                             at::ones({rows, cols / 16}).to(at::kFloat8_e4m3fn));
        tensors.emplace_back(name + "weight_scale_2", at::full({}, (down ? .25f : .5f) * (x + 1)));
        tensors.emplace_back(name + "input_scale", at::full({}, 1.f));
      }
    write_safetensors(directory / "model.safetensors", tensors);
    TorchCheckpoint checkpoint(directory);

    // Standalone: the method loads its own experts. SM90 reduces BF16 with
    // atomic adds.
    Recorder standalone;
    auto layer = bind(checkpoint, nullptr, 90, standalone);
    layer->process_weights_after_loading();
    check_prepared(*layer, standalone);
    require(standalone.atomic == 2, "BF16 atomic add on compute capability 9.0");

    // Model registry: the model's loader fills the experts, and preparation
    // rebinds every expert parameter to the prepared tensor.
    Recorder model;
    ModelWeights registry;
    auto registered = bind(checkpoint, &registry, 80, model);
    for (const auto* suffix : {"w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale",
                               "w13_weight_scale_2", "w2_weight_scale_2", "w13_input_scale",
                               "w2_input_scale"})
      require(registry.parameters.contains(prefix + "experts." + suffix),
              std::string("registry lacks ") + suffix);
    load_expert_checkpoint(registry, checkpoint, prefix);
    registered->process_weights_after_loading();
    check_prepared(*registered, model);
    require(model.atomic == 0, "no BF16 atomic add before compute capability 9.0");
    for (const auto& [suffix, tensor] : std::vector<std::pair<std::string, at::Tensor*>>{
             {"w13_weight", &registered->w13_weight}, {"w2_weight", &registered->w2_weight},
             {"w13_weight_scale", &registered->w13_weight_scale},
             {"w2_weight_scale", &registered->w2_weight_scale},
             {"w13_weight_scale_2", &registered->w13_weight_scale_2},
             {"w2_weight_scale_2", &registered->w2_weight_scale_2}})
      require(registry.parameters.at(prefix + "experts." + suffix)->data.is_same(*tensor),
              "registry keeps a checkpoint-layout copy of " + suffix);

    // MIXED_PRECISION exports keep the MTP draft experts in block FP8
    // (FP8_PB_WO): Fp8MoEMethod(fp8_block_config).
    const auto mixed = [](int block) {
      return ModelOptMixedPrecisionConfig::from_config(json::parse(
          R"({"quant_method":"modelopt","quant_algo":"MIXED_PRECISION","quantized_layers":{)"
          R"("model.layers.0.mlp.experts":{"quant_algo":"NVFP4","group_size":16},)"
          R"("mtp.layers.0.mlp.experts":{"quant_algo":"FP8_PB_WO","group_size":)" +
          std::to_string(block) + "}}}"));
    };
    auto draft = mixed(128)->get_quant_method(*layer, "mtp.layers.0.mlp.experts");
    require(dynamic_cast<Fp8MoEMethod*>(draft.get()) != nullptr,
            "block-FP8 MTP experts must select Fp8MoEMethod");
    bool unported = false;
    try { (void)mixed(64)->get_quant_method(*layer, "mtp.layers.0.mlp.experts"); }
    catch (const std::invalid_argument&) { unported = true; }
    require(unported, "block-FP8 experts the Triton runner does not cover must be refused");
    std::cout << "PASS NVFP4 Marlin checkpoint-source binding; block-FP8 MTP experts\n";
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
