#include "qvac_grid/models/qwen3_vl/qwen3_vl_memory.h"
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>

#include <unistd.h>

#include "qvac_grid/model_executor/memory_defaults.h"
#include "qvac_grid/utils/json.h"

namespace {

void require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

// Header-only sparse safetensors fixture: exact Qwen3.8-27B visual shapes,
// without distributing weights or requiring a checkpoint/GPU for this test.
void write_vision_fixture(const std::filesystem::path& directory,
                          std::int64_t output_hidden = 5120) {
  std::ofstream(directory / "config.json") <<
      R"({"vision_config":{"num_heads":16,"hidden_size":1152,"depth":27}})";
  std::map<std::string, std::vector<std::int64_t>> shapes;
  for (int layer = 0; layer < 27; ++layer) {
    const std::string prefix = "model.visual.blocks." + std::to_string(layer) + ".";
    for (const std::string norm : {"norm1", "norm2"}) {
      shapes[prefix + norm + ".weight"] = {1152};
      shapes[prefix + norm + ".bias"] = {1152};
    }
    shapes[prefix + "attn.qkv.weight"] = {3456, 1152};
    shapes[prefix + "attn.qkv.bias"] = {3456};
    shapes[prefix + "attn.proj.weight"] = {1152, 1152};
    shapes[prefix + "attn.proj.bias"] = {1152};
    shapes[prefix + "mlp.linear_fc1.weight"] = {4304, 1152};
    shapes[prefix + "mlp.linear_fc1.bias"] = {4304};
    shapes[prefix + "mlp.linear_fc2.weight"] = {1152, 4304};
    shapes[prefix + "mlp.linear_fc2.bias"] = {1152};
  }
  shapes["model.visual.merger.linear_fc1.weight"] = {4608, 4608};
  shapes["model.visual.merger.linear_fc1.bias"] = {4608};
  shapes["model.visual.merger.linear_fc2.weight"] = {output_hidden, 4608};
  shapes["model.visual.merger.linear_fc2.bias"] = {output_hidden};
  shapes["model.visual.merger.norm.weight"] = {1152};
  shapes["model.visual.merger.norm.bias"] = {1152};
  shapes["model.visual.patch_embed.proj.weight"] = {1152, 3, 2, 16, 16};
  shapes["model.visual.patch_embed.proj.bias"] = {1152};
  shapes["model.visual.pos_embed.weight"] = {2304, 1152};
  std::ostringstream header, index;
  header << '{';
  index << "{\"weight_map\":{";
  std::uint64_t offset = 0;
  bool first = true;
  for (const auto& [name, shape] : shapes) {
    if (!first) { header << ','; index << ','; }
    first = false;
    index << '"' << name << "\":\"vision.safetensors\"";
    header << '"' << name << "\":{\"dtype\":\"BF16\",\"shape\":[";
    std::uint64_t bytes = 2;
    for (std::size_t i = 0; i < shape.size(); ++i) {
      if (i) header << ',';
      header << shape[i];
      bytes *= shape[i];
    }
    header << "],\"data_offsets\":[" << offset << ',' << offset + bytes << "]}";
    offset += bytes;
  }
  header << '}';
  index << "}}";
  std::ofstream(directory / "model.safetensors.index.json") << index.str();
  const auto text = header.str();
  {
    std::ofstream shard(directory / "vision.safetensors", std::ios::binary);
    const std::uint64_t size = text.size();
    for (int i = 0; i < 8; ++i) shard.put(static_cast<char>(size >> (8 * i)));
    shard << text;
  }
  std::filesystem::resize_file(directory / "vision.safetensors", 8 + text.size() + offset);
}

}  // namespace

int main() {
  const std::filesystem::path fixture =
      std::filesystem::current_path() /
      ("qvac_grid_memory_defaults_" + std::to_string(::getpid()));
  try {
    constexpr double h100_mib = 80.0 * 1024.0;
    const auto tp1 = qvac_grid::gpu_memory_tier(h100_mib, 1);
    const auto tp2 = qvac_grid::gpu_memory_tier(h100_mib, 2);
    const auto tp4 = qvac_grid::gpu_memory_tier(h100_mib, 4);
    const auto tp8 = qvac_grid::gpu_memory_tier(h100_mib, 8);
    require(
        tp1.chunked_prefill_size == 8192 && tp1.decode_graph_max_bs == 256 &&
            tp2.chunked_prefill_size == 8192 &&
            tp2.decode_graph_max_bs == 256 &&
            tp4.chunked_prefill_size == 8192 &&
            tp4.decode_graph_max_bs == 512 &&
            tp8.chunked_prefill_size == 8192 && tp8.decode_graph_max_bs == 512,
        "H100 TP memory tiers differ from upstream");
    const auto buckets = qvac_grid::generate_prefill_cuda_graph_batch_sizes(8192);
    require(qvac_grid::rope_cache_reserve_tokens(16384) == 16640 &&
                qvac_grid::rope_cache_reserve_tokens(1048576, 3, 4) == 1048960,
            "pinned context/speculative RoPE reservation differs");
    require(
        buckets.size() == 58 && buckets.front() == 4 && buckets.back() == 8192,
        "H100 prefill graph buckets differ from upstream");
    const auto fraction = [&](std::int64_t tp, std::int64_t decode_bs) {
      return qvac_grid::default_mem_fraction_static(
          {.gpu_mem_mib = h100_mib,
           .activation_tokens = 8192,
           .tp_size = tp,
           .pp_size = 1,
           .decode_graph_max_bs = decode_bs,
           .prefill_graph_buckets = static_cast<std::int64_t>(buckets.size())});
    };
    // The graph and activation reserve is larger than the 10 GiB floor for
    // this tier, and grows with the TP and decode-graph widths.
    require(std::abs(fraction(1, 256) - 0.830) < 1e-12 &&
                std::abs(fraction(2, 256) - 0.829) < 1e-12 &&
                std::abs(fraction(4, 512) - 0.819) < 1e-12 &&
                std::abs(fraction(8, 512) - 0.813) < 1e-12,
            "H100 mem_fraction_static defaults differ from upstream");

    // An explicit --max-running-requests caps the default decode graph width
    // before reserving memory (unset: no cap; server_memory_args_smoke covers
    // the parsed flags). Qwen3.5 vision_config has depth, not
    // num_hidden_layers: the memory defaults use 24 layers.
    const auto decode_max_bs = [](std::optional<std::int64_t> running,
                                   std::vector<std::int64_t> bs) {
      return qvac_grid::resolve_decode_cuda_graph_config(
          {.tier_max_bs = 256, .max_running_requests = running, .bs = std::move(bs)}).max_bs;
    };
    require(decode_max_bs(8, {}) == 8 && decode_max_bs(std::nullopt, {}) == 256 &&
                decode_max_bs(512, {}) == 256 && decode_max_bs(8, {1, 4, 16}) == 16,
            "upstream decode reserve precedence differs");
    const auto limited_fraction = qvac_grid::default_mem_fraction_static(
        {.gpu_mem_mib = 81559,
         .activation_tokens = 8192,
         .tp_size = 1,
         .pp_size = 1,
         .decode_graph_max_bs = decode_max_bs(8, {}),
         .prefill_graph_buckets = 58,
         .vision = qvac_grid::VisionTowerShape{24, 1152}});
    require(std::abs(limited_fraction - 0.7731040625) < 1e-12,
            "upstream concurrency-limited VLM memory fraction differs");
    qvac_grid::MemFractionInputs mla{
        .gpu_mem_mib = 81559, .activation_tokens = 8192, .tp_size = 4,
        .decode_graph_max_bs = 512, .prefill_graph_buckets = 58,
        .prefill_graph_uses_mla = true,
        .vision = qvac_grid::VisionTowerShape{24, 1024}};
    require(std::abs(qvac_grid::default_mem_fraction_static(mla) - 0.76475) < 1e-12,
            "upstream MLA prefill graph reserve differs");
    mla.prefill_graph_buckets = 1;
    require(std::abs(qvac_grid::default_mem_fraction_static(mla) - 0.76475) < 1e-12,
            "MLA reserve must not scale with bucket count");
    mla.prefill_graph_buckets = 0;
    require(std::abs(qvac_grid::default_mem_fraction_static(mla) - 0.7828) < 1e-12,
            "disabled MLA prefill graphs still reserve memory");

    // All pool configurators consume the same post-load budget: real weights
    // are already charged by free memory, and storage charged as resident but
    // never loaded exactly once.
    qvac_grid::KvTokenBudgetInputs profile{
        .pre_model_load_available_bytes = 80LL << 30,
        .available_bytes = 60LL << 30,
        .mem_fraction_static = 0.75,
        .multimodal = true,
        .omitted_resident_bytes = 3LL << 30};
    require(std::abs(qvac_grid::default_rest_memory_gib(profile) -
                     (37.0 - 100.0 / 1024.0)) < 1e-12,
            "resident weight charge or VLM reserve omitted/doubled");
    require(qvac_grid::profile_available_memory_gib(profile) ==
                qvac_grid::default_rest_memory_gib(profile),
            "serving profile changed the upstream budget");
    profile.available_bytes = 23LL << 30;
    for (const bool multimodal : {false, true}) {
      profile.multimodal = multimodal;
      bool rejected_profile = false;
      try { (void)qvac_grid::profile_available_memory_gib(profile); }
      catch (const std::runtime_error& error) {
        const std::string message = error.what();
        rejected_profile = message.find(multimodal ? "shortfall=104857600 bytes" :
                                                     "shortfall=0 bytes") != std::string::npos &&
            message.find("pre_load_free=85899345920") != std::string::npos &&
            message.find("post_load_free=24696061952") != std::string::npos;
      }
      require(rejected_profile, "non-positive serving profile omitted its shortfall/inputs");
    }

    std::filesystem::create_directory(fixture);
    {
      std::ofstream config(fixture / "config.json");
      config << R"({"language_model_only":true,"vision_config":{"num_hidden_layers":32,"hidden_size":1280}})";
    }
    require(!qvac_grid::checkpoint_vision_tower_shape(fixture).has_value(),
            "language-only checkpoint retained a vision tower");
    require(qvac_grid::checkpoint_vision_tower_bytes(fixture) == 0,
            "language-only checkpoint charged vision weights");
    {
      std::ofstream config(fixture / "config.json");
      config << R"({"language_model_only":false,"vision_config":{"num_hidden_layers":32,"hidden_size":1280}})";
    }
    const auto vision = qvac_grid::checkpoint_vision_tower_shape(fixture);
    require(vision.has_value() && vision->num_hidden_layers == 32 &&
                vision->hidden_size == 1280,
            "multimodal checkpoint lost its vision tower shape");
    require(!qvac_grid::checkpoint_vision_tower_shape(qvac_grid::json::parse(
                R"({"vision_n_layers":32,"vision_dim":1024})")).has_value(),
            "normalized flat vision config invented a nested VLM adjustment");
    require(!qvac_grid::checkpoint_vision_tower_shape(qvac_grid::json::parse(
                R"({"vision_config":null})")).has_value(),
            "null vision config retained a VLM adjustment");
    write_vision_fixture(fixture);
    require(qvac_grid::checkpoint_vision_tower_bytes(fixture, 1) == 921460192,
            "Qwen3.8-27B TP1 visual bytes differ from checkpoint");
    require(qvac_grid::checkpoint_vision_tower_bytes(fixture, 2) == 462694768,
            "Qwen3.8-27B TP2 visual bytes differ from upstream module sharding");
    bool rejected = false;
    try { (void)qvac_grid::checkpoint_vision_tower_bytes(fixture, 3); }
    catch (const std::runtime_error&) { rejected = true; }
    require(rejected, "vision TP with indivisible heads was accepted");
    // Qwen4Exp uses the same tower with a 2560-wide merger output.
    write_vision_fixture(fixture, 2560);
    require(qvac_grid::checkpoint_vision_tower_bytes(fixture, 1) == 897862112 &&
                qvac_grid::checkpoint_vision_tower_bytes(fixture, 2) == 450893168,
            "Qwen4Exp vision residency differs from inherited Qwen3VL sharding");
    std::filesystem::remove_all(fixture);
    std::cout << "h100_tp1_tp2_tp4_tp8=true\n"
              << "prefill_graph_buckets=" << buckets.size() << "\n"
              << "mem_fraction_static=0.830,0.829,0.819,0.813\n"
              << "language_model_only_vision_charge=0\n"
              << "status=pass\n";
    return 0;
  } catch (const std::exception& error) {
    std::error_code ignored;
    std::filesystem::remove_all(fixture, ignored);
    std::cerr << error.what() << '\n';
    return 1;
  }
}
