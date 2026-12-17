#include "qvac_grid/layers/rotary_embedding.h"
#include "qvac_grid/model_loader/torch_checkpoint.h"
#include "qvac_grid/models/qwen3_5/qwen3_5_config.h"
#include <ATen/Parallel.h>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>

using namespace qvac_grid;
namespace {
void require(bool ok, const std::string& message) {
  if (!ok) throw std::runtime_error(message);
}
void same(const at::Tensor& a, const at::Tensor& b, const std::string& name) {
  require(a.sizes() == b.sizes() && a.scalar_type() == b.scalar_type() &&
          std::memcmp(a.contiguous().const_data_ptr(), b.contiguous().const_data_ptr(), a.nbytes()) == 0,
          "byte mismatch: " + name);
}
}
int main(int argc, char** argv) {
  if (argc != 2) return 2;
  try {
    at::set_num_threads(1);
    std::filesystem::path dir(argv[1]);
    std::ifstream file(dir / "cases.json");
    std::stringstream text; text << file.rdbuf();
    const auto cases = json::parse(text.str());
    TorchCheckpoint tensors(dir);
    int passed = 0, refused = 0, legacy = 0;
    for (const auto& c : cases.array()) {
      const auto& k = c.at("kwargs");
      RotaryEmbeddingOptions o;
      if (c.object().contains("device")) o.device = at::Device(c.at("device").string());
      o.head_size = k.at("head_size").integer(); o.rotary_dim = k.at("rotary_dim").integer();
      o.max_position = k.at("max_position").integer(); o.base = k.at("base").number();
      if (k.object().contains("rope_scaling")) o.rope_scaling = k.at("rope_scaling");
      if (k.object().contains("partial_rotary_factor")) o.partial_rotary_factor = k.at("partial_rotary_factor").number();
      if (k.object().contains("is_neox_style")) o.is_neox_style = k.at("is_neox_style").boolean();
      if (k.object().contains("dual_chunk_attention_config")) o.dual_chunk_attention_config = k.at("dual_chunk_attention_config");
      if (c.object().contains("refuse")) {
        bool rejected = false;
        try { (void)get_rope(o); } catch (const std::invalid_argument& e) {
          rejected = std::string(e.what()).find(c.at("refuse").string()) != std::string::npos;
        }
        require(rejected, "missing named refusal: " + c.at("refuse").string()); ++refused; continue;
      }
      if (c.object().contains("model_dir")) {
        const auto config = Qwen3_5TextConfig::from_model_directory(dir / c.at("model_dir").string());
        o.head_size = config.head_dim; o.rotary_dim = config.head_dim;
        o.max_position = config.max_position_embeddings; o.base = config.rope_theta;
        o.rope_scaling = config.rope_scaling; o.partial_rotary_factor = config.partial_rotary_factor;
      }
      const auto id = c.at("id").string();
      auto rope = get_rope(o);
      require(rope->class_name() == c.at("class_name").string(), "class mismatch " + id);
      same(rope->cos_sin_cache.cpu(), tensors.load(id + ".cache"), id + " cache");
      require(rope->axis_map.defined() == c.at("axis").boolean(), "axis presence " + id);
      if (rope->axis_map.defined()) same(rope->axis_map, tensors.load(id + ".axis"), id + " axis");
      require(get_rope(o) == rope, "live cache identity");
      // Rebuild the MRoPE tables directly as an independent regression oracle.
      if (rope->class_name() == "MRotaryEmbedding") {
        const auto dim = rope->options.rotary_dim;
        const auto f32 = at::TensorOptions().dtype(at::kFloat);
        auto inv = 1.0 / at::pow(o.base, at::arange(0, dim, 2, f32) / double(dim));
        auto f = at::einsum("i,j -> ij", {at::arange(o.max_position, f32), inv});
        same(rope->cos_sin_cache.cpu(), at::cat({f.cos(), f.sin()}, -1), "legacy tables");
        const auto& scaling = o.rope_scaling;
        if (!scaling.at("mrope_section").is_null() &&
            !scaling.at("mrope_section").array().empty() &&
            (!scaling.object().contains("mrope_interleaved_glm") || !scaling.at("mrope_interleaved_glm").boolean())) {
          std::vector<std::int64_t> section, axes;
          for (const auto& n : scaling.at("mrope_section").array()) section.push_back(n.integer());
          if (section[0] + section[1] + section[2] == dim / 2) {
            if (scaling.at("mrope_interleaved").boolean()) {
              axes.assign(dim / 2, 0);
              for (std::int64_t axis : {1, 2})
                for (std::int64_t lane = axis; lane < std::min(3 * section[axis], dim / 2); lane += 3)
                  axes[lane] = axis;
            } else {
              for (std::int64_t axis = 0; axis < 3; ++axis)
                for (std::int64_t n = 0; n < section[axis]; ++n) axes.push_back(axis);
            }
            same(rope->axis_map, at::tensor(axes, at::kLong), "legacy axes");
          }
        }
        ++legacy;
      }
      if (c.object().contains("extend_to")) {
        const auto before = rope->cos_sin_cache.clone();
        const auto position = c.at("extend_to").integer();
        rope->ensure_cos_sin_cache_length(position);
        same(rope->cos_sin_cache.cpu(), tensors.load(id + ".extended"), id + " extended cache");
        same(rope->cos_sin_cache.narrow(0, 0, before.size(0)), before, "retained prefix");
        const auto* data = rope->cos_sin_cache.const_data_ptr();
        rope->ensure_cos_sin_cache_length(position);
        require(data == rope->cos_sin_cache.const_data_ptr(), "repeat reservation reallocates");
        require(rope->omitted_resident_bytes(position + 1 - 256, 0, 0) == 0,
                "resident rows charged twice");
      }
      // A dead buffer must not be returned to the next model.
      rope->cos_sin_cache = at::empty({0});
      auto rebuilt = get_rope(o);
      require(rebuilt != rope, "dead cache retained");
      same(rebuilt->cos_sin_cache.cpu(), tensors.load(id + ".cache"), "rebuilt " + id);
      rebuilt->cos_sin_cache = at::empty({1}, at::TensorOptions().device(at::kMeta));
      require(get_rope(o) != rebuilt, "meta cache retained");
      ++passed;
    }
    std::cout << "PASS " << passed << " byte-identical cases, " << refused
              << " named refusals, " << legacy << " legacy table comparisons; live/dead cache checked\n";
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
