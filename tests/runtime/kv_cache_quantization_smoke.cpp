#include "qvac_grid/model_loader/model_weights.h"
#include "qvac_grid/layers/quantization/modelopt_quant.h"
#include "qvac_grid/layers/radix_attention.h"
#include "qvac_grid/layers/vocab_parallel_embedding.h"
#include <iostream>
#include <stdexcept>

using namespace qvac_grid;
int main() {
  try {
    // The NextN head prefix is distinct from the target's excluded lm_head.
    // Resolve through the same shared vocabulary/quantization components.
    ModelOptFp4Config vocabulary_quant(true, "auto", 16, {"lm_head"}, {});
    vocabulary_quant.set_linear_backend("marlin");
    VocabParallelOptions vocabulary{.quant_config = &vocabulary_quant, .prefix = "lm_head",
        .device = at::Device(at::kMeta)};
    ParallelLMHead target_head(128, 128, vocabulary);
    vocabulary.prefix = "model.shared_head.head";
    ParallelLMHead draft_head(128, 128, vocabulary);
    if (target_head.param("weight").data.scalar_type() != at::kBFloat16 ||
        draft_head.param("weight").data.scalar_type() != at::kByte ||
        draft_head.param("weight_scale").data.scalar_type() != at::kFloat8_e4m3fn)
      throw std::runtime_error("target exclusion incorrectly applied to NextN vocabulary");
    ModelOptFp4Config config(true, "auto", 16, {}, {});
    ModelOptFp4Config disabled(true, std::nullopt, 16, {}, {});
    for (int mode = 0; mode < 5; ++mode) {
      ModelWeights weights;
      RadixAttention layer(2, 8, .5, 1, 0);
      layer.initialize_quantization(weights, mode == 0 ? &disabled : &config, "attn", at::kCPU);
      if (mode == 0) {
        if (layer.k_scale.defined() || !weights.parameters.empty())
          throw std::runtime_error("unquantized attention allocated KV scales");
        continue;
      }
      if (weights.parameters.size() != 2 || layer.k_scale.dim() != 0 ||
          layer.k_scale.item<float>() != -1 || layer.v_scale.item<float>() != -1)
        throw std::runtime_error("KV scale registration/default differs from the pin");
      if (mode >= 2) layer.k_scale.fill_(2);
      if (mode == 3) layer.v_scale.fill_(3);
      if (mode == 4) { layer.k_scale.fill_(-1); layer.v_scale.fill_(3); }
      bool model_post_load = false;
      weights.post_load_weights.push_back([&] {
        if (layer.k_scale_float) throw std::runtime_error("quant processing preceded model post-load");
        model_post_load = true;
      });
      bool rejected = false;
      try { weights.finish({}); }
      catch (const std::invalid_argument&) { rejected = true; }
      if (!model_post_load) throw std::runtime_error("model post-load callback omitted");
      if (mode == 4) {
        if (!rejected) throw std::runtime_error("v-only checkpoint scale accepted");
        continue;
      }
      const float k = mode == 1 ? 1 : 2, v = mode == 3 ? 3 : k;
      if (rejected || layer.k_scale.item<float>() != k || layer.v_scale.item<float>() != v ||
          layer.k_scale_float != k || layer.v_scale_float != v)
        throw std::runtime_error("KV checkpoint scale resolution differs from the pin");
    }
    // The FP8 KV write skips set_kv_buffer's division by a unit scale: for
    // every non-NaN BF16 value, x / 1.0f rounds back to x, so the cast sees
    // the same input.
    {
      auto bits = at::arange(65536, at::TensorOptions().dtype(at::kInt)).to(at::kShort);
      auto values = bits.view(at::kBFloat16);
      const auto finite = values.isnan().logical_not();
      const auto unit = at::ones({}, at::TensorOptions().dtype(at::kFloat));
      const auto divided = values / unit;
      if (divided.scalar_type() != at::kBFloat16 ||
          !at::equal(divided.view(at::kShort).masked_select(finite), bits.masked_select(finite)) ||
          !at::equal(divided.to(at::kFloat8_e4m3fn).view(at::kByte).masked_select(finite),
                     values.to(at::kFloat8_e4m3fn).view(at::kByte).masked_select(finite)))
        throw std::runtime_error("division by a unit KV scale changes a BF16 value");
    }
    std::cout << "KV scale residency, loading, unit defaults, single-scale duplication and "
                 "unit-scale FP8 writes pass\n";
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
