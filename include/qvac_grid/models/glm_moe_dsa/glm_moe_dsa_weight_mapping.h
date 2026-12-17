#pragma once

#include <cstdint>
#include <string>
#include <string_view>

namespace qvac_grid {

// DeepseekV2WeightLoaderMixin.do_load_weights name routing for
// GlmMoeDsaForCausalLM / GlmMoeDsaForCausalLMNextN. Pure string logic (no
// tensors) so the complete checkpoint index can be audited on a CPU.
struct GlmMoeDsaMappingOptions {
  std::int64_t num_hidden_layers = 0;
  std::int64_t n_routed_experts = 0;
  // install_shared_experts_fusion_decision: 1 for the target, 0 for NEXTN.
  std::int64_t num_fused_shared_experts = 0;
  // GlmMoeDsaForCausalLMNextN: load only model.layers.<num_hidden_layers>.*
  bool nextn = false;
};

struct GlmMoeDsaWeightRoute {
  enum class Kind {
    Skip,              // not this model's tensor (see reason)
    Direct,            // parameter <- tensor (shared loader, no shard id)
    Stacked,           // gate_up_proj <- gate_proj (0) | up_proj (1)
    Expert,            // FusedMoE w13_/w2_ <- experts.<e>.{gate,up,down}_proj
    FusedQkvA,         // fused_qkv_a_proj_with_mqa <- cat(q_a_proj, kv_a_proj_with_mqa)
    FusedIndexerWk,    // indexer.wk_weights_proj <- [dequant(wk); weights_proj] (BF16)
  };
  Kind kind = Kind::Skip;
  std::string parameter;     // destination parameter name
  std::int64_t shard = -1;   // Stacked: 0 gate, 1 up
  std::int64_t expert = -1;  // Expert: checkpoint expert id (shared slot = n_routed)
  std::string expert_shard;  // Expert: w1 | w2 | w3
  // FusedQkvA: "q" | "kv"; FusedIndexerWk: "wk" | "wk_scale" | "weights_proj".
  std::string part;
  std::string reason;        // Skip: why
};

[[nodiscard]] GlmMoeDsaWeightRoute glm_moe_dsa_weight_route(
    std::string_view checkpoint_name, const GlmMoeDsaMappingOptions& options);

}  // namespace qvac_grid
