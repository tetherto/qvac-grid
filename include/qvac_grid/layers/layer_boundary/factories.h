#pragma once

#include "qvac_grid/layers/layer_boundary/construction.h"

namespace qvac_grid::layer_boundary {
using Declaration = std::shared_ptr<const StageDeclaration>;

// Construction-time runtime-context facts the stage factories consume. They
// are worker inputs, not server knobs or forward-owned mutable state.
struct FactoryConfig {
  int tp_size = 1, attn_tp_size = 1, attn_dp_size = 1, attn_cp_size = 1;
  int moe_dp_size = 1, moe_dense_tp_size = 1;
  bool attn_dp_enabled = false, disable_attn_tp_gather = false;
  bool enable_prefill_cp = false, enable_attn_tp_input_scattered = false;
  bool moe_a2a_none = true, moe_input_scattered = false, layernorm_sp = false;
  bool cp_gathers_over_attn_cp = false, cp_reduce_scatter = false;
  bool moe_cp_allgather = false, enable_cp_tp_group_sharing = false;
  bool enable_two_batch_overlap = false, use_ag_after_qlora = false;
  std::string boundary_reduction = "ar";
};
bool input_scattered_configured(const FactoryConfig&);
struct FinalReadFacts {
  std::function<bool(Update)> accepts_pending_update;
  TensorTransform attn_tp_gather;
  bool reads_attn_tp_slices = false;
};

// Default declarations for declare_attn/declare_ffn.
// Values are finalized by declare_* before being published as immutable
// declarations.
StageDeclaration attention_declaration();
StageDeclaration ffn_declaration();
Declaration declare_attn(StageDeclaration = attention_declaration());
Declaration declare_ffn(StageDeclaration = ffn_declaration(), bool next_layer_sparse = false);
void check_declaration(const StageDeclaration&);
Declaration facts_of(Declaration);

struct StageContract { InputContract input; OutputContract output; };
struct StageArrival {
  OutputContract produced;
  Layout residual;
  std::optional<bool> plain_add;
  bool written = false;
};
struct StageFlow {
  StageContract contract;
  StageArrival arrival;
  Layout during, returned;
};
using Arrivals = std::map<BatchVariant, StageArrival>;
using Edges = std::map<BatchVariant, EdgeContract>;
struct StageConnection {
  const Declaration producer, consumer;
  const Edges exits, entries;
};

std::vector<BatchVariant> active_variants(const FactoryConfig&);
StageArrival stack_arrival(BatchVariant, const FactoryConfig&);
StageFlow resolve_stage(const StageDeclaration&, BatchVariant, StageArrival,
    const FactoryConfig&, Declaration following = {}, const FinalReadFacts& = {});
std::vector<StageConnection> connect_line(const std::vector<Declaration>&,
    const FactoryConfig&, Declaration before = {}, Declaration after = {},
    std::optional<Arrivals> arrivals = {}, const FinalReadFacts& = {});
Arrivals fork_input(const StageConnection&, const FactoryConfig&);
Declaration handed_off(Declaration, const FactoryConfig&);
Declaration ended(Declaration, const FinalReadFacts&);

// These are backend adapters, not alternate plans. The shared attention
// context supplies QKV publication; the ordinary no-hook adapter is identity.
struct StageOptions {
  std::optional<ExitFusions> fusions;
  decltype(StageConstruction::attn_input_fusions) attn_input_fusions;
  decltype(StageConstruction::ffn_input_fusions) ffn_input_fusions;
  QkvLatent qkv_latent_func;
};
std::shared_ptr<StageBoundary> bind_stage(Declaration, ReadNorm,
    const StageConnection& incoming, const StageConnection& outgoing,
    StageConstruction, const FactoryConfig&, const StageOptions& = {},
    const FinalReadFacts& = {}, bool pipeline_handoff = false);

struct StageItem { Declaration declaration; ReadNorm norm; StageOptions options; };
class LayerStack {
 public:
  using Neighbour = std::function<std::vector<Declaration>()>;
  LayerStack(FactoryConfig, StageConstruction, FinalReadFacts = {},
             std::vector<Neighbour> previous_layers = {},
             std::vector<Neighbour> next_layers = {});
  LayerStack(const LayerStack&) = delete;
  LayerStack& operator=(const LayerStack&) = delete;
  std::vector<std::shared_ptr<StageBoundary>> append_stages(
      std::vector<StageItem>, Declaration prepared_from = {}, std::string origin = {});
  // Explicit close is the throwing end of the layer stack.
  // Failure leaves every returned boundary unbound; construction state dies
  // with us.
  void close();
 private:
  struct Append {
    std::vector<Declaration> declarations;
    std::vector<StageItem> bindings;
    Declaration prepared_from;
    std::vector<std::shared_ptr<StageBoundary>> boundaries;
    std::string origin;
  };
  FactoryConfig config_;
  StageConstruction construction_;
  FinalReadFacts final_read_;
  std::vector<Neighbour> previous_layers_, next_layers_;
  std::vector<Append> appends_;
  bool closed_ = false;
};
}  // namespace qvac_grid::layer_boundary
