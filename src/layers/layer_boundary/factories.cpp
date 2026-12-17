#include "qvac_grid/layers/layer_boundary/factories.h"
#include <algorithm>

namespace qvac_grid::layer_boundary {
namespace {
constexpr auto DP = TokenAxis::ATTN_DP, CP = TokenAxis::ATTN_CP, TP = TokenAxis::ATTN_TP;
bool cp_shards(const FactoryConfig& c) { return c.attn_cp_size > 1 && c.enable_prefill_cp; }
bool dense_local(const FactoryConfig& c) { return c.moe_dense_tp_size == 1; }
bool input_scattered(const FactoryConfig& c) {
  return c.enable_attn_tp_input_scattered && c.tp_size > 1 && !c.attn_dp_enabled &&
      !cp_shards(c) && c.moe_a2a_none && !dense_local(c);
}
bool rank_rows(const StageDeclaration& s, const FactoryConfig& c) {
  return s.sparse ? c.moe_input_scattered : s.dense_tp_size ? *s.dense_tp_size == 1 : dense_local(c);
}
struct RowLayouts { Layout attention, local, full; };
RowLayouts row_layouts(BatchVariant v, const FactoryConfig& c) {
  const auto cp = v == BatchVariant::CONTEXT_PARALLEL ? c.attn_cp_size : 1;
  return {Layout::sharded_over({DP, CP}, c.attn_dp_size, cp, c.attn_tp_size),
          Layout::sharded_over({DP, CP, TP}, c.attn_dp_size, cp, c.attn_tp_size), {}};
}
bool takes_update(const FinalReadFacts& read, Update update) {
  return read.accepts_pending_update && read.accepts_pending_update(std::move(update));
}
void reject_unsupported(const StageDeclaration& s, const FactoryConfig& c) {
  if (s.update->applied_at_exit) {
    if (s.sparse && !c.moe_input_scattered && c.moe_cp_allgather &&
        !c.cp_gathers_over_attn_cp && !c.enable_cp_tp_group_sharing)
      throw std::logic_error("an update applied at the stage's exit with a MoE gathered over the MoE-CP group");
    if (c.attn_cp_size > 1 && input_scattered(c))
      throw std::logic_error("an update applied at the stage's exit with input-scattered attention under attention CP");
  }
  if (s.kind != StageKind::FFN || !s.sparse || c.attn_cp_size <= 1) return;
  if (rank_rows(s, c)) {
    if (cp_shards(c) && !c.cp_gathers_over_attn_cp && c.attn_dp_size > 1)
      throw std::logic_error("a MoE dispatched per DP shard under attention DP and GQA prefill CP");
  } else if (c.moe_dp_size == c.attn_cp_size) {
    if (cp_shards(c) && c.cp_gathers_over_attn_cp)
      throw std::logic_error("a MoE on the TP group with moe_dp_size == attn_cp_size under DSA or MLA prefill CP");
    if (c.attn_dp_size > 1)
      throw std::logic_error("a MoE on the TP group with moe_dp_size == attn_cp_size under attention DP and attention CP");
  }
}
std::optional<SumImplementation> custom_sum(const StageDeclaration& s,
    BatchVariant v, std::optional<SumGroup> group, const FactoryConfig& c) {
  if (!s.sum_impl) return {};
  if (v != BatchVariant::ORDINARY || c.attn_dp_size > 1 ||
      (s.kind == StageKind::ATTENTION && s.reduction == ProducerReduction::EXIT_SCOPED))
    throw std::logic_error("custom output sums require ordinary rows without attention DP and an always-partial attention or an FFN");
  return group && c.tp_size > 1 ? s.sum_impl : std::nullopt;
}
OutputContract output(const StageDeclaration& s, Layout rows) {
  OutputContract result;
  result.layout = rows; result.update = s.update;
  if (s.output_transform) result.transform = s.output_transform->apply;
  return result;
}
StageFlow resolve_ffn(const StageDeclaration& s, BatchVariant v, StageArrival arrival,
    const FactoryConfig& c, const FinalReadFacts& final_read) {
  if (s.dense_tp_size && *s.dense_tp_size != 1 && *s.dense_tp_size != c.attn_tp_size &&
      *s.dense_tp_size != c.tp_size)
    throw std::invalid_argument("dense FFN rows support local compute, the attention TP group or the full TP group");
  const auto& strategy = c.boundary_reduction;
  if (strategy != "ar" && strategy != "rs" && strategy != "rsv" && strategy != "rs+rsv")
    throw std::invalid_argument("boundary_reduction must be resolved before model construction");
  const bool movable = !s.output_transform || s.output_transform->before_reduce_scatter;
  bool rs = (strategy == "rs" || strategy == "rs+rsv") && movable;
  bool rsv = (strategy == "rsv" || strategy == "rs+rsv") && movable;
  const auto [attention, local, full] = row_layouts(v, c);
  const bool on_rank = rank_rows(s, c);
  auto make = [&](Layout input, OutputContract produced, Layout during, Layout returned) {
    return StageFlow{{InputContract{input, 0, s.read}, std::move(produced)}, arrival, during, returned};
  };
  if (v == BatchVariant::UNPADDED && on_rank)
    return make(attention, output(s, attention), attention, attention);
  const bool on_cp = s.sparse && c.attn_cp_size > 1 && c.moe_dp_size == c.attn_cp_size &&
      !c.cp_gathers_over_attn_cp;
  const bool on_attention = !s.sparse && s.dense_tp_size == c.attn_tp_size &&
      s.dense_tp_size != 1 && s.dense_tp_size != c.tp_size;
  const auto group = s.sparse ? SumGroup::MOE_OUTPUT : on_attention ? SumGroup::ATTN_TP : SumGroup::TP;
  const bool complete = on_rank || s.update->writes_stream || s.output_complete;
  if (v == BatchVariant::SEQUENCE_PARALLEL) {
    auto result = make(full, output(s, local), local, local);
    result.contract.input.gathered_by_compute = static_cast<int>(TP);
    return result;
  }
  if (v == BatchVariant::INPUT_SCATTERED) {
    auto produced = output(s, attention);
    if (!complete) produced.group = group;
    produced.may_reduce_scatter = !complete && rs && (s.update->applied_at_exit || !s.terminal);
    return make(full, std::move(produced), s.update->applied_at_exit ? local : attention,
                s.update->applied_at_exit && !s.terminal ? local : attention);
  }
  bool may_leave, may_scatter;
  if (cp_shards(c) && c.cp_reduce_scatter) {
    may_leave = v != BatchVariant::CONTEXT_PARALLEL; may_scatter = true;
  } else if (cp_shards(c) || c.attn_dp_size > 1) {
    may_leave = may_scatter = c.attn_cp_size == 1 || on_cp;
  } else may_leave = may_scatter = true;
  Layout rows;
  if (on_rank) rows = local;
  else if (on_attention) { rows = attention; rs = rsv = false; }
  else rows = on_cp ? Layout::sharded_over({CP}, c.attn_dp_size,
      v == BatchVariant::CONTEXT_PARALLEL ? c.attn_cp_size : 1, c.attn_tp_size) : full;
  const bool residual_cp = s.output_on_cp_shards && complete &&
      v == BatchVariant::CONTEXT_PARALLEL && !on_rank && !on_attention &&
      (attention.sharded & static_cast<int>(CP)) && !(rows.sharded & static_cast<int>(CP));
  auto produced = output(s, complete && residual_cp ? attention : rows);
  if (!complete) {
    produced.group = group;
    produced.may_defer_to_next = may_leave && (!s.terminal || takes_update(final_read, s.update)) &&
        !s.update->applied_at_exit && s.update->outlives_layer && !s.output_transform;
    produced.may_reduce_scatter = rs && may_scatter;
    produced.may_reduce_scatterv = rsv && may_leave;
  }
  return make(rows, std::move(produced), on_rank ? local : attention,
              on_rank && !s.terminal ? local : attention);
}
StageArrival arrival_from(const StageDeclaration& s, const StageFlow& f, BatchVariant v) {
  const auto& out = f.contract.output;
  if (s.kind == StageKind::ATTENTION && s.reduction == ProducerReduction::ALWAYS_PARTIAL)
    return {out, f.during, {}, false};
  bool owes;
  std::optional<SumGroup> group;
  if (s.kind == StageKind::ATTENTION && s.reduction == ProducerReduction::EXIT_SCOPED &&
      (out.always_partial || out.may_defer_to_next)) {
    owes = out.always_partial; group = out.group;
  } else {
    owes = v == BatchVariant::INPUT_SCATTERED && !s.update->applied_at_exit;
    group = SumGroup::TP;
  }
  OutputContract produced;
  produced.layout = f.returned; produced.update.reset(); produced.always_partial = owes;
  if (owes) produced.group = group;
  return {produced, f.returned, s.update->is_plain_add, s.update->applied_at_exit};
}
EdgeContract entry_edge(const StageDeclaration& s, const StageFlow& f, BatchVariant v) {
  const auto& a = f.arrival;
  const bool joins = v == BatchVariant::INPUT_SCATTERED && a.produced.update &&
      a.produced.update->is_plain_add && s.kind == StageKind::FFN;
  return {a.produced, f.contract.input, a.residual, f.during, joins, a.plain_add, a.written};
}
}

void check_declaration(const StageDeclaration& s) {
  if (s.previous && s.prepared_from)
    throw std::invalid_argument("choose a previous output or a prepared branch input");
  if (!s.read || !s.update) throw std::invalid_argument("a stage requires read and update declarations");
  if (s.update->writes_stream && (s.update->is_plain_add || !s.update->applied_at_exit))
    throw std::invalid_argument("only a non-add update applied at exit writes the next stream");
  if (s.update->quantized_sum && !s.update->is_plain_add)
    throw std::invalid_argument("only a plain add allows a quantized sum");
  if (s.output_on_cp_shards && !(s.kind == StageKind::FFN && s.sparse && s.output_complete &&
      !s.sum_impl && !s.row_transport && !s.output_transform))
    throw std::invalid_argument("output_on_cp_shards needs a sparse FFN whose compute completes its output, with no custom sum, transport or output transform");
}
bool input_scattered_configured(const FactoryConfig& c) { return input_scattered(c); }
StageDeclaration attention_declaration() {
  StageDeclaration s; s.read = norm_quant_readout();
  s.reduction = ProducerReduction::ALWAYS_PARTIAL; s.gathers_attn_tp_input = true;
  return s;
}
StageDeclaration ffn_declaration() { StageDeclaration s; s.kind = StageKind::FFN; return s; }
Declaration declare_attn(StageDeclaration s) {
  s.kind = StageKind::ATTENTION;
  if ((s.output_transform || s.in_token_order) && s.reduction != ProducerReduction::ALWAYS_PARTIAL)
    throw std::invalid_argument("an attention output transform or token-order input requires ALWAYS_PARTIAL");
  check_declaration(s); return std::make_shared<const StageDeclaration>(std::move(s));
}
Declaration declare_ffn(StageDeclaration s, bool next_layer_sparse) {
  s.kind = StageKind::FFN;
  if (!s.exit_rows && !s.sparse && next_layer_sparse) s.exit_rows = ExitRows::TBO_SPLIT;
  check_declaration(s); return std::make_shared<const StageDeclaration>(std::move(s));
}
Declaration facts_of(Declaration source) {
  if (!source) return {};
  auto s = *source;
  auto r = std::make_shared<ResidualReadout>();
  r->is_plain_norm = s.read->is_plain_norm;
  r->reads_before_dp_gather = s.read->reads_before_dp_gather;
  r->reads_after_attn_tp_gather = s.read->reads_after_attn_tp_gather;
  auto u = std::make_shared<ResidualUpdate>();
  u->is_plain_add = s.update->is_plain_add; u->applied_at_exit = s.update->applied_at_exit;
  u->outlives_layer = s.update->outlives_layer; u->writes_stream = s.update->writes_stream;
  u->quantized_sum = s.update->quantized_sum;
  s.read = r; s.update = u;
  // Transform facts keep the declaration present but have no executable apply
  // method. Keep that distinction without retaining the model closure.
  if (s.output_transform) s.output_transform->apply = [](at::Tensor) -> at::Tensor {
    throw std::logic_error("neighbour transform facts have no implementation");
  };
  if (s.sum_impl) s.sum_impl = SumImplementation{};
  if (s.row_transport) s.row_transport = s.row_transport->facts();
  s.previous.reset(); s.prepared_from.reset();
  return std::make_shared<const StageDeclaration>(std::move(s));
}
std::vector<BatchVariant> active_variants(const FactoryConfig& c) {
  std::vector<BatchVariant> result{BatchVariant::ORDINARY};
  if (cp_shards(c)) result.push_back(BatchVariant::CONTEXT_PARALLEL);
  if (input_scattered(c)) result.push_back(BatchVariant::INPUT_SCATTERED);
  if (c.layernorm_sp) result.push_back(BatchVariant::SEQUENCE_PARALLEL);
  if (c.attn_tp_size > 1 && !c.attn_dp_enabled && c.disable_attn_tp_gather &&
      (c.moe_input_scattered || dense_local(c))) result.push_back(BatchVariant::UNPADDED);
  return result;
}
StageArrival stack_arrival(BatchVariant v, const FactoryConfig& c) {
  const auto rows = row_layouts(v, c);
  const auto layout = v == BatchVariant::SEQUENCE_PARALLEL ? rows.local : rows.attention;
  OutputContract produced; produced.layout = layout; produced.update.reset();
  produced.always_partial = v == BatchVariant::INPUT_SCATTERED;
  if (produced.always_partial) produced.group = SumGroup::TP;
  return {produced, layout, true, false};
}
StageFlow resolve_stage(const StageDeclaration& s, BatchVariant v, StageArrival arrival,
    const FactoryConfig& c, Declaration following, const FinalReadFacts& final_read) {
  const auto [attention, local, full] = row_layouts(v, c);
  reject_unsupported(s, c);
  if (s.row_transport) {
    if (s.sum_impl || s.output_transform || s.output_complete || s.in_token_order)
      throw std::logic_error("operand transport cannot bypass another output contract");
    if (s.exit_rows && s.exit_rows != ExitRows::ATTENTION)
      throw std::logic_error("operand transport declares its return rows explicitly");
    const auto it = s.row_transport->rows.find(v);
    if (it == s.row_transport->rows.end())
      throw std::logic_error("operand transport does not support this batch variant");
    const auto& r = it->second;
    if (r.source != arrival.produced.layout || r.returned != r.source)
      throw std::logic_error("compute transport must return its source rows");
    auto produced = output(s, r.returned); produced.group = r.group;
    return {{InputContract{r.source, 0, s.read}, produced}, arrival, arrival.residual, r.returned};
  }
  if (s.kind == StageKind::FFN) {
    auto f = resolve_ffn(s, v, std::move(arrival), c, final_read);
    f.contract.output.sum_impl = custom_sum(s, v, f.contract.output.group, c);
    auto exit = s.exit_rows;
    if (exit == ExitRows::TBO_SPLIT)
      exit = dense_local(c) && c.enable_two_batch_overlap ? std::optional{ExitRows::ATTENTION} : std::nullopt;
    if (exit == ExitRows::ATTENTION || (following && following->read->reads_after_attn_tp_gather))
      f.returned = attention;
    else if (exit == ExitRows::SLICE) f.returned = f.during;
    return f;
  }
  const bool sp = v == BatchVariant::SEQUENCE_PARALLEL, scattered = v == BatchVariant::INPUT_SCATTERED;
  const auto gathers = s.gathers_attn_tp_input && (sp || scattered || c.use_ag_after_qlora)
      ? static_cast<std::uint8_t>(TP) : std::uint8_t{0};
  bool owes = !sp && c.attn_tp_size > 1;
  auto group = SumGroup::ATTN_TP;
  auto rows = attention;
  const auto tp_group = v == BatchVariant::ORDINARY && s.ordinary_tp_group ? *s.ordinary_tp_group : s.tp_group;
  if (tp_group == SumGroup::TP) {
    if (c.attn_dp_size != 1 || sp || scattered)
      throw std::logic_error("full-TP attention requires unscattered input without attention DP");
    rows = full; owes = c.tp_size > 1;
    group = c.attn_cp_size == c.tp_size && c.attn_cp_size > 1 ? SumGroup::ATTN_CP : SumGroup::TP;
  } else if (tp_group != SumGroup::ATTN_TP)
    throw std::invalid_argument("attention heads must be partitioned over ATTN_TP or TP");
  const bool ordered = s.in_token_order && v == BatchVariant::CONTEXT_PARALLEL;
  if (ordered) {
    if (c.attn_dp_size > 1) throw std::logic_error("a token-order attention under attention DP");
    rows = full;
  }
  auto produced = output(s, sp ? local : rows);
  if (owes) produced.group = group;
  produced.always_partial = owes && (s.reduction == ProducerReduction::ALWAYS_PARTIAL ||
      (following && following->kind == StageKind::FFN));
  produced.may_defer_to_next = owes && s.reduction == ProducerReduction::EXIT_SCOPED &&
      following && following->kind == StageKind::ATTENTION;
  produced.in_token_order = ordered;
  produced.sum_impl = custom_sum(s, v, produced.group, c);
  auto during = arrival.residual;
  if (scattered && arrival.produced.always_partial && !arrival.produced.update &&
      s.reduction == ProducerReduction::ALWAYS_PARTIAL) during.sharded |= static_cast<int>(TP);
  return {{InputContract{rows, gathers, s.read, ordered}, produced}, arrival, during, attention};
}
std::vector<StageConnection> connect_line(const std::vector<Declaration>& line,
    const FactoryConfig& c, Declaration before, Declaration after,
    std::optional<Arrivals> supplied, const FinalReadFacts& final_read) {
  if (line.empty()) throw std::invalid_argument("a connected line needs at least one stage");
  const auto needs_unpadded = [&](Declaration s) {
    return s && (s->row_transport || (s->kind == StageKind::FFN && rank_rows(*s, c)));
  };
  const bool unpadded = needs_unpadded(before) || needs_unpadded(after) ||
      std::any_of(line.begin(), line.end(), needs_unpadded);
  auto variants = active_variants(c);
  if (!unpadded) std::erase(variants, BatchVariant::UNPADDED);
  Arrivals arrivals;
  if (supplied) arrivals = std::move(*supplied);
  else {
    for (auto v : variants) arrivals[v] = stack_arrival(v, c);
    if (before) {
      if (before->output_transform && before->kind == StageKind::ATTENTION &&
          before->reduction == ProducerReduction::ALWAYS_PARTIAL)
        throw std::logic_error("a pipeline rank that ends on an attention transforming the output whose sum it leaves");
      for (auto v : variants) arrivals[v] = arrival_from(*before,
          resolve_stage(*before, v, arrivals.at(v), c, line.front(), before->terminal ? final_read : FinalReadFacts{}), v);
    }
  }
  std::vector<std::map<BatchVariant, StageFlow>> flows(line.size() + bool(after));
  std::vector<Edges> entries(flows.size());
  for (std::size_t i = 0; i < flows.size(); ++i) {
    const auto stage = i < line.size() ? line[i] : after;
    const auto following = i + 1 < line.size() ? line[i+1] : i < line.size() ? after : Declaration{};
    for (auto v : variants) {
      auto f = resolve_stage(*stage, v, arrivals.at(v), c, following,
                            stage->terminal ? final_read : FinalReadFacts{});
      entries[i][v] = entry_edge(*stage, f, v);
      arrivals[v] = arrival_from(*stage, f, v);
      flows[i].emplace(v, std::move(f));
    }
  }
  std::vector<StageConnection> result;
  result.push_back({before, line.front(), {}, entries.front()});
  for (std::size_t i = 0; i < line.size(); ++i) {
    auto consumer = i + 1 < line.size() ? line[i+1] : after;
    Edges next = consumer ? entries[i+1] : Edges{}, exits;
    for (auto v : variants) {
      const auto& f = flows[i].at(v);
      exits[v] = consumer && line[i]->kind == StageKind::ATTENTION &&
          line[i]->reduction == ProducerReduction::ALWAYS_PARTIAL ? next.at(v) :
          EdgeContract{f.contract.output, InputContract{f.returned}, f.during, f.returned};
    }
    result.push_back({line[i], consumer, std::move(exits), std::move(next)});
  }
  return result;
}
Arrivals fork_input(const StageConnection& prepared, const FactoryConfig& c) {
  Arrivals result;
  for (auto v : active_variants(c)) {
    if (v != BatchVariant::ORDINARY)
      throw std::logic_error("prepared branch transport requires ordinary token rows");
    const auto& source = prepared.entries.at(v);
    OutputContract produced; produced.layout = source.need.layout; produced.update.reset();
    result[v] = {produced, source.residual_to, true, false};
  }
  return result;
}
Declaration handed_off(Declaration source, const FactoryConfig& c) {
  if (!source || source->kind != StageKind::FFN) return source;
  auto s = *source; s.exit_rows = ExitRows::ATTENTION;
  s.writes_at_handoff = s.row_transport.has_value() || rank_rows(s, c);
  return std::make_shared<const StageDeclaration>(std::move(s));
}
Declaration ended(Declaration source, const FinalReadFacts& final_read) {
  auto s = *source;
  if (s.kind == StageKind::FFN && final_read.reads_attn_tp_slices) s.exit_rows = ExitRows::SLICE;
  return std::make_shared<const StageDeclaration>(std::move(s));
}

LayerStack::LayerStack(FactoryConfig config, StageConstruction construction,
    FinalReadFacts final_read, std::vector<Neighbour> previous, std::vector<Neighbour> next)
    : config_(std::move(config)), construction_(std::move(construction)),
      final_read_(std::move(final_read)), previous_layers_(std::move(previous)),
      next_layers_(std::move(next)) {}
std::vector<std::shared_ptr<StageBoundary>> LayerStack::append_stages(
    std::vector<StageItem> items, Declaration prepared_from, std::string origin) {
  if (closed_) throw std::logic_error("layer stack is already closed");
  if (items.empty()) throw std::invalid_argument("append_stages needs at least one stage");
  Append append;
  append.prepared_from = std::move(prepared_from); append.origin = std::move(origin);
  for (const auto& item : items) {
    if (!item.declaration) throw std::invalid_argument("append_stages requires stage declarations");
    const auto& d = *item.declaration;
    if (d.previous || d.prepared_from)
      throw std::invalid_argument("a declaration takes its source from the layer stack");
    if (d.terminal) throw std::invalid_argument("the layer stack marks the terminal stage");
    if (d.kind == StageKind::FFN && item.options.qkv_latent_func)
      throw std::invalid_argument("unsupported FFN attention input options");
    auto copied = std::make_shared<const StageDeclaration>(d);
    append.declarations.push_back(copied);
    append.boundaries.push_back(std::shared_ptr<StageBoundary>(new StageBoundary(copied)));
  }
  append.bindings = std::move(items);
  auto result = append.boundaries;
  appends_.push_back(std::move(append));
  return result;
}
void LayerStack::close() {
  if (closed_) throw std::logic_error("layer stack is already closed");
  if (appends_.empty()) { closed_ = true; return; }
  // Work on copies until every connection and gather check succeeds.
  auto appends = appends_;
  auto neighbour = [](const std::vector<Neighbour>& layers, bool last) -> Declaration {
    for (const auto& layer : layers) {
      auto declared = layer();
      if (!declared.empty()) return facts_of(last ? declared.back() : declared.front());
    }
    return {};
  };
  const auto previous = neighbour(previous_layers_, true), following = neighbour(next_layers_, false);
  using Position = std::pair<std::size_t, std::size_t>;
  std::vector<Position> line;
  for (std::size_t a = 0; a < appends.size(); ++a)
    if (!appends[a].prepared_from)
      for (std::size_t i = 0; i < appends[a].bindings.size(); ++i) line.emplace_back(a, i);
  if (line.empty()) throw std::invalid_argument("a layer stack requires a main-line stage");
  const auto [last_a, last_i] = line.back();
  auto& last = appends[last_a].declarations[last_i];
  if (following) last = handed_off(last, config_);
  bool trailing = false;
  for (auto it = line.rbegin(); it != line.rend(); ++it) {
    auto& d = appends[it->first].declarations[it->second];
    if (d->kind == StageKind::ATTENTION && d->reduction == ProducerReduction::ALWAYS_PARTIAL) {
      trailing = true; continue;
    }
    if (trailing && d->kind == StageKind::FFN && rank_rows(*d, config_)) {
      auto copy = *d; copy.exit_rows = ExitRows::ATTENTION;
      d = std::make_shared<const StageDeclaration>(std::move(copy));
    }
    break;
  }
  if (!following) {
    auto copy = *last; copy.terminal = true;
    last = ended(std::make_shared<const StageDeclaration>(std::move(copy)), final_read_);
  }
  std::vector<std::vector<std::shared_ptr<StageBoundary>>> bound(appends.size());
  for (std::size_t a = 0; a < appends.size(); ++a) bound[a].resize(appends[a].bindings.size());
  struct Source { Declaration declaration; StageConnection incoming; };
  std::map<const StageDeclaration*, Source> sources;
  auto bind_line = [&](const std::vector<Position>& stages, const std::vector<Declaration>& chained,
                       const std::vector<StageConnection>& connections, const FinalReadFacts& final) {
    std::vector<std::shared_ptr<StageBoundary>> boundaries(chained.size());
    std::function<void(std::size_t)> bind = [&](std::size_t p) {
      const auto [a, i] = stages[p];
      const bool carries = p + 1 < stages.size() && stages[p+1].first == a &&
          chained[p]->kind == StageKind::ATTENTION &&
          chained[p]->reduction == ProducerReduction::ALWAYS_PARTIAL &&
          chained[p+1]->kind == StageKind::FFN;
      if (carries) bind(p + 1);
      auto construction = construction_;
      construction.capture_preserves_residual.clear();
      if (carries)
        for (const auto& [v, path] : boundaries[p+1]->plan().paths)
          if (path.entry.preserves_residual)
            construction.capture_preserves_residual[v] = path.entry.preserves_residual;
      const bool is_last = p + 1 == stages.size();
      const auto& item = appends[a].bindings[i];
      try {
        boundaries[p] = bind_stage(chained[p], item.norm, connections[p], connections[p+1],
            std::move(construction), config_, item.options, is_last ? final : FinalReadFacts{},
            is_last && bool(connections[p+1].consumer));
      } catch (const std::invalid_argument& e) {
        throw std::invalid_argument(std::string(e.what()) + " (at " + appends[a].origin + ")");
      } catch (const std::logic_error& e) {
        throw std::logic_error(std::string(e.what()) + " (at " + appends[a].origin + ")");
      }
      bound[a][i] = boundaries[p];
      sources.emplace(appends[a].boundaries[i]->declaration().get(), Source{chained[p], connections[p]});
    };
    for (std::size_t p = 0; p < chained.size(); ++p) if (!boundaries[p]) bind(p);
  };
  auto producer = facts_of(handed_off(previous, config_));
  std::vector<Declaration> chained;
  for (const auto& [a, i] : line) {
    auto d = *appends[a].declarations[i]; d.previous = producer; d.prepared_from.reset();
    chained.push_back(std::make_shared<const StageDeclaration>(std::move(d)));
    producer = facts_of(chained.back());
  }
  const auto final = following ? FinalReadFacts{} : final_read_;
  auto connections = connect_line(chained, config_, chained.front()->previous, following, {}, final);
  bind_line(line, chained, connections, final);
  for (std::size_t a = 0; a < appends.size(); ++a) {
    const auto& append = appends[a];
    if (!append.prepared_from) continue;
    const auto source = sources.find(append.prepared_from.get());
    if (source == sources.end())
      throw std::invalid_argument("prepared_from must be the declaration of a stage appended earlier to the same layer stack (at " + append.origin + ")");
    const auto& from = source->second;
    std::vector<Position> branch;
    chained.clear();
    for (std::size_t i = 0; i < append.declarations.size(); ++i) {
      auto d = *append.declarations[i];
      d.previous = chained.empty() ? Declaration{} : facts_of(chained.back());
      d.prepared_from = chained.empty() ? facts_of(from.declaration) : Declaration{};
      chained.push_back(std::make_shared<const StageDeclaration>(std::move(d)));
      branch.emplace_back(a, i);
    }
    auto branch_connections = connect_line(chained, config_, from.declaration, {}, fork_input(from.incoming, config_));
    bind_line(branch, chained, branch_connections, {});
  }
  const StageBoundary* prior = nullptr;
  for (const auto& [a, i] : line) {
    const auto& consumer = *bound[a][i];
    const auto any_path = [](const StageBoundary& b, auto predicate) {
      for (const auto& [_, path] : b.plan().paths) if (predicate(path)) return true;
      return false;
    };
    if (consumer.declaration()->attn_tp_gather &&
        !any_path(consumer, [](const auto& p) { return p.entry.input_gather_declared; }) &&
        !(!prior && previous) &&
        !(prior && any_path(*prior, [](const auto& p) { return p.output_gathers_attn_tp; })))
      throw std::invalid_argument("an attention-TP gather is declared, but neither this stage's entry nor its producer's exit gathers over attention TP (at " + appends[a].origin + ")");
    prior = &consumer;
  }
  for (std::size_t a = 0; a < appends.size(); ++a)
    for (std::size_t i = 0; i < bound[a].size(); ++i) {
      auto& returned = *appends[a].boundaries[i];
      returned.plan_ = std::move(bound[a][i]->plan_);
      returned.declaration_ = std::move(bound[a][i]->declaration_);
    }
  closed_ = true;
  // Models own returned stages; no construction-only neighbour closures survive.
  appends_.clear(); previous_layers_.clear(); next_layers_.clear();
}
}  // namespace qvac_grid::layer_boundary
