#include "qvac_grid/layers/layer_boundary/prepare.h"
#include <algorithm>
#include <stdexcept>

namespace qvac_grid::layer_boundary {
Read bind_read(Read read, ForwardBatch& batch, const std::any& context) {
  if (!read->bind) return read;
  auto bound = read->bind(batch, context);
  if (!bound || bound->is_plain_norm != read->is_plain_norm ||
      bound->reads_before_dp_gather != read->reads_before_dp_gather ||
      bound->reads_after_attn_tp_gather != read->reads_after_attn_tp_gather)
    throw std::invalid_argument("invocation read changed its declared capability");
  if (bound->completing_fusions.size() != read->completing_fusions.size() ||
      bound->gathering_reads.size() != read->gathering_reads.size())
    throw std::invalid_argument("invocation read changed its declared callbacks");
  for (std::size_t i = 0; i < read->completing_fusions.size(); ++i) {
    const auto& a = *read->completing_fusions[i];
    const auto& b = *bound->completing_fusions[i];
    if (a.completes != b.completes || a.scatters != b.scatters ||
        a.reads != b.reads || a.carried != b.carried ||
        bool(a.accepts_update) != bool(b.accepts_update))
      throw std::invalid_argument("invocation read changed its declared callbacks");
  }
  return bound;
}
namespace {
void plain_options(const ReadOptions& options) {
  if (!options.quant_format.empty() || options.post_residual_addition.defined())
    throw std::invalid_argument("a norm read with quant_format or a post-residual addition");
}
Read make_norm_read(bool quantized, bool unfused, bool before_gather) {
  auto read = std::make_shared<ResidualReadout>();
  read->is_plain_norm = !unfused;
  read->reads_before_dp_gather = before_gather;
  read->init_residual = [](at::Tensor value) { return value; };
  read->read = [quantized](at::Tensor residual, const ReadNorm& norm, const ReadOptions& options) -> ReadResult {
    if (!quantized) plain_options(options);
    if (residual.size(0) == 0) return {residual, residual};
    auto result = norm(residual, {}, {options.quant_format, {}});
    // Both plain readouts return the original residual for a unary norm.
    result.residual = residual;
    return result;
  };
  auto unary = read->read;
  read->update_and_read = [quantized, unfused, unary](Update update, at::Tensor hidden,
      at::Tensor residual, const ReadNorm& norm, const ReadOptions& options) -> ReadResult {
    if (unfused) {
      if (residual.defined()) hidden = update->update(hidden, residual);
      return unary(hidden, norm, options);
    }
    if (!quantized && !residual.defined()) return unary(hidden, norm, options);
    if (!update->is_plain_add)
      return unary(update->update(hidden, residual), norm, {options.quant_format, {}});
    if (!quantized) plain_options(options);
    if (hidden.size(0) == 0) return {hidden, quantized ? hidden : residual};
    if (!residual.defined()) return unary(hidden, norm, {options.quant_format, {}});
    return norm(hidden, residual, options);
  };
  return read;
}
}
Read norm_readout(bool before) { return make_norm_read(false, false, before); }
Read norm_quant_readout(bool before) { return make_norm_read(true, false, before); }
Read unfused_norm_readout(bool before) { return make_norm_read(false, true, before); }

std::optional<ReadResult> run_read_fusions(const std::vector<Fusion>& fusions,
    const ProducerOutput& hidden, at::Tensor residual, ForwardBatch& batch,
    const ReadNorm& norm, Read read, const PrepareCall& call,
    const std::vector<std::size_t>& indices) {
  std::vector<Fusion> selected;
  if (!indices.empty()) {
    for (auto i : indices) selected.push_back(read->completing_fusions.at(i));
  } else selected = fusions;
  for (const auto& fused : selected) {
    if (fused->accepts_update ? !fused->accepts_update(call.update) : !call.update->is_plain_add) continue;
    auto result = fused->run(hidden, residual, batch, norm,
                             fused->accepts_update ? call.update : Update{});
    if (!result) continue;
    if (fused->reads) return std::get<ReadResult>(std::move(*result));
    return read->read(std::get<at::Tensor>(*result), norm, call.options);
  }
  return {};
}

ReadResult run_entry(const EntryPreparation& entry, ProducerOutput hidden,
    at::Tensor residual, ForwardBatch& batch, const ReadNorm& norm, const PrepareCall& call) {
  auto read = entry.read;
  auto carried = entry.carried_read_fusions;
  if (read->bind) {
    auto bound = bind_read(read, batch, call.read_context);
    carried.clear();
    for (std::size_t i = 0; i < read->completing_fusions.size(); ++i)
      if (std::find(entry.carried_read_fusions.begin(), entry.carried_read_fusions.end(),
                    read->completing_fusions[i]) != entry.carried_read_fusions.end())
        carried.push_back(bound->completing_fusions[i]);
    read = std::move(bound);
  }
  if (residual.defined() && call.update->is_plain_add != entry.is_plain_add)
    throw std::logic_error("producer update does not match the boundary's capability");
  auto step = entry.step;
  const auto* declared = call.pending ? std::get_if<DeclaredSum>(&call.pending->owed) : nullptr;
  if (call.pending) {
    if (declared) {
      if (!declared->logical_group || declared->logical_group != entry.expected_sum)
        throw std::logic_error("producer sum does not match the input declaration");
    } else if (entry.expected_sum) {
      if (call.pending->has_owed()) throw std::logic_error("a declared input sum carried another completion");
      step = entry.completed_step;
    }
  }
  if (declared && declared->complete_sum) {
    std::vector<Fusion> candidates;
    for (auto& fused : read->completing_fusions)
      if (!fused->scatters && fused->completes == declared->logical_group) candidates.push_back(fused);
    if (auto result = run_read_fusions(candidates, hidden, residual, batch, norm, read, call)) return *result;
    hidden = call.pending->complete();
    step = entry.completed_step;
  }
  if (call.written && entry.written_step) step = entry.written_step;
  if (!std::holds_alternative<at::Tensor>(hidden)) {
    if (!residual.defined()) throw std::logic_error("an owed output requires residual input");
    if (entry.expected_sum) throw std::logic_error("a declared input sum arrived as a dynamic completion");
    const auto* partial = std::get_if<UnreducedOutput>(&hidden);
    if (partial && partial->reduce_to_dp_local) hidden = complete_owed(hidden);
    else {
      std::vector<Fusion> candidates;
      const auto* finalize = std::get_if<std::shared_ptr<DeferredFinalize>>(&hidden);
      for (const auto& fused : carried)
        if (finalize ? fused->completes == (*finalize)->completion_group()
                     : entry.resolve(fused->completes) == partial->group) candidates.push_back(fused);
      if (auto result = run_read_fusions(candidates, hidden, residual, batch, norm, read, call)) return *result;
      for (const auto& fused : entry.carried_fusions)
        if (auto result = fused(hidden, residual, batch, call.options.post_residual_addition)) return *result;
      // Never enter an all-reduce for an empty dynamically-carried partial.
      hidden = partial && partial->partial.size(0) == 0 ? partial->partial : complete_owed(hidden);
    }
  }
  if (!step) throw std::logic_error("entry has no selected read step");
  return step(std::get<at::Tensor>(hidden), residual, batch, norm, read, call);
}

ReadResult update_read(const UpdateRead& path, at::Tensor hidden, at::Tensor residual,
                        const ReadNorm& norm, Read read, const PrepareCall& call) {
  const bool enters = !residual.defined() && path.enters_stack;
  if (path.pre_move) std::tie(hidden, residual) = path.pre_move(hidden, residual);
  if (enters) { hidden = read->init_residual(hidden); residual = at::Tensor{}; }
  auto gathers = path.read_gathers;
  if (!path.read_gather_indices.empty()) {
    gathers.clear();
    for (auto i : path.read_gather_indices) gathers.push_back(read->gathering_reads.at(i));
  }
  for (const auto& gather : gathers)
    if (auto result = gather(hidden, residual, norm)) { result->gathered = true; return std::move(*result); }
  if (!residual.defined())
    return read->read(hidden, norm, {call.options.quant_format, {}});
  return read->update_and_read(call.update, hidden, residual, norm, call.options);
}

ReadResult reduce_update_read(const ReduceUpdateRead& path, at::Tensor hidden,
    at::Tensor residual, ForwardBatch& batch, const ReadNorm& norm, Read read, const PrepareCall& call) {
  if (path.gathers_residual) residual = call.update->gather_residual_attn_tp(residual);
  if (auto result = run_read_fusions(path.read_fusions, hidden, residual, batch, norm,
                                   read, call, path.read_fusion_indices)) return *result;
  for (const auto& fused : path.fusions)
    if (auto result = fused(hidden, residual, batch)) return *result;
  if (path.sum) hidden = path.sum(hidden, batch, call.update->quantized_sum);
  return read->update_and_read(call.update, hidden, residual, norm, call.options);
}
ReadResult dp_gather_sum_read(bool gathers_residual, const DpReadRuntime& runtime,
    at::Tensor hidden, at::Tensor residual, ForwardBatch& batch,
    const ReadNorm& norm, Read read, const PrepareCall& call) {
  if (!call.options.quant_format.empty())
    throw std::invalid_argument("dp_gather_sum_read cannot read a quantized input");
  if (gathers_residual) residual = runtime.attn_gather(residual, batch);
  if (runtime.attn_tp_rank == 0) hidden.add_(residual);
  hidden = runtime.dp_gather_sum(hidden, batch);
  runtime.dp_scatter(residual, hidden, batch);
  auto result = read->read(hidden, norm, {});
  result.residual = residual;
  return result;
}
ReadResult reduce_update_read_dp_gather(bool gathers_residual, std::optional<SumGroup> group,
    const DpReadRuntime& runtime, at::Tensor hidden, at::Tensor residual, ForwardBatch& batch,
    const ReadNorm& norm, Read read, const PrepareCall& call) {
  if (!call.options.quant_format.empty())
    throw std::invalid_argument("reduce_update_read_dp_gather cannot read a quantized input");
  if (gathers_residual) residual = call.update->gather_residual_attn_tp(residual);
  if (hidden.size(0) && group) hidden = runtime.sum(hidden, *group, batch, false);
  auto result = read->update_and_read(call.update, hidden, residual, norm, {});
  result.input = runtime.dp_gather(std::get<at::Tensor>(result.input), batch);
  return result;
}
}  // namespace qvac_grid::layer_boundary
