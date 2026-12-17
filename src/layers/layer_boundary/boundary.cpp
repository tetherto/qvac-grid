#include "qvac_grid/layers/layer_boundary/boundary.h"
#include "qvac_grid/model_executor/forward_batch.h"
#include "qvac_grid/distributed/nccl_group.h"

namespace qvac_grid::layer_boundary {
namespace {
constexpr int DP = static_cast<int>(TokenAxis::ATTN_DP);
constexpr int CP = static_cast<int>(TokenAxis::ATTN_CP);
constexpr int TP = static_cast<int>(TokenAxis::ATTN_TP);
[[noreturn]] void unsupported() {
  throw std::invalid_argument("unsupported layer boundary edge contracts");
}
at::Tensor slice(at::Tensor value, int size, int rank) {
  const auto n = value.size(0), small = n / size, extra = n % size;
  return value.narrow(0, rank * small + std::min<std::int64_t>(rank, extra),
                      small + (rank < extra));
}
void no_quant(const PrepareCall& call) {
  if (!call.options.quant_format.empty())
    throw std::invalid_argument("this boundary row step cannot read a quantized input");
}
Read transformed_read(Read inner, TensorTransform transform) {
  auto read = std::make_shared<ResidualReadout>(*inner);
  read->is_plain_norm = false;
  read->completing_fusions.clear();
  read->gathering_reads.clear();
  if (inner->bind) read->bind = [inner, transform](auto& b, const auto& context) {
    return transformed_read(inner->bind(b, context), transform);
  };
  read->update_and_read = [inner, transform](auto update, auto h, auto r,
                                           const auto& norm, const auto& options) {
    if (h.size(0)) h = transform(h);
    return inner->update_and_read(update, h, r, norm, options);
  };
  return read;
}
void read_fusion_args(ReduceUpdateRead& path, Read read, SumGroup group,
                      bool plain, bool scatters) {
  for (std::size_t i = 0; i < read->completing_fusions.size(); ++i) {
    const auto& f = read->completing_fusions[i];
    if ((plain || f->accepts_update) && f->completes == group && f->scatters == scatters) {
      if (read->bind) path.read_fusion_indices.push_back(i);
      else path.read_fusions.push_back(f);
    }
  }
}
struct EntryStep {
  ReadStep step;
  EntryPath::InputMove input_move;
  bool input_gather_declared = false, input_retainable = false;
  std::vector<FfnInputFusion> ffn_fusions;
};
ReadStep update_step(UpdateRead options) {
  return [options](auto h, auto r, auto&, const auto& norm, auto read, const auto& call) {
    return update_read(options, h, r, norm, read, call);
  };
}
at::Tensor gather_with(at::Tensor h, ForwardBatch& b, const BoundaryRuntime& runtime,
                       const TensorTransform& gather) {
  auto result = gather ? gather(h) : at::Tensor{};
  return result.defined() ? result : runtime.attn_gather(h, b);
}
EntryStep select_entry(const EdgeContract& edge, bool plain,
    const BoundaryRuntime& runtime, const EntryBinding& options) {
  const auto& p = edge.produced;
  const auto& need = edge.need;
  const auto read = need.read;
  const auto owes = p.always_partial ? p.group : std::nullopt;
  if (p.always_partial && !owes) unsupported();
  const auto gathered = p.layout.sharded & ~need.layout.sharded & ~need.gathered_by_compute;
  const auto sliced = need.layout.sharded & ~p.layout.sharded;
  // CP requires its strategy's own row moves. No public CP path is enabled
  // by the one-node DP slice; do not substitute a DP or TP collective for it.
  if ((gathered | sliced | (edge.residual_to.sharded ^ p.layout.sharded)) & CP) unsupported();
  if (sliced) {
    if (sliced != TP || gathered || (owes && owes != SumGroup::ATTN_TP) ||
        edge.residual_to != need.layout ||
        (edge.residual != p.layout && edge.residual != need.layout)) unsupported();
    ReduceUpdateRead fused;
    if (owes) read_fusion_args(fused, read, *owes, plain, true);
    const bool scatters_residual = edge.residual != edge.residual_to;
    return {[=](auto h, auto r, auto& b, const auto& norm, auto actual, const auto& call) {
      no_quant(call);
      auto local_call = call; local_call.options = {};
      if (owes) {
        if (auto result = run_read_fusions(fused.read_fusions, h, r, b, norm, actual,
                                          local_call, fused.read_fusion_indices)) return *result;
        h = runtime.attn_reduce_scatter(h, b);
      } else h = slice(h, runtime.attn_tp_size, runtime.attn_tp_rank).clone();
      if (scatters_residual && r.defined()) r = call.update->slice_residual_attn_tp(r);
      return actual->update_and_read(call.update, h, r, norm, {});
    }};
  }
  if ((edge.residual_to.sharded & ~p.layout.sharded) == TP) {
    if (edge.residual == edge.residual_to) {
      if (gathered || (owes && owes != SumGroup::ATTN_TP)) unsupported();
      if (runtime.attn_tp_size != runtime.tp_size)
        throw std::invalid_argument("a residual kept on each rank's attention-TP slice needs attention TP to span TP");
      return {[=](auto h, auto r, auto& b, const auto& norm, auto actual, const auto& call) -> ReadResult {
        no_quant(call);
        if (!h.size(0)) return {h, h};
        auto shard = owes ? runtime.attn_reduce_scatter(h, b)
                         : slice(h, runtime.tp_size, runtime.tp_rank).clone();
        auto result = actual->update_and_read(call.update, shard, r, norm, {});
        runtime.attn_gather_into(h, std::get<at::Tensor>(result.input), b);
        return {h, result.residual};
      }};
    }
    if ((owes && owes != SumGroup::TP) || edge.residual.sharded ||
        !(need.gathered_by_compute & TP) || edge.residual_to.sharded != TP) unsupported();
    return {[=](auto h, auto r, auto& b, const auto& norm, auto actual, const auto& call) {
      UpdateRead path; path.enters_stack = options.enters_stack;
      path.pre_move = [&](auto x, auto y) {
        return owes ? runtime.tp_reduce_scatter(x, y, b) : runtime.tp_slice(x, y, b);
      };
      return update_read(path, h, r, norm, actual, call);
    }};
  }
  if (gathered == TP) {
    if (owes || edge.residual != edge.residual_to || edge.residual_to != p.layout) unsupported();
    UpdateRead path; path.enters_stack = options.enters_stack;
    if (plain || edge.arrives_written) {
      if (!read->bind) path.read_gathers = read->gathering_reads;
      else for (std::size_t i = 0; i < read->gathering_reads.size(); ++i) path.read_gather_indices.push_back(i);
    }
    EntryStep result{update_step(path)};
    result.input_move = [=](const ReadResult& value, auto& b) -> ComputeInput {
      if (value.gathered) return value.input;
      if (const auto* tuple = std::get_if<std::vector<at::Tensor>>(&value.input)) {
        std::vector<at::Tensor> output;
        for (const auto& v : *tuple) output.push_back(runtime.attn_gather(v, b));
        return output;
      }
      return gather_with(std::get<at::Tensor>(value.input), b, runtime, options.attn_tp_gather);
    };
    result.input_gather_declared = bool(options.attn_tp_gather);
    result.input_retainable = !options.attn_tp_gather;
    return result;
  }
  const auto residual_cut = edge.residual.sharded & ~edge.residual_to.sharded;
  if (edge.residual_to != p.layout || (gathered && gathered != DP) ||
      (residual_cut && residual_cut != TP)) unsupported();
  const bool gathers_residual = edge.residual != edge.residual_to;
  if (!gathered) {
    if (!owes && !gathers_residual) {
      UpdateRead path; path.enters_stack = options.enters_stack;
      return {update_step(path)};
    }
    if (owes && gathers_residual && edge.residual_joins_sum) {
      if (owes != SumGroup::ATTN_TP || !plain) unsupported();
      return {[=](auto h, auto r, auto& b, const auto& norm, auto actual, const auto& call) -> ReadResult {
        no_quant(call);
        if (!h.size(0)) return {h, h};
        slice(h, runtime.tp_size, runtime.tp_rank).add_(r);
        return actual->read(runtime.sum(h, SumGroup::TP, b, false), norm, {});
      }};
    }
    if (owes && owes != SumGroup::ATTN_TP && owes != SumGroup::ATTN_CP &&
        (owes != SumGroup::TP || p.layout.sharded)) unsupported();
    ReduceUpdateRead path; path.gathers_residual = gathers_residual;
    std::vector<FfnInputFusion> selected;
    if (owes) {
      for (const auto& f : options.fusions) if (f.completes == owes) {
        path.fusions.push_back(f.run); selected.push_back(f);
      }
      read_fusion_args(path, read, *owes, plain, false);
      path.sum = [=](auto h, auto& b, bool quant) {
        return runtime.sum(h, *owes, b, *owes == SumGroup::ATTN_TP && quant);
      };
    }
    EntryStep result{[path](auto h, auto r, auto& b, const auto& norm, auto actual, const auto& call) {
      return reduce_update_read(path, h, r, b, norm, actual, call);
    }};
    if (!gathers_residual) result.ffn_fusions = std::move(selected);
    return result;
  }
  if (owes && owes != SumGroup::ATTN_TP && owes != SumGroup::ATTN_CP) unsupported();
  if (owes == SumGroup::ATTN_TP && !read->reads_before_dp_gather && plain && read->is_plain_norm) {
    return {[=](auto h, auto r, auto& b, const auto& norm, auto actual, const auto& call) {
      return dp_gather_sum_read(gathers_residual, runtime, h, r, b, norm, actual, call);
    }};
  }
  return {[=](auto h, auto r, auto& b, const auto& norm, auto actual, const auto& call) {
    return reduce_update_read_dp_gather(gathers_residual, owes, runtime, h, r, b, norm, actual, call);
  }};
}
}  // namespace

SumGroupResolver make_sum_group_resolver(std::shared_ptr<NcclGroup> tp,
    std::shared_ptr<NcclGroup> attn, std::shared_ptr<NcclGroup> moe,
    std::shared_ptr<NcclGroup> cp) {
  return [tp = std::move(tp), attn = std::move(attn), moe = std::move(moe),
          cp = std::move(cp)](SumGroup name) {
    std::shared_ptr<NcclGroup> group;
    const char* label = "unknown";
    switch (name) {
      case SumGroup::TP: group = tp; label = "TP"; break;
      case SumGroup::ATTN_TP: group = attn; label = "ATTN_TP"; break;
      case SumGroup::MOE_OUTPUT: group = moe; label = "MOE_OUTPUT"; break;
      case SumGroup::ATTN_CP: group = cp; label = "ATTN_CP"; break;
    }
    if (!group) throw std::invalid_argument(std::string("layer boundary sum group is not initialized: ") + label);
    return group;
  };
}

ExitRuntime make_exit_runtime(DpAttentionConfig config,
    std::shared_ptr<NcclGroup> tp, std::shared_ptr<NcclGroup> attn,
    const PackageKernels* kernels, SumGroupResolver resolve,
    decltype(ExitRuntime::sum_output) sum, std::shared_ptr<DpRowTransport> row_transport) {
  if (!tp || !attn || !resolve || !sum || tp->world_size() != config.topology.tp_size() ||
      tp->rank() != config.tp_rank || attn->world_size() != config.topology.attn_tp_size() ||
      attn->rank() != config.topology.attn_tp_rank(config.tp_rank))
    throw std::invalid_argument("layer boundary exit requires matching worker TP/attention groups");
  ExitRuntime runtime;
  runtime.resolve = std::move(resolve);
  runtime.sum_output = std::move(sum);
  auto context = [config, tp, attn, kernels, row_transport](ForwardBatch& b) {
    return RowContext{config, *tp, *attn, kernels, b.input_ids.size(0), row_transport.get()};
  };
  runtime.to_dp_local = [context, row_transport](ExitDpStep step, auto h, auto& b) {
    if (step == ExitDpStep::REDUCE_SCATTERV)
      return to_dp_local(DpReturn::REDUCE_SCATTERV, h, b, context(b));
    if (step == ExitDpStep::REDUCE_SCATTER)
      return row_transport ? dp_reduce_scatter_return(h, b, context(b))
                           : to_dp_local(DpReturn::REDUCE_SCATTER, h, b, context(b));
    return to_dp_local(DpReturn::SCATTER, h, b, context(b));
  };
  runtime.all_reduce_to_dp_local = [context](auto group, auto h, auto& b) {
    return all_reduce_to_dp_local(*group, h, b, context(b));
  };
  // Fixed one-node groups tile the attention DP x TP world. Elastic-world
  // layouts are not represented by ParallelTopology, as at the input boundary.
  runtime.can_use_dp_reduce_scatter = [config](auto&) {
    return config.topology.tp_size() ==
        config.topology.attn_dp_size() * config.topology.attn_tp_size();
  };
  runtime.can_use_dp_reduce_scatterv = [config](auto& b) {
    // Eager MLP sync publishes the rank partition on the host. A compact
    // verify graph changes its device-side row ownership on each replay.
    return b.dp_padding_mode == DpPaddingMode::SUM_LEN &&
        config.topology.attn_dp_size() == config.topology.tp_size() &&
        b.global_num_tokens_padded_cpu &&
        b.global_num_tokens_padded_cpu->size() == static_cast<std::size_t>(config.topology.tp_size());
  };
  runtime.ffn_has_tokens = [dp = config.topology.attn_dp_size() > 1](auto& b) {
    return dp ? b.global_dp_buffer_len > 0 : b.input_ids.defined() && b.input_ids.size(0) > 0;
  };
  return runtime;
}

BoundaryRuntime make_boundary_runtime(DpAttentionConfig config,
    std::shared_ptr<NcclGroup> tp, std::shared_ptr<NcclGroup> attn,
    const PackageKernels* kernels, SumGroupResolver resolve, decltype(BoundaryRuntime::sum) sum,
    std::shared_ptr<DpRowTransport> row_transport) {
  BoundaryRuntime runtime;
  runtime.tp_size = tp->world_size(); runtime.tp_rank = tp->rank();
  runtime.attn_tp_size = attn->world_size(); runtime.attn_tp_rank = attn->rank();
  runtime.resolve = std::move(resolve); runtime.sum = std::move(sum);
  // Captures own config/groups; every RowContext exists only for its call.
  auto context = [config, tp, attn, kernels, row_transport](ForwardBatch& b) {
    return RowContext{config, *tp, *attn, kernels, b.input_ids.size(0), row_transport.get()};
  };
  // move_rows keeps the plain gather: its rows may outlive the transport's
  // next gather.
  auto plain = [config, tp, attn, kernels](ForwardBatch& b) {
    return RowContext{config, *tp, *attn, kernels, b.input_ids.size(0)};
  };
  runtime.attn_gather = [context](auto h, auto& b) { return attn_tp_gather(h, context(b)); };
  runtime.attn_reduce_scatter = [context](auto h, auto& b) { return attn_tp_reduce_scatter(h, context(b)); };
  runtime.attn_gather_into = [attn](auto out, auto h, auto&) { attn->all_gather_into_tensor(out, h); };
  runtime.tp_gather = [tp](auto h, auto&) {
    auto shape = h.sizes().vec(); shape[0] *= tp->world_size();
    auto output = at::empty(shape, h.options()); tp->all_gather_into_tensor(output, h); return output;
  };
  runtime.tp_reduce_scatter = [context](auto h, auto r, auto& b) { return tp_reduce_scatter(h, r, context(b)); };
  runtime.tp_slice = [context](auto h, auto r, auto& b) { return tp_slice(h, r, context(b)); };
  if (row_transport) {
    runtime.dp_gather = [context](auto h, auto& b) { return dp_gather_input(h, b, context(b), false); };
    runtime.dp_gather_sum = [context](auto h, auto& b) { return dp_gather_input(h, b, context(b), true); };
  } else {
    runtime.dp_gather = [context](auto h, auto& b) { return dp_gather(h, b, context(b)); };
    runtime.dp_gather_sum = [context](auto h, auto& b) { return dp_gather_sum(h, b, context(b)); };
  }
  runtime.dp_scatter = [config, kernels](auto r, auto h, auto& b) { dp_scatter(r, h, b, config, kernels); };
  runtime.move_rows = [plain](auto h, auto rows, auto to, auto& b) { return move_rows(h, rows, to, b, plain(b)); };
  return runtime;
}
Layout input_rows(const EdgeContract& edge) {
  return {static_cast<std::uint8_t>(edge.need.layout.sharded |
      (edge.residual_to.sharded & edge.need.gathered_by_compute))};
}
EntryPath bind_entry(EdgeContract edge, const BoundaryRuntime& runtime, const EntryBinding& binding) {
  if (edge.produced.transform) {
    edge.need.read = transformed_read(edge.need.read, edge.produced.transform);
    edge.residual_joins_sum = false;
  }
  if (!edge.arriving_plain_add && !edge.produced.update)
    throw std::invalid_argument("an arrival must declare its update capability");
  const bool plain = edge.arriving_plain_add.value_or(edge.produced.update ? edge.produced.update->is_plain_add : false);
  const bool fused_plain = plain && edge.need.read->is_plain_norm;
  auto options = binding;
  if (!fused_plain) options.fusions.clear();
  auto entry = select_entry(edge, plain, runtime, options);
  EntryPath result;
  auto& prepare = result.prepare;
  prepare.read = edge.need.read; prepare.is_plain_add = plain; prepare.resolve = runtime.resolve;
  prepare.step = entry.step;
  if (edge.produced.always_partial) {
    auto completed = edge; completed.produced.always_partial = false; completed.residual_joins_sum = false;
    completed.arrives_written = false;
    auto alternative = options; alternative.fusions.clear(); alternative.attn_tp_gather = {};
    prepare.completed_step = select_entry(completed, plain, runtime, alternative).step;
    prepare.expected_sum = edge.produced.group;
    result.declared_sum = DeclaredSum{runtime.resolve(*edge.produced.group), {}, edge.produced.group};
  }
  if (options.enters_stack) {
    auto written = options; written.enters_stack = false; written.attn_tp_gather = {};
    auto written_edge = edge; written_edge.arrives_written = false;
    prepare.written_step = select_entry(written_edge, plain, runtime, written).step;
  }
  if (fused_plain) prepare.carried_fusions = binding.carried_fusions;
  for (const auto& f : edge.need.read->completing_fusions)
    if (f->carried && !f->scatters && (plain || f->accepts_update)) prepare.carried_read_fusions.push_back(f);
  result.input_rows = input_rows(edge); result.input_move = entry.input_move;
  result.input_gather_declared = entry.input_gather_declared; result.input_retainable = entry.input_retainable;
  result.attn_input_adapter = binding.attn_input_adapter;
  if (edge.produced.always_partial && edge.produced.group == SumGroup::ATTN_TP && !entry.ffn_fusions.empty())
    result.preserves_residual = entry.ffn_fusions.front().preserves_residual;
  if (edge.residual_to != edge.produced.layout) {
    result.capture_move = [runtime, edge](auto h, auto& b) {
      return runtime.move_rows(h, edge.residual_to, edge.produced.layout, b);
    };
    result.capture_move_allocates = bool(edge.residual_to.sharded & ~edge.produced.layout.sharded);
  }
  return result;
}
ExitMove bind_exit(const EdgeContract& edge, const BoundaryRuntime& runtime, TensorTransform gather) {
  const auto& p = edge.produced;
  auto update = p.update;
  if (!update) throw std::invalid_argument("an exit must declare its residual update");
  if (!update->applied_at_exit && !update->outlives_layer)
    throw std::invalid_argument("a deferred update must guarantee its lifetime across layers");
  if (edge.need.layout != edge.residual_to) unsupported();
  const auto to = edge.residual_to, residual = edge.residual;
  if (p.layout == residual) {
    if (to == residual) return {[](auto h, auto r, auto&) { return std::pair{h, r}; }};
    if (to.sharded == (residual.sharded & ~TP))
      return {[=](auto h, auto r, auto& b) {
        return std::pair{gather_with(update->update(h, r), b, runtime, gather), at::Tensor{}};
      }, false, false, true};
    unsupported();
  }
  const auto returned = residual.sharded & ~p.layout.sharded;
  if (returned == TP && (to == residual || to == p.layout)) {
    return {[=](auto h, auto r, auto& b) {
      h = p.may_reduce_scatter ? runtime.tp_reduce_scatter(h, {}, b).first
                              : slice(h, runtime.tp_size, runtime.tp_rank);
      if (to == residual) return std::pair{h, r};
      return std::pair{runtime.tp_gather(update->update(h, r), b), at::Tensor{}};
    }, p.may_reduce_scatter};
  }
  if (to != residual || (p.layout.sharded & ~residual.sharded) || returned != DP) unsupported();
  return {{}, false, true};
}
}  // namespace qvac_grid::layer_boundary
