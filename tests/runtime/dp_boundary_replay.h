#pragma once
#include "qvac_grid/layers/layer_boundary/ops.h"
#include "qvac_grid/layers/layer_boundary/residual.h"
#include "qvac_grid/layers/layer_boundary/row_transport.h"
#include "qvac_grid/layers/layer_boundary/prepare.h"
#include "qvac_grid/layers/layer_boundary/stage.h"
#include "qvac_grid/layers/layer_boundary/construction.h"
#include "qvac_grid/layers/layer_boundary/factories.h"
#include "qvac_grid/model_executor/forward_batch.h"
#include "qvac_grid/model_executor/forward_context.h"
#include "qvac_grid/kernels/package_kernels.h"
#include <numeric>

inline void check_dp_boundary(const std::shared_ptr<qvac_grid::NcclGroup>& tp,
    const std::shared_ptr<qvac_grid::NcclGroup>& attention,
    const qvac_grid::ParallelTopology& topology, qvac_grid::PackageKernels& kernels) {
  using namespace qvac_grid;
  namespace lb = qvac_grid::layer_boundary;
  const auto rank = tp->rank(), width = attention->world_size(), dp = topology.attn_dp_rank(rank);
  DpAttentionConfig config{topology, rank};
  const auto stream = c10::cuda::getStreamFromPool(false, tp->devices().front());
  const c10::cuda::CUDAStreamGuard guard(stream);
  const auto check = [](const at::Tensor& actual, const at::Tensor& expected, const char* name) {
    if (!at::equal(actual.cpu(), expected.cpu())) throw std::runtime_error(name);
  };
  const auto full = lb::Layout{};
  const auto local = lb::Layout::sharded_over({lb::TokenAxis::ATTN_DP}, topology.attn_dp_size(), 1, width);
  const auto sliced = lb::Layout::sharded_over(
      {lb::TokenAxis::ATTN_DP, lb::TokenAxis::ATTN_TP}, topology.attn_dp_size(), 1, width);
  for (auto dtype : {at::kFloat, at::kBFloat16}) {
    auto options = at::TensorOptions().device(at::kCUDA, tp->devices().front()).dtype(dtype);
    // Real parent-TP QKV gather, including DSA pre-gather and a fresh cache
    // per forward. Replaying with changed inputs must not reuse a host result.
    for (bool scattered : {false, true}) for (bool dsa : {false, true})
        for (bool has_hook : {false, true}) {
      lb::FactoryConfig attention_config;
      attention_config.tp_size = attention_config.attn_tp_size =
          attention_config.moe_dense_tp_size = tp->world_size();
      attention_config.enable_attn_tp_input_scattered = scattered;
      lb::AttnTpContext attention_context(attention_config,
          lb::AttentionContextConfig{0, dsa, true, true});
      ForwardBatch attention_batch;
      attention_batch.forward_mode = ForwardMode::EXTEND;
      attention_batch.input_ids = at::zeros({2 * tp->world_size()}, options.dtype(at::kLong));
      auto input = at::full({2, 3}, rank + 1, options);
      at::Tensor prepared, latent;
      AttentionBackend backend;
      auto project = [](lb::ComputeInput h, auto&) { return std::get<at::Tensor>(h) * 2; };
      lb::TpGather gather = [&](auto h, auto& b) { return lb::tp_gather(h, b, *tp); };
      auto forward = [&] {
        ForwardContextScope context({backend});
        lb::AttentionInputScope scope(attention_context, attention_batch);
        lb::QkvLatent hook = has_hook ? lb::QkvLatent(project) : lb::QkvLatent{};
        prepared = std::get<at::Tensor>(scattered
            ? lb::attn_input_scattered(input, attention_batch, hook, gather, attention_context)
            : lb::attn_input_default(input, attention_batch, hook, gather));
        if (has_hook) {
          latent = lb::AttnTpContext::fetch_qkv_latent();
          if (!latent.is_same(lb::AttnTpContext::fetch_qkv_latent()))
            throw std::runtime_error("attention projection cache did not retain output");
        }
      };
      auto verify = [&](int change) {
        auto expected = scattered ? at::empty({2 * tp->world_size(), 3}, options)
                                  : at::full_like(input, rank + 1 + change);
        if (scattered) for (int r = 0; r < tp->world_size(); ++r)
          expected.narrow(0, r * 2, 2).fill_(r + 1 + change);
        if (has_hook) check(latent, expected * 2, "attention QKV gather mismatch");
        if (scattered && (dsa || !has_hook))
          check(prepared, expected, "attention input pre-gather mismatch");
        else check(prepared, input, "attention unexpectedly moved local input");
      };
      forward(); verify(0);
      at::cuda::CUDAGraph attention_graph;
      attention_graph.capture_begin(); forward(); attention_graph.capture_end();
      input.add_(3); attention_graph.replay(); verify(3);
    }
    // Real attention-group completion and residual ownership under replay.
    auto update = lb::plain_add(attention);
    auto contribution = at::full({2, 3}, attention->rank() + 1, options);
    auto gathered_residual = update->gather_residual_attn_tp(contribution);
    for (std::int64_t r = 0; r < width; ++r)
      check(gathered_residual.narrow(0, r * 2, 2), at::full_like(contribution, r + 1),
            "residual attention gather mismatch");
    check(update->slice_residual_attn_tp(gathered_residual), contribution, "residual attention slice mismatch");
    auto written = at::full_like(contribution, 10);
    ForwardBatch residual_batch;
    at::Tensor snapshot, complete;
    auto residual_forward = [&] {
      lb::residual_batch::start(residual_batch);
      auto& state = lb::residual_batch::stream_of(residual_batch);
      state.residual = written;
      auto output = state.record(lb::UnreducedOutput(contribution.clone(), attention), update);
      snapshot = state.snapshot(output);
      output = state.complete(output);
      complete = lb::residual_batch::fold(output, residual_batch);
      lb::residual_batch::take_output(complete, residual_batch);
    };
    residual_forward();
    check(snapshot, at::full_like(snapshot, width * (width + 1) / 2 + 10), "residual snapshot reduction mismatch");
    check(complete, snapshot, "residual completion mismatch");
    at::cuda::CUDAGraph residual_graph;
    residual_graph.capture_begin(); residual_forward(); residual_graph.capture_end();
    contribution.add_(1);
    residual_graph.replay();
    check(complete, at::full_like(complete, width * (width + 1) / 2 + width + 10), "residual completion replay mismatch");
    check(snapshot, complete, "residual snapshot replay mismatch");
    check(written, at::full_like(written, 10), "residual completion modified source rows");
    // The consumer entry completes the previous stage, then reads the local
    // residual. Test both declared sums and dynamic partials under replay.
    for (bool declared : {false, true}) for (bool staged : {false, true}) {
      auto input = at::full_like(contribution, attention->rank() + 1);
      lb::EntryPreparation entry;
      entry.read = lb::norm_quant_readout();
      entry.resolve = [&](lb::SumGroup) { return attention; };
      if (declared) entry.expected_sum = lb::SumGroup::ATTN_TP;
      entry.step = entry.completed_step = [](auto hidden, auto residual, auto&,
          const auto& norm, lb::Read read, const auto& call) {
        return read->update_and_read(call.update, hidden, residual, norm, call.options);
      };
      lb::ReadNorm norm = [](auto hidden, auto residual, const auto&) -> lb::ReadResult {
        auto value = residual.defined() ? hidden + residual : hidden;
        return {std::vector<at::Tensor>{value * 2, value * 3}, value};
      };
      lb::ReadResult result;
      lb::EntryPath stage_path;
      stage_path.prepare = entry;
      lb::StagePlan stage_plan;
      stage_plan.norm = norm;
      stage_plan.paths[lb::BatchVariant::ORDINARY].entry = stage_path;
      lb::StageBoundary stage(stage_plan, {});
      at::Tensor captured, captured_gathered;
      auto forward = [&] {
        lb::residual_batch::start(residual_batch);
        auto& state = *residual_batch.residual_stream;
        state.residual = written;
        std::optional<lb::DeclaredSum> sum;
        if (declared) sum = lb::DeclaredSum{attention, [&](auto value) {
          attention->inplace_all_reduce(value); return value;
        }, lb::SumGroup::ATTN_TP};
        auto hidden = declared ? state.record(input.clone(), update, sum)
                               : state.record(lb::UnreducedOutput(input.clone(), attention), update);
        if (staged) {
          lb::StageCall call;
          call.read.options.quant_format = "fixture_tuple";
          call.capture = [&](const auto& value, bool owned) {
            if (owned) throw std::runtime_error("stage capture incorrectly retained residual");
            captured = value.clone();
          };
          call.capture_gathered = [&](const auto& value, bool owned) {
            if (owned) throw std::runtime_error("stage gathered capture incorrectly retained residual");
            captured_gathered = value.clone();
          };
          auto compute_input = stage.prepare(hidden, residual_batch, call);
          result = {compute_input, state.residual};
          if (state.pending) throw std::runtime_error("stage did not consume previous contribution");
        } else {
          auto [value, residual] = state.input(hidden);
          lb::PrepareCall call; call.update = update; call.pending = state.pending;
          call.options.quant_format = "fixture_tuple";
          result = lb::run_entry(entry, value, residual, residual_batch, norm, call);
          state.write(result.residual);
        }
      };
      auto verify = [&](int delta) {
        auto expected = at::full_like(input, width * (width + 1) / 2 + width * delta + 10);
        check(result.residual, expected, "entry residual mismatch");
        const auto& tuple = std::get<std::vector<at::Tensor>>(result.input);
        check(tuple.at(0), expected * 2, "entry tuple value mismatch");
        check(tuple.at(1), expected * 3, "entry tuple scale mismatch");
        check(written, at::full_like(written, 10), "entry modified source residual");
        if (staged) {
          check(captured, expected, "stage captured wrong producer rows");
          check(captured_gathered, expected, "stage captured wrong compute rows");
        }
      };
      forward(); verify(0);
      at::cuda::CUDAGraph entry_graph;
      entry_graph.capture_begin(); forward(); entry_graph.capture_end();
      input.add_(1); entry_graph.replay(); verify(1);
    }
    // The stage transport validates and completes the actual attention-group
    // output, or leaves its sum to the stream, before any residual update.
    for (bool defer : {false, true}) for (bool writes : {false, true}) {
      struct Transport : lb::ComputeTransport {
        void release() override { input = at::Tensor{}; }
      };
      int stage;
      lb::TransportRows rows{local, local, local, lb::SumGroup::ATTN_TP, {}};
      lb::RowTransport transport{{{lb::BatchVariant::ORDINARY, rows}},
          [defer](auto input, auto&, const auto&, const auto& rows, const auto&) {
            auto invocation = std::make_shared<Transport>();
            invocation->input = input;
            invocation->rows = rows;
            invocation->defers_sum = defer;
            return invocation;
          }, {}};
      auto input = at::full_like(contribution, attention->rank() + 1);
      at::Tensor result;
      auto forward = [&] {
        lb::residual_batch::start(residual_batch);
        residual_batch.residual_stream->residual = written;
        auto operand = lb::bind_transport(&stage, transport, lb::BatchVariant::ORDINARY, input, residual_batch);
        lb::TransportExit exit(&stage, residual_batch, update, writes,
            [&](lb::SumGroup) { return attention; });
        lb::LayerOutput hidden;
        exit.run([&](auto& scope) { hidden = scope.finish(lb::UnreducedOutput(operand.clone(), attention)); });
        if (residual_batch.residual_stream->transport) throw std::runtime_error("transport was not released");
        result = lb::residual_batch::fold(hidden, residual_batch);
      };
      forward();
      check(result, at::full_like(result, width * (width + 1) / 2 + 10), "transport reduction mismatch");
      at::cuda::CUDAGraph transport_graph;
      transport_graph.capture_begin(); forward(); transport_graph.capture_end();
      input.add_(1); transport_graph.replay();
      check(result, at::full_like(result, width * (width + 1) / 2 + width + 10), "transport reduction replay mismatch");
      check(written, at::full_like(written, 10), "transport changed source residual");
    }
    for (bool max_len : {false, true}) {
      const auto local_rows = width * 2;
      std::vector<std::int64_t> counts(topology.attn_dp_size(), local_rows);
      if (!max_len && topology.attn_dp_size() > 1)
        for (std::int64_t i = 0; i < topology.attn_dp_size(); ++i) counts[i] = (i % 3) * width;
      ForwardBatch batch;
      batch.global_dp_buffer_len = std::accumulate(counts.begin(), counts.end(), std::int64_t{0});
      batch.global_num_tokens_gpu = at::tensor(counts, at::kLong).to(options.device());
      batch.dp_padding_mode = max_len ? DpPaddingMode::MAX_LEN : DpPaddingMode::SUM_LEN;
      batch.input_ids = at::empty({local_rows}, options.dtype(at::kLong));
      lb::RowContext context{config, *tp, *attention, &kernels, local_rows};
      auto resolve = lb::make_sum_group_resolver(tp, attention, tp);
      auto runtime = lb::make_boundary_runtime(config, tp, attention, &kernels, resolve,
          [resolve](auto h, auto group, auto&, bool) { resolve(group)->inplace_all_reduce(h); return h; });
      for (bool before_gather : {false, true}) for (bool declared : {false, true}) {
        lb::EdgeContract edge;
        edge.produced.layout = local;
        edge.produced.group = lb::SumGroup::ATTN_TP;
        edge.produced.always_partial = true;
        edge.produced.update = update;
        edge.need.layout = full;
        edge.need.read = lb::norm_readout(before_gather);
        edge.residual = edge.residual_to = local;
        lb::StageConstruction construction;
        construction.boundary = runtime;
        construction.variants.attn_tp_size = width;
        lb::EdgeContract outgoing;
        outgoing.produced.layout = full;
        outgoing.need.layout = outgoing.residual = outgoing.residual_to = local;
        auto declaration = lb::ffn_declaration();
        lb::ReadNorm norm = [](auto h, auto r, const auto&) -> lb::ReadResult {
          auto value = r.defined() ? h + r : h;
          return {value * 2, value};
        };
        std::shared_ptr<lb::StageBoundary> stacked;
        if (declared) {
          lb::FactoryConfig factory;
          factory.tp_size = factory.moe_dense_tp_size = topology.tp_size();
          factory.attn_tp_size = width; factory.attn_dp_size = topology.attn_dp_size();
          factory.attn_dp_enabled = topology.attn_dp_size() > 1;
          auto attn = lb::attention_declaration(); attn.update = update;
          declaration.read = edge.need.read;
          declaration.dense_tp_size = topology.tp_size();
          const auto connections = lb::connect_line(
              {lb::declare_attn(attn), lb::declare_ffn(declaration), lb::declare_attn()}, factory);
          edge = connections[1].entries.at(lb::BatchVariant::ORDINARY);
          outgoing = connections[2].exits.at(lb::BatchVariant::ORDINARY);
          construction.runtime.resolve = resolve;
          construction.exit_config.tp_size = topology.tp_size();
          construction.exit_config.dp_attention = factory.attn_dp_enabled;
          lb::LayerStack stack(factory, construction);
          auto stages = stack.append_stages({{lb::declare_attn(attn), norm, {}},
                                            {lb::declare_ffn(declaration), norm, {}}});
          stack.append_stages({{lb::declare_attn(), norm, {}}});
          stack.close();
          stacked = stages[1];
        }
        lb::StagePlan plan(lb::StageKind::FFN, norm,
            {{lb::BatchVariant::ORDINARY, {edge, outgoing, {}}}}, construction);
        if (!stacked) stacked = std::make_shared<lb::StageBoundary>(plan, declaration);
        const auto& stage = *stacked;
        auto producer = at::full({local_rows, 3}, attention->rank() + 1, options);
        at::Tensor operand, saved;
        auto prepare = [&] {
          lb::residual_batch::start(batch);
          auto& state = *batch.residual_stream;
          state.residual = at::full_like(producer, 17);
          const auto owes = edge.produced.group ? std::optional{lb::DeclaredSum{
              attention, {}, lb::SumGroup::ATTN_TP}} : std::nullopt;
          auto hidden = state.record(producer.clone(), update, owes);
          operand = std::get<at::Tensor>(stage.prepare(hidden, batch));
          saved = state.residual;
          if (state.pending) throw std::runtime_error("bound entry left producer pending");
        };
        auto verify_entry = [&](int delta) {
          const auto total = width * (width + 1) / 2 + width * delta + 17;
          check(operand, at::full_like(operand, total * 2), "bound DP entry compute mismatch");
          // The no-sum path reads locally before gathering, even when the
          // read permits a fused gather+sum. ATTN_TP1 declares no owed sum.
          auto expected = at::full_like(saved, before_gather || !edge.produced.group ? total : 0);
          expected.narrow(0, 0, counts[dp]).fill_(total);
          check(saved, expected, "bound DP entry residual mismatch");
        };
        prepare(); verify_entry(0);
        at::cuda::CUDAGraph bound_graph;
        bound_graph.capture_begin(); prepare(); bound_graph.capture_end();
        producer.add_(1); bound_graph.replay(); verify_entry(1);
      }
      auto expected_global = at::empty({batch.global_dp_buffer_len, 3}, options);
      std::int64_t offset = 0;
      for (std::int64_t i = 0; i < topology.attn_dp_size(); ++i) {
        expected_global.narrow(0, offset, counts[i]).fill_(i + 1);
        offset += counts[i];
      }
      auto input = at::full({2, 3}, dp + 1, options);
      auto residual = at::full({local_rows, 3}, 17, options);
      auto residual_before = residual.clone();
      at::Tensor gathered, returned, returned_slice;
      auto forward = [&] {
        gathered = lb::move_rows(input, sliced, full, batch, context);
        returned = lb::move_rows(gathered, full, local, batch, context);
        returned_slice = lb::move_rows(gathered, full, sliced, batch, context);
      };
      auto verify = [&](int delta) {
        check(gathered, expected_global + delta, "boundary gather order mismatch");
        auto expected_local = at::zeros({local_rows, 3}, options);
        expected_local.narrow(0,0,counts[dp]).fill_(dp + 1 + delta);
        check(returned, expected_local, "boundary DP return mismatch");
        check(returned_slice, expected_local.narrow(0, attention->rank() * 2, 2), "boundary TP slice mismatch");
        check(residual, residual_before, "compute row transport changed source residual");
      };
      forward(); verify(0);
      batch.dp_local_start_pos = at::Tensor{}; batch.dp_local_num_tokens = at::Tensor{};
      at::cuda::CUDAGraph graph;
      graph.capture_begin(); forward(); graph.capture_end();
      for (int delta : {1, 2}) {
        input.fill_(dp + 1 + delta); graph.replay(); verify(delta);
      }
      // Eager full-DP ranks own exactly their padded row count, including zero.
      if (width == 1) {
        ForwardBatch packed;
        packed.dp_padding_mode = DpPaddingMode::SUM_LEN;
        packed.global_num_tokens_padded_cpu = counts;
        packed.input_ids = at::empty({counts[dp]}, options.dtype(at::kLong));
        auto exit = lb::make_exit_runtime(config, tp, attention, &kernels, resolve, runtime.sum);
        TORCH_CHECK(exit.can_use_dp_reduce_scatterv(packed));
        auto rows = at::arange(batch.global_dp_buffer_len, options).reshape({-1, 1});
        auto partials = rows + rank;
        auto local = exit.to_dp_local(lb::ExitDpStep::REDUCE_SCATTERV, partials, packed);
        const auto first = std::accumulate(counts.begin(), counts.begin() + dp, std::int64_t{0});
        const auto world = tp->world_size();
        check(local, rows.narrow(0, first, counts[dp]) * world + world * (world - 1) / 2,
              "packed FFN return reduced the wrong rows");
      }
      // FFN partial return with a fixed local capacity.
      auto partial = at::full({batch.global_dp_buffer_len, 3}, rank + 1, options);
      auto original = partial.clone();
      auto expected = at::zeros({local_rows, 3}, options);
      expected.narrow(0,0,counts[dp]).fill_(topology.tp_size() * (topology.tp_size() + 1) / 2);
      at::Tensor summed;
      auto sum = [&] {
        summed = max_len ? lb::to_dp_local(lb::DpReturn::REDUCE_SCATTER, partial, batch, context)
                        : lb::all_reduce_to_dp_local(*tp, partial, batch, context);
      };
      sum(); check(summed, expected, "boundary FFN output reduction mismatch");
      partial.copy_(original);
      at::cuda::CUDAGraph sum_graph;
      sum_graph.capture_begin(); sum(); sum_graph.capture_end();
      partial.copy_(original); sum_graph.replay();
      check(summed, expected, "boundary FFN output graph mismatch");
      // Full producer exit selects a DP return before compute, then the
      // consumer completes owed work. Cover terminal/eager and deferred paths,
      // producer-written residuals, empty SUM_LEN shards and changed replay.
      AttentionBackend backend;
      ForwardContextScope forward_context({backend});
      for (bool terminal : {false, true}) for (bool writes : {false, true})
          for (bool declared : {false, true}) {
        lb::StagePlan plan;
        plan.terminal = terminal;
        auto& path = plan.paths[lb::BatchVariant::ORDINARY];
        auto producer_update = std::make_shared<lb::ResidualUpdate>(*lb::plain_add(attention));
        producer_update->applied_at_exit = writes;
        path.output.update = producer_update;
        path.output.group = lb::SumGroup::TP;
        path.output.may_defer_to_next = !writes;
        path.output.may_reduce_scatter = true;
        lb::EdgeContract output_edge;
        output_edge.produced = path.output;
        output_edge.produced.layout = full;
        output_edge.need.layout = local;
        output_edge.residual = output_edge.residual_to = local;
        auto bound_exit = lb::bind_exit(output_edge, runtime);
        path.returns_over_dp = bound_exit.returns_over_dp;
        path.output_move = bound_exit.output_move;
        path.output_move_completes_sum = bound_exit.output_move_completes_sum;
        plan.runtime = lb::make_exit_runtime(config, tp, attention, &kernels,
            resolve, runtime.sum);
        if (plan.runtime.resolve(lb::SumGroup::ATTN_TP) != attention ||
            plan.runtime.resolve(lb::SumGroup::MOE_OUTPUT) != tp ||
            !plan.runtime.can_use_dp_reduce_scatter(batch) ||
            plan.runtime.ffn_has_tokens(batch) != (topology.attn_dp_size() > 1
                ? batch.global_dp_buffer_len > 0 : batch.input_ids.size(0) > 0))
          throw std::runtime_error("bound exit runtime group/token facts differ");
        ForwardBatch votes;
        votes.input_ids = at::empty({0}, options.dtype(at::kLong));
        votes.global_dp_buffer_len = 1;
        if (plan.runtime.ffn_has_tokens(votes) != (topology.attn_dp_size() > 1))
          throw std::runtime_error("idle shard must vote using global FFN rows");
        votes.global_dp_buffer_len = 0;
        if (plan.runtime.ffn_has_tokens(votes))
          throw std::runtime_error("empty global FFN must not defer a sum");
        lb::ExitConfig facts;
        facts.tp_size = topology.tp_size(); facts.dp_attention = true;
        facts.post_experts_single_sum = true;
        lb::StageConstruction construction;
        construction.boundary = runtime;
        construction.runtime = plan.runtime;
        construction.exit_config = facts;
        construction.terminal = terminal;
        construction.variants.attn_tp_size = width;
        lb::EdgeContract incoming;
        incoming.produced.layout = incoming.need.layout = incoming.residual = incoming.residual_to = full;
        auto declaration = lb::ffn_declaration();
        if (declared) {
          lb::FactoryConfig factory;
          factory.tp_size = factory.moe_dense_tp_size = topology.tp_size();
          factory.attn_tp_size = width; factory.attn_dp_size = topology.attn_dp_size();
          factory.attn_dp_enabled = topology.attn_dp_size() > 1;
          factory.boundary_reduction = "rs";
          declaration.update = producer_update; declaration.terminal = terminal;
          declaration.dense_tp_size = topology.tp_size();
          const auto connections = lb::connect_line(
              {lb::declare_attn(), lb::declare_ffn(declaration)}, factory);
          incoming = connections[1].entries.at(lb::BatchVariant::ORDINARY);
          output_edge = connections[2].exits.at(lb::BatchVariant::ORDINARY);
        }
        lb::StagePlan bound(lb::StageKind::FFN, {},
            {{lb::BatchVariant::ORDINARY, {incoming, output_edge, {}}}}, construction);
        lb::StageBoundary stage(bound, declaration);
        auto producer = at::full_like(partial, rank + 1);
        at::Tensor final;
        auto finish = [&] {
          lb::residual_batch::start(batch);
          batch.residual_stream->residual = residual;
          auto invocation = stage.exit(batch);
          auto& output = std::get<lb::FfnExit>(invocation);
          lb::LayerOutput hidden;
          output.run([&](auto& e) { hidden = e.finish(producer.clone()); });
          final = writes ? lb::residual_batch::written_residual(batch)
                         : lb::residual_batch::fold(hidden, batch);
        };
        auto verify_exit = [&](int delta) {
          auto want = at::full_like(residual, 17);
          want.narrow(0, 0, counts[dp]).add_(topology.tp_size() * (topology.tp_size() + 1) / 2 +
                                          topology.tp_size() * delta);
          check(final, want, "stage DP exit completion mismatch");
          check(residual, residual_before, "stage exit changed source residual");
          if (get_forward_context().defer_moe_finalize)
            throw std::runtime_error("stage exit leaked finalize scope");
        };
        finish(); verify_exit(0);
        at::cuda::CUDAGraph exit_graph;
        exit_graph.capture_begin(); finish(); exit_graph.capture_end();
        producer.add_(1); exit_graph.replay(); verify_exit(1);
      }
      // Partial attention output gather must sum within each attention group.
      auto attn_partial = at::full({local_rows, 3}, attention->rank() + 1, options);
      auto total = lb::dp_gather_sum(attn_partial, batch, context);
      check(total, at::full_like(total, width * (width + 1) / 2), "boundary partial gather mismatch");
    }
    // Uneven tensor_split: preserve every remainder row and residual aliasing.
    lb::RowContext context{config, *tp, *attention, &kernels, 0};
    auto input = at::arange((topology.tp_size() * 2 + 1) * 3, options).reshape({-1, 3});
    auto residual = input + 100;
    const auto begin = rank * 2 + (rank > 0 ? 1 : 0);
    const auto length = 2 + (rank == 0);
    auto [output, view] = lb::tp_slice(input, residual, context);
    check(output, input.narrow(0,begin,length), "boundary uneven TP cut mismatch");
    check(view, residual.narrow(0,begin,length), "boundary residual cut mismatch");
    if (output.is_alias_of(input) || !view.is_alias_of(residual)) throw std::runtime_error("boundary ownership mismatch");
    auto partial = at::full({topology.tp_size() * 2,3}, rank + 1, options);
    auto [reduced, res] = lb::tp_reduce_scatter(partial, residual, context);
    check(reduced, at::full_like(reduced, topology.tp_size() * (topology.tp_size() + 1) / 2), "boundary TP reduce-scatter mismatch");
    check(res, residual.narrow(0,begin,length), "boundary reduction residual mismatch");
  }
}
