#include "qvac_grid/layers/moe/marlin_runner.h"
#include "qvac_grid/model_executor/breakable_cuda_graph.h"
#include "qvac_grid/model_executor/forward_context.h"
#include <algorithm>
#include <stdexcept>
#include <string>
#include <utility>
namespace qvac_grid {
namespace {
struct Alignment {
  at::Tensor sorted;
  at::Tensor experts;
  at::Tensor count;
};

Alignment align_topk(const MarlinMoeKernels &ops, const at::Tensor &topk_ids,
                     std::int64_t experts, std::int64_t block_size) {
  // fused_marlin_moe without an expert map: the count is int32
  // {padded tokens, inactive prefix blocks} (return_inactive_prefix_count).
  const auto int_options = topk_ids.options().dtype(at::kInt);
  Alignment result;
  result.count = at::empty({2}, int_options);
  if (topk_ids.size(0) == 1 && topk_ids.size(1) <= 32) {
    // Single-token decode: distinct top-k ids, one block per expert.
    result.sorted = at::empty({topk_ids.size(1) * block_size}, int_options);
    result.experts = at::empty({topk_ids.size(1)}, int_options);
    ops.moe_align_single_token(topk_ids, block_size, result.sorted,
                               result.experts, result.count);
    return result;
  }
  const std::int64_t numel = topk_ids.numel();
  std::int64_t max_tokens_padded =
      numel < experts + 1 ? numel * block_size
                          : numel + (experts + 1) * (block_size - 1);
  max_tokens_padded = (max_tokens_padded + 3) / 4 * 4;
  result.sorted = at::empty({max_tokens_padded}, int_options);
  result.experts = at::empty(
      {(max_tokens_padded + block_size - 1) / block_size}, int_options);
  at::Tensor cumsum = at::empty({experts + 2}, int_options);
  ops.moe_align_block_size(topk_ids, experts + 1, block_size, result.sorted,
                           result.experts, result.count, cumsum, true, false,
                           true);
  return result;
}

at::Tensor marlin_temporary(const at::Tensor &like, std::int64_t size_n,
                            std::int64_t sorted_count, std::int64_t block_size,
                            std::int64_t num_sms) {
  // workspace = min(max_workspace_size, sms * 4).
  const std::int64_t sms_times_four = num_sms * 4;
  std::int64_t count =
      std::min(size_n * sorted_count, sms_times_four * block_size * 256);
  if (block_size == 8)
    count *= 2;
  return at::empty({count}, like.options().dtype(at::kFloat));
}

} // namespace

std::vector<MarlinBlockSizeRange>
marlin_moe_block_size_ranges(const json::Value &table,
                             std::string_view device_name) {
  if (table.at("format_version").integer() != 1)
    throw std::runtime_error("marlin_moe: unsupported format_version");
  std::vector<std::pair<std::string, MarlinBlockSizeRange>> all;
  for (const auto &entry : table.at("block_size_m").array()) {
    MarlinBlockSizeRange range;
    range.num_experts = entry.at("num_experts").integer();
    range.top_k = entry.at("top_k").integer();
    range.hidden_size = entry.at("hidden_size").integer();
    range.intermediate_size = entry.at("intermediate_size").integer();
    range.min_tokens = entry.at("min_tokens").integer();
    range.max_tokens = entry.at("max_tokens").integer();
    range.block_size_m = entry.at("block_size_m").integer();
    const std::string &device = entry.at("device_name").string();
    if (device.empty() || range.num_experts < 1 || range.top_k < 1 ||
        range.hidden_size < 1 || range.intermediate_size < 1 ||
        range.min_tokens < 1 || range.max_tokens < range.min_tokens)
      throw std::runtime_error(
          "marlin_moe: each block_size_m entry needs a device_name, positive "
          "shape and 1 <= min_tokens <= max_tokens");
    // moe_wna16_marlin's tiles: 8 (m_block_size_8) and thread_m_blocks 1-4.
    if (range.block_size_m != 8 && range.block_size_m != 16 &&
        range.block_size_m != 32 && range.block_size_m != 48 &&
        range.block_size_m != 64)
      throw std::runtime_error(
          "marlin_moe: block_size_m must be one of 8, 16, 32, 48, 64");
    for (const auto &[other_device, other] : all)
      if (other_device == device && other.num_experts == range.num_experts &&
          other.top_k == range.top_k && other.hidden_size == range.hidden_size &&
          other.intermediate_size == range.intermediate_size &&
          other.min_tokens <= range.max_tokens &&
          range.min_tokens <= other.max_tokens)
        throw std::runtime_error("marlin_moe: overlapping block_size_m ranges "
                                 "for one shape on " + device);
    all.emplace_back(device, range);
  }
  std::vector<MarlinBlockSizeRange> result;
  for (const auto &[device, range] : all)
    if (device == device_name)
      result.push_back(range);
  return result;
}

std::int64_t
marlin_moe_block_size(std::int64_t tokens, std::int64_t top_k,
                      std::int64_t num_experts, std::int64_t hidden_size,
                      std::int64_t intermediate_size,
                      const std::vector<MarlinBlockSizeRange> &ranges) {
  for (const auto &range : ranges)
    if (range.num_experts == num_experts && range.top_k == top_k &&
        range.hidden_size == hidden_size &&
        range.intermediate_size == intermediate_size &&
        tokens >= range.min_tokens && tokens <= range.max_tokens)
      return range.block_size_m;
  // Marlin occupancy heuristic.  A fixed block of 8 is only
  // appropriate for decode; at 10K prefill it creates eight times as many
  // expert tiles as the selected block of 64.
  std::int64_t block_size = 64;
  for (const std::int64_t candidate : {8, 16, 32, 48, 64}) {
    block_size = candidate;
    if (static_cast<double>(tokens * top_k) /
            static_cast<double>(num_experts * candidate) <
        0.9) {
      break;
    }
  }
  return block_size;
}

namespace {
MarlinMoeTrace marlin_projections(const at::Tensor &hidden_states,
                                const StandardTopKOutput &routing,
                                const MarlinMoeQuantInfo &quant,
                                const MoeRunnerConfig &config,
                                const MarlinMoeKernels &ops, int64_t num_sms,
                                std::int64_t block_size, const MarlinMoeTrace *replay_alignment) {
  const std::int64_t tokens = hidden_states.size(0);
  const std::int64_t topk = config.top_k;
  // fused_marlin_moe: N = w2.shape[1] * 16, the (padded) Marlin intermediate.
  const std::int64_t intermediate = quant.w2_qweight.size(1) * 16;
  // fused_marlin_moe: E = w1.shape[0], the rank's local experts. Under
  // expert parallelism the dispatcher already mapped foreign experts to the
  // -1 drop sentinel, so the alignment covers the local experts only and the
  // dropped slots land in the skipped inactive prefix with zeroed outputs.
  const std::int64_t experts = config.num_local_experts;
  const auto int_options = hidden_states.options().dtype(at::kInt);
  // A per-call workspace of four blocks per SM is zeroed before the routes are
  // aligned, so the align kernel launches right before the GEMM.
  at::Tensor workspace = at::zeros({num_sms * 4}, int_options);
  Alignment alignment;
  if (replay_alignment) {
    alignment={replay_alignment->sorted_token_ids,replay_alignment->expert_ids,
               replay_alignment->num_tokens_post_padded};
    for (const auto& t : {alignment.sorted,alignment.experts,alignment.count})
      if(t.dim()!=1 || t.scalar_type()!=at::kInt ||
         t.device()!=hidden_states.device() || !t.is_contiguous())
        throw std::invalid_argument("invalid Marlin replay alignment");
    if(alignment.count.numel()!=2 || alignment.sorted.numel()==0 ||
       alignment.experts.numel()<(alignment.sorted.numel()+block_size-1)/block_size)
      throw std::invalid_argument("invalid Marlin replay alignment capacity");
  } else {
    alignment=align_topk(ops,routing.topk_ids,experts,block_size);
  }
  at::Tensor empty_int = at::empty({0}, int_options);
  at::Tensor empty_bf16 = at::empty({0}, hidden_states.options());
  const std::int64_t expanded_tokens = tokens * topk;
  const std::int64_t gate_up_width = 2 * intermediate;
  // Uninitialized: the down GEMM writes (or zeroes) every row.
  at::Tensor intermediate_cache13 =
      at::empty({expanded_tokens * std::max(gate_up_width, config.hidden_size)},
                hidden_states.options());
  at::Tensor gate_up =
      intermediate_cache13.narrow(0, 0, expanded_tokens * gate_up_width)
          .view({expanded_tokens, gate_up_width});
  MarlinMoeGemmCall first{
      .a = hidden_states,
      .c = gate_up,
      .b_q_weight = quant.w13_qweight,
      .b_bias = empty_bf16,
      .b_scales = quant.w13_scales,
      .global_scale = quant.w13_global_scale.defined() ? quant.w13_global_scale : empty_bf16,
      .b_zeros = empty_bf16,
      .g_idx = empty_int,
      .perm = empty_int,
      .workspace = workspace,
      .sorted_token_ids = alignment.sorted,
      .expert_ids = alignment.experts,
      .num_tokens_post_padded = alignment.count,
      .topk_weights = routing.topk_weights,
      .a_tmp = empty_bf16,
      .c_tmp = (quant.use_atomic_add ? at::empty({0}, hidden_states.options().dtype(at::kFloat)) : marlin_temporary(hidden_states, 2 * intermediate,
                                alignment.sorted.numel(), block_size, num_sms)),
      .moe_block_size = block_size,
      .top_k = topk,
      .mul_topk_weights = false,
      .size_m = tokens,
      .size_n = gate_up_width,
      .size_k = config.hidden_size,
      .num_groups = quant.w13_scales.size(1),
      .group_size = config.hidden_size / quant.w13_scales.size(1),
      .use_atomic_add = quant.use_atomic_add,
      .use_fp32_reduce = true};
  ops.marlin_moe_gemm(first);
  // fused_marlin_moe's gated SiLU. With clamp_limit it is swiglu_limit_func:
  // on SM90 with D % 16 == 0 the fused rounded kernel
  // (silu_and_mul_with_activation_rounding), bit-identical to the eager
  // clamp / silu / mul it falls back to otherwise (which clamps only a
  // positive limit). Without a limit it is silu_and_mul's fast-math kernel.
  at::Tensor activated;
  if (!config.swiglu_limit) {
    if (!ops.silu_and_mul)
      throw std::runtime_error(
          "Marlin routed experts without swiglu_limit need the package's "
          "fast-math activation module");
    activated =
        at::empty({expanded_tokens, intermediate}, hidden_states.options());
    ops.silu_and_mul(gate_up, activated);
  } else if (intermediate % 16 == 0) {
    if (!ops.silu_and_mul_with_activation_rounding)
      throw std::runtime_error(
          "Marlin routed experts with swiglu_limit need the package's "
          "rounded activation module");
    activated =
        at::empty({expanded_tokens, intermediate}, hidden_states.options());
    ops.silu_and_mul_with_activation_rounding(gate_up, activated,
                                              *config.swiglu_limit);
  } else {
    const double limit = *config.swiglu_limit;
    at::Tensor gate = gate_up.narrow(1, 0, intermediate);
    at::Tensor up = gate_up.narrow(1, intermediate, intermediate);
    if (limit > 0.0) {
      gate = at::clamp_max(gate, limit);
      up = at::clamp(up, -limit, limit);
    }
    activated = at::silu(gate) * up;
  }
  at::Tensor down =
      intermediate_cache13.narrow(0, 0, expanded_tokens * config.hidden_size)
          .view({expanded_tokens, config.hidden_size});
  MarlinMoeGemmCall second{
      .a = activated,
      .c = down,
      .b_q_weight = quant.w2_qweight,
      .b_bias = empty_bf16,
      .b_scales = quant.w2_scales,
      .global_scale = quant.w2_global_scale.defined() ? quant.w2_global_scale : empty_bf16,
      .b_zeros = empty_bf16,
      .g_idx = empty_int,
      .perm = empty_int,
      .workspace = workspace,
      .sorted_token_ids = alignment.sorted,
      .expert_ids = alignment.experts,
      .num_tokens_post_padded = alignment.count,
      .topk_weights = routing.topk_weights,
      .a_tmp = empty_bf16,
      .c_tmp = (quant.use_atomic_add ? at::empty({0}, hidden_states.options().dtype(at::kFloat)) : marlin_temporary(hidden_states, config.hidden_size,
                                alignment.sorted.numel(), block_size, num_sms)),
      .moe_block_size = block_size,
      .top_k = 1,
      .mul_topk_weights = true,
      .size_m = tokens * topk,
      .size_n = config.hidden_size,
      .size_k = intermediate,
      .num_groups = quant.w2_scales.size(1),
      .group_size = intermediate / quant.w2_scales.size(1),
      .use_atomic_add = quant.use_atomic_add,
      .use_fp32_reduce = true,
      .zero_inactive_output = true};
  ops.marlin_moe_gemm(second);
  MarlinMoeTrace trace;
  trace.gate_up = std::move(gate_up);
  trace.activated = std::move(activated);
  trace.down = down.view({tokens, topk, config.hidden_size}).contiguous();
  trace.sorted_token_ids = std::move(alignment.sorted);
  trace.expert_ids = std::move(alignment.experts);
  trace.num_tokens_post_padded = std::move(alignment.count);
  return trace;
}

std::int64_t projection_block_size(const at::Tensor& hidden, const MarlinMoeQuantInfo& quant,
    const MoeRunnerConfig& config, const MarlinMoeKernels& ops) {
  return marlin_moe_block_size(hidden.size(0), config.top_k, config.num_experts,
      config.hidden_size, quant.w2_qweight.size(1) * 16, ops.block_size_ranges);
}
} // namespace

MarlinMoeTrace fused_marlin_moe(const at::Tensor& hidden, const StandardTopKOutput& routing,
    const MarlinMoeQuantInfo& quant, const MoeRunnerConfig& config, const MarlinMoeKernels& ops,
    std::int64_t num_sms, const MarlinMoeTrace* replay_alignment) {
  auto trace = marlin_projections(hidden, routing, quant, config, ops, num_sms,
      projection_block_size(hidden, quant, config, ops), replay_alignment);
  trace.output = quant.w13_global_scale.defined()
      ? ops.moe_sum_reduce(trace.down, config.routed_scaling_factor.value_or(1.0))
      : ops.topk_sum(trace.down);
  return trace;
}

void packed_marlin_moe_out(const at::Tensor& hidden, const StandardTopKOutput& routing,
    const MarlinMoeQuantInfo& quant, const MoeRunnerConfig& config, const MarlinMoeKernels& ops,
    std::int64_t num_sms, at::Tensor output) {
  // nonzero returns slots in token and top-k order. Repeated local assignments
  // to the same token keep their original reduction order.
  const auto owned = routing.topk_ids.ge(0);
  const auto slots = at::nonzero(owned.flatten()).flatten();
  if (slots.numel() == 0) {
    output.zero_();
    return;
  }
  const auto input = hidden.index_select(0, at::floor_divide(slots, config.top_k));
  const auto select = [&](const at::Tensor& values) {
    return values.flatten().index_select(0, slots).view({-1, 1});
  };
  StandardTopKOutput routes{select(routing.topk_weights), select(routing.topk_ids), {}};
  auto packed = config;
  packed.top_k = 1;
  // Packing changes Marlin's row addresses. The number of assignments per
  // expert, and hence its alignment tile, still comes from the original batch.
  const auto block = projection_block_size(hidden, quant, config, ops);
  auto trace = marlin_projections(input, routes, quant, packed, ops, num_sms, block, nullptr);
  auto map = at::full(routing.topk_ids.sizes(), -1, routing.topk_ids.options().dtype(at::kInt));
  map.flatten().index_copy_(0, slots, at::arange(slots.numel(), map.options()));
  const auto scale = quant.w13_global_scale.defined() ? config.routed_scaling_factor.value_or(1.0) : 1.0;
  ops.packed_sum(trace.down.squeeze(1), map, routing.topk_ids, scale, output);
}

namespace {
at::Tensor run_marlin_moe(const at::Tensor& hidden, const StandardTopKOutput& routing,
    const MarlinMoeQuantInfo& quant, const MoeRunnerConfig& config, const MarlinMoeKernels& ops,
    std::int64_t num_sms) {
  if (!has_forward_context() || !get_forward_context().is_prefill ||
      (get_is_capture_mode() && !BreakableCudaGraph::active()) ||
      !expert_parallel_packs_prefill(config, routing.topk_ids.numel(), hidden.element_size(),
                                     ops.l2_cache_bytes))
    return fused_marlin_moe(hidden, routing, quant, config, ops, num_sms).output;
  auto output = at::empty_like(hidden);
  // A breakable graph retains the fixed output address. The eager operation
  // allocates both expert intermediates from the current routes on each replay.
  (void)BreakableCudaGraph::eager({hidden, routing.topk_weights, routing.topk_ids, output},
      [quant, config, &ops, num_sms](const auto& args) {
        packed_marlin_moe_out(args[0], {args[1], args[2], {}}, quant, config, ops, num_sms, args[3]);
        return BreakableCudaGraph::Tensors{};
      }, true);
  return output;
}
} // namespace

std::unique_ptr<MoeRunner> make_marlin_moe_runner(const MoeRunnerConfig& config,
    const MarlinMoeKernels& ops, std::int64_t num_sms) {
  if (config.num_local_experts < config.num_experts) {
    if (!ops.prepare_packed_prefill || !ops.packed_sum)
      throw std::invalid_argument("Marlin expert parallelism requires packed prefill kernels");
    ops.prepare_packed_prefill(config);
  }
  MoeRunnerFunctions functions;
  functions.fused = [&ops, num_sms](const StandardDispatchOutput& input, const MoeQuantInfo& quant,
                                    const MoeRunnerConfig& config) {
    return StandardCombineInput{run_marlin_moe(input.hidden_states,
        std::get<StandardTopKOutput>(input.topk_output), dynamic_cast<const MarlinMoeQuantInfo&>(quant),
        config, ops, num_sms)};
  };
  return std::make_unique<MoeRunner>("marlin", config, std::move(functions));
}
} // namespace qvac_grid
