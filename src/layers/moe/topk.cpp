#include "qvac_grid/layers/moe/topk.h"
#include "qvac_grid/layers/moe/topk_triton.h"
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace qvac_grid {
namespace {
constexpr double renormalize_sum_epsilon = 1e-20;
void validate(const TopKConfig &c) {
  if (c.shared_experts.use_waterfill)
    throw std::invalid_argument("TopK: waterfill is not installed");
  if (c.top_k <= 0 || c.num_shared_topk_slots() < 0 ||
      c.num_shared_topk_slots() >= c.top_k)
    throw std::invalid_argument(
        "TopK: invalid top_k / num_fused_shared_experts");
  if (c.scoring_func != "softmax" && c.scoring_func != "sigmoid" &&
      c.scoring_func != "sqrtsoftplus")
    throw std::invalid_argument("TopK: unsupported scoring_func " +
                                c.scoring_func);
  if (c.sqrtsoftplus_log1p && c.scoring_func != "sqrtsoftplus")
    throw std::invalid_argument(
        "TopK: sqrtsoftplus_log1p requires sqrtsoftplus");
  if (c.use_grouped_topk &&
      (!c.topk_group || !c.num_expert_group || *c.topk_group <= 0 ||
       *c.num_expert_group < *c.topk_group))
    throw std::invalid_argument("TopK: invalid topk_group / num_expert_group");
  if (c.routed_scaling_factor && (!std::isfinite(*c.routed_scaling_factor) ||
                                  *c.routed_scaling_factor <= 0))
    throw std::invalid_argument("TopK: invalid routed_scaling_factor");
}
void inputs(const at::Tensor &h, const at::Tensor &r, const TopKConfig &c,
            std::optional<int64_t> live) {
  if (h.dim() != 2 || r.dim() != 2 || h.size(0) != r.size(0) ||
      h.device() != r.device() || !r.is_floating_point() ||
      c.top_k - c.num_shared_topk_slots() > r.size(1))
    throw std::invalid_argument(
        "TopK: incompatible hidden_states / router_logits");
  if (live && (*live < 0 || *live > r.size(0)))
    throw std::invalid_argument("TopK: invalid num_token_non_padded");
}
at::Tensor score(const at::Tensor &x, const TopKConfig &c) {
  if (c.scoring_func == "softmax")
    return x.softmax(-1);
  if (c.scoring_func == "sigmoid")
    return x.sigmoid();
  if (c.sqrtsoftplus_log1p)
    return at::where(x > 20, x, x.exp().log1p()).sqrt();
  return at::softplus(x).sqrt();
}
StandardTopKOutput finish(at::Tensor w, at::Tensor ids, const at::Tensor &r,
                          const TopKConfig &c, std::optional<int64_t> live) {
  if (c.fused_shared_experts_scaling_factor && c.num_shared_topk_slots())
    w.slice(1, w.size(1) - c.num_shared_topk_slots())
        .mul_(*c.fused_shared_experts_scaling_factor);
  if (live)
    ids.slice(0, *live).fill_(-1);
  return {std::move(w), ids.to(at::kInt), r};
}
} // namespace
TopK::TopK(TopKConfig config, TopKKernel kernel)
    : config_(std::move(config)), kernel_(std::move(kernel)) {
  validate(config_);
}
TopK::TopK(TopKConfig config, PackageKernels& kernels, const at::Device& device)
    : TopK(config, make_topk_kernel(config, kernels, device)) {}
TopK::TopK(TopKConfig config, const TopKDeviceOps& ops)
    : TopK(config, [op = ops.sqrtsoftplus](const at::Tensor&, const at::Tensor& logits,
        const TopKConfig& c, std::optional<int64_t> live) {
      if (!op || c.scoring_func != "sqrtsoftplus" || live)
        throw std::invalid_argument("TopK: missing sqrtsoftplus kernel or unsupported padding bound");
      auto [weights, ids] = op(logits, c.correction_bias, c.top_k,
          c.routed_scaling_factor.value_or(1.0), c.sqrtsoftplus_log1p);
      return StandardTopKOutput{std::move(weights), std::move(ids), logits};
    }) {}
HashTopK::HashTopK(TopKConfig config, int64_t experts, int64_t vocab,
    const TopKDeviceOps& ops, at::Tensor mapping)
    : HashTopK(config, experts, vocab,
        [op = ops.hash](const at::Tensor&, const at::Tensor& logits,
            const at::Tensor& ids, const at::Tensor& table, const TopKConfig& c,
            std::optional<int64_t> live) {
          if (!op || live) throw std::invalid_argument("HashTopK: missing kernel or unsupported padding bound");
          auto [weights, experts] = op(logits, ids, table, c.routed_scaling_factor.value_or(1.0));
          return StandardTopKOutput{weights * c.routed_scaling_factor.value_or(1.0), std::move(experts), logits};
        }, std::move(mapping)) {}
StandardTopKOutput TopK::forward(const at::Tensor &h, const at::Tensor &r,
                                 std::optional<int64_t> live) const {
  if (config_.output_format != TopKOutputFormat::Standard)
    throw std::invalid_argument("TopK: bypassed routing requires forward_output");
  inputs(h, r, config_, live);
  if (kernel_)
    return kernel_(h, r, config_, live);
  if (!r.device().is_cpu())
    throw std::invalid_argument("TopK: device routing kernel is not installed");
  return select_experts_cpu(h, r, config_, live);
}
TopKOutput TopK::forward_output(const at::Tensor &h, const at::Tensor &r,
                               std::optional<int64_t> live) const {
  if (config_.output_format == TopKOutputFormat::Bypassed) {
    inputs(h, r, config_, live);
    return BypassedTopKOutput{h, r, config_, live};
  }
  return forward(h, r, live);
}
StandardTopKOutput select_experts_cpu(const at::Tensor &h, const at::Tensor &r,
                                      const TopKConfig &c,
                                      std::optional<int64_t> live) {
  validate(c);
  inputs(h, r, c, live);
  if (!r.device().is_cpu())
    throw std::invalid_argument("select_experts_cpu requires CPU tensors");
  if (c.num_shared_topk_slots() > 1 ||
      (!c.use_grouped_topk && c.num_shared_topk_slots()))
    throw std::invalid_argument("CPU TopK: fused shared experts require "
                                "grouped routing and at most one slot");
  if (!c.use_grouped_topk && c.apply_routed_scaling_factor_on_output)
    throw std::invalid_argument(
        "CPU torch-native TopK: apply_routed_scaling_factor_on_output "
        "unsupported");
  if (c.correction_bias.defined() &&
      (c.correction_bias.device() != r.device() ||
       c.correction_bias.numel() != r.size(1)))
    throw std::invalid_argument(
        "TopK: correction_bias must contain one value per expert");
  auto scores = score(
      c.use_grouped_topk || c.correction_bias.defined() ? r : r.to(at::kFloat),
      c);
  auto choice = c.correction_bias.defined()
                    ? scores + c.correction_bias.reshape({1, -1})
                    : scores;
  at::Tensor w, ids;
  if (c.use_grouped_topk) {
    const auto groups = *c.num_expert_group;
    if (r.size(1) % groups ||
        r.size(1) / groups < (c.correction_bias.defined() ? 2 : 1) ||
        c.top_k > r.size(1))
      throw std::invalid_argument("TopK: incompatible expert groups");
    if (c.scoring_func == "sqrtsoftplus" ||
        (c.correction_bias.defined() && c.scoring_func != "sigmoid"))
      throw std::invalid_argument("TopK: unsupported grouped scoring_func");
    auto grouped = choice.reshape({r.size(0), groups, r.size(1) / groups});
    auto group_scores = c.correction_bias.defined()
                            ? std::get<0>(grouped.topk(2, -1)).sum(-1)
                            : std::get<0>(grouped.max(-1));
    auto selected =
        std::get<1>(group_scores.topk(*c.topk_group, -1, true, false));
    auto mask = at::zeros_like(group_scores)
                    .scatter_(1, selected, 1)
                    .unsqueeze(-1)
                    .expand({r.size(0), groups, r.size(1) / groups})
                    .reshape_as(choice)
                    .to(at::kBool);
    choice =
        choice.masked_fill(~mask, c.correction_bias.defined()
                                      ? -std::numeric_limits<double>::infinity()
                                      : 0.0);
    auto result = choice.topk(c.top_k, -1, true, c.num_shared_topk_slots() > 0);
    ids = std::get<1>(result);
    w = c.correction_bias.defined() ? scores.gather(1, ids)
                                    : std::get<0>(result);
    if (c.num_shared_topk_slots()) {
      ids.select(1, c.top_k - 1).fill_(r.size(1));
      if (c.routed_scaling_factor && !c.correction_bias.defined()) {
        if (c.renormalize)
          w.select(1, c.top_k - 1)
              .copy_(w.slice(1, 0, c.top_k - 1).sum(-1) /
                     *c.routed_scaling_factor);
        else
          w.select(1, c.top_k - 1).fill_(1.0 / *c.routed_scaling_factor);
      }
    }
  } else {
    auto result = choice.topk(c.top_k, -1, true, !c.correction_bias.defined());
    ids = std::get<1>(result);
    w = c.correction_bias.defined() ? scores.gather(1, ids)
                                    : std::get<0>(result);
  }
  if (c.renormalize) {
    auto routed = c.num_shared_topk_slots() ? w.slice(1, 0, c.top_k - 1) : w;
    w = w / (routed.sum(-1, true, at::kFloat) + renormalize_sum_epsilon);
  }
  if (c.use_grouped_topk && c.apply_routed_scaling_factor_on_output) {
    if (!c.routed_scaling_factor)
      throw std::invalid_argument("TopK: routed_scaling_factor required");
    w.mul_(*c.routed_scaling_factor);
  }
  if (c.use_grouped_topk && c.correction_bias.defined() &&
      c.num_shared_topk_slots())
    w.select(1, c.top_k - 1)
        .fill_(c.apply_routed_scaling_factor_on_output ||
                       !c.routed_scaling_factor
                   ? 1.0
                   : 1.0 / *c.routed_scaling_factor);
  if (c.use_grouped_topk)
    w = w.to(at::kFloat);
  return finish(w, ids, r, c, live);
}
HashTopK::HashTopK(TopKConfig c, int64_t experts, int64_t vocab,
                     HashTopKKernel kernel, at::Tensor mapping)
    : config_(std::move(c)), num_experts_(experts), kernel_(std::move(kernel)) {
  validate(config_);
  if (experts <= 0 || vocab <= 0 ||
      config_.top_k - config_.num_shared_topk_slots() > experts ||
      config_.num_shared_topk_slots() > 1 || config_.use_grouped_topk ||
      config_.correction_bias.defined() || config_.sqrtsoftplus_log1p ||
      config_.fused_shared_experts_scaling_factor.has_value() ||
      (config_.apply_routed_scaling_factor_on_output &&
       config_.num_shared_topk_slots()))
    throw std::invalid_argument("HashTopK: unsupported routing configuration");
  if (mapping.defined()) {
    if (mapping.dim() != 2 || mapping.size(0) != vocab ||
        mapping.size(1) != config_.top_k - config_.num_shared_topk_slots() ||
        mapping.scalar_type() != at::kInt)
      throw std::invalid_argument("HashTopK: invalid checkpoint mapping");
    tid2eid = std::move(mapping);
    return;
  }
  tid2eid =
      (at::arange(vocab, at::kInt).unsqueeze(1) +
       at::arange(config_.top_k - config_.num_shared_topk_slots(), at::kInt)
           .unsqueeze(0))
          .remainder(experts);
}
StandardTopKOutput HashTopK::forward(const at::Tensor& h, const at::Tensor& r,
    const at::Tensor& tokens, std::optional<int64_t> live) const {
  inputs(h, r, config_, live);
  if (r.size(1) != num_experts_ || tokens.dim() != 1 ||
      tokens.size(0) != r.size(0) || tokens.device() != r.device() ||
      tid2eid.device() != r.device())
    throw std::invalid_argument("HashTopK: incompatible routing inputs");
  if (kernel_) return kernel_(h, r, tokens, tid2eid, config_, live);
  if (!r.device().is_cpu())
    throw std::invalid_argument("HashTopK: device routing kernel is not installed");
  return forward_cpu(h, r, tokens, live);
}
StandardTopKOutput HashTopK::forward_cpu(const at::Tensor &h,
                                         const at::Tensor &r,
                                         const at::Tensor &tokens,
                                         std::optional<int64_t> live) const {
  inputs(h, r, config_, live);
  if (!r.device().is_cpu() || !tokens.device().is_cpu() ||
      !tid2eid.device().is_cpu() || r.size(1) != num_experts_ ||
      tokens.dim() != 1 || tokens.size(0) != r.size(0))
    throw std::invalid_argument("HashTopK: incompatible CPU routing inputs");
  auto scores = score(r, config_);
  auto ids = tid2eid.index_select(0, tokens.to(at::kLong)).to(at::kLong);
  auto w = scores.gather(1, ids);
  if (config_.scoring_func != "softmax")
    w = w / (w.sum(-1, true) + renormalize_sum_epsilon);
  if (config_.num_shared_topk_slots()) {
    w = at::cat(
        {w, w.sum(-1, true) / config_.routed_scaling_factor.value_or(1.5)}, 1);
    ids = at::cat({ids, at::full({r.size(0), 1}, num_experts_, ids.options())},
                  1);
  }
  if (config_.apply_routed_scaling_factor_on_output)
    w.mul_(config_.routed_scaling_factor.value_or(1.5));
  return finish(w, ids, r, config_, live);
}
} // namespace qvac_grid
