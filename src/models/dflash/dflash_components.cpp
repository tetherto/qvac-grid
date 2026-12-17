#include "qvac_grid/models/dflash/dflash_components.h"
#include "qvac_grid/kernels/batch_invariant_ops.h"
#include "qvac_grid/kernels/dflash_ops.h"
#include "qvac_grid/layers/linear/bf16_gemm.h"
#include "qvac_grid/model_executor/runtime_options.h"
#include <limits>

namespace qvac_grid {
at::Tensor project_candidate_logits(const at::Tensor& hidden,
    const ParallelLMHead& head, bool use_quant_head,
    const Bf16GemmDispatcher* dense_gemm) {
  const auto num_org = head.tp_group().world_size == 1
      ? head.org_vocab_size() : head.shard_indices().num_org_elements();
  if (!use_quant_head) {
    const auto* weight = head.parameter("weight");
    if (!weight || weight->data.dim() != 2 ||
        (weight->data.scalar_type() != at::kHalf &&
         weight->data.scalar_type() != at::kBFloat16 &&
         weight->data.scalar_type() != at::kFloat))
      throw std::runtime_error("DFlash candidate top-k requires a dense FP16/BF16/FP32 target lm_head "
                               "or a supported lm_head.quant_method.");
    auto input = hidden.to(weight->data.scalar_type());
    auto rows = weight->data.slice(0, 0, num_org);
    if (deterministic_inference())
      return batch_invariant::linear(input, rows, head.kernels());
    if (dense_gemm && input.is_cuda() && rows.scalar_type() == at::kBFloat16)
      return dense_gemm->apply(input, rows, std::nullopt);
    return at::matmul(input, rows.t());
  }
  // Packed weights cannot be sliced in logical vocabulary rows. Apply the quant
  // method without a bias, ignoring any head bias.
  auto logits = head.quant_method().apply(head, hidden, std::nullopt).contiguous();
  if (logits.size(-1) > num_org)
    logits.slice(-1, num_org).fill_(-std::numeric_limits<float>::infinity());
  return logits;
}

std::pair<at::Tensor, at::Tensor> candidate_topk(const at::Tensor& hidden,
    const ParallelLMHead& head, std::int64_t k, RadixTopK& topk,
    std::int64_t draft_tp_size, const DFlashCandidateGather& gather,
    bool use_quant_head, const Bf16GemmDispatcher* dense_gemm) {
  const auto tp = head.tp_group().world_size;
  if (tp > 1 && tp != draft_tp_size)
    throw std::runtime_error("DFlash candidate top-k: the target lm_head is vocab-sharded over a "
        "group other than the draft's; with dp attention, pass --enable-dp-lm-head.");
  auto logits = project_candidate_logits(hidden, head, use_quant_head, dense_gemm);
  auto [values, ids] = topk(logits, k);
  if (tp == 1) return {ids.to(at::kLong), values};
  if (!gather) throw std::invalid_argument("DFlash candidate top-k requires the head's TP collective");
  auto global_ids = ids.to(at::kLong) + head.shard_indices().org_vocab_start_index;
  auto gathered_values = gather(values.to(at::kFloat));
  auto gathered_ids = gather(global_ids);
  // Deliberately at::topk here, NOT radix_topk. Preserve its tie ordering for
  // candidates with equal scores on different shards.
  auto [top_values, selected] = at::topk(gathered_values, k, -1);
  return {gathered_ids.gather(-1, selected).to(at::kLong), top_values};
}

at::Tensor transform_dflash_unary_logits(at::Tensor logits,
    double output_multiplier, std::optional<double> softcap) {
  logits = logits.to(at::kFloat);
  if (output_multiplier != 1.0) logits.mul_(output_multiplier);
  if (softcap) logits.div_(*softcap).tanh_().mul_(*softcap);
  return logits;
}

DFlashGroupedConv::DFlashGroupedConv(ModelWeights& weights, std::string prefix,
    std::int64_t hidden_size, std::int64_t block_size, std::int64_t taps,
    std::int64_t group_size, at::TensorOptions options, const PackageKernels* kernels)
    : block_size_(block_size), taps_(taps), group_size_(group_size), kernels_(kernels) {
  if (group_size <= 0 || hidden_size % group_size)
    throw std::invalid_argument("DFLASH conv_group_size=" + std::to_string(group_size) +
        " must divide hidden_size=" + std::to_string(hidden_size) + ".");
  set_block_size(block_size);
  num_groups_ = hidden_size / group_size;
  base_kernel_ = at::zeros({2, taps, hidden_size}, options);
  base_kernel_.select(1, 0).fill_(1);
  LinearOptions linear;
  linear.bias = false;
  linear.params_dtype = c10::typeMetaToScalarType(options.dtype());
  linear.device = options.device();
  linear.prefix = prefix + ".kernel_projection";
  linear.kernels = kernels;
  kernel_projection_ = std::make_unique<ReplicatedLinear>(hidden_size, 2 * taps * num_groups_, linear);
  weights.add(prefix + ".base_kernel", base_kernel_);
  weights.add(*kernel_projection_, linear.prefix);
}

void DFlashGroupedConv::set_block_size(std::int64_t block_size) {
  if (block_size <= 0) throw std::invalid_argument("DFLASH block size must be positive");
  block_size_ = block_size;
}

at::Tensor DFlashGroupedConv::convolve(const at::Tensor& hidden,
                                      const at::Tensor& delta, int side) const {
  if (hidden.is_cuda()) {
    if (!kernels_) throw std::runtime_error("DFLASH grouped convolution requires a kernel package");
    return dflash_grouped_conv(*kernels_, hidden, delta, base_kernel_[side],
                               block_size_, group_size_, taps_);
  }
  // CPU expression; the CUDA path always uses the packaged kernel.
  auto blocks = hidden.unflatten(-1, {num_groups_, group_size_});
  auto coefficients = base_kernel_[side].view({1, taps_, num_groups_, group_size_}) + delta.unsqueeze(-1);
  auto out = coefficients.select(1, 0) * blocks;
  auto position = at::arange(hidden.size(0), hidden.options().dtype(at::kLong)).remainder(block_size_);
  for (std::int64_t tap = 1; tap < taps_; ++tap) {
    auto shifted = at::constant_pad_nd(blocks.slice(0, 0, -tap), {0, 0, 0, 0, tap, 0}, 0);
    shifted = at::where(position.ge(tap).view({-1, 1, 1}), shifted, 0);
    out = out + coefficients.select(1, tap) * shifted;
  }
  return out.flatten(-2);
}

std::pair<at::Tensor, at::Tensor> DFlashGroupedConv::prepare(const at::Tensor& hidden) const {
  auto shape = hidden.sizes().vec();
  shape.pop_back();
  shape.insert(shape.end(), {2, taps_, num_groups_});
  auto coefficients = kernel_projection_->forward(hidden).reshape(shape);
  return {convolve(hidden, coefficients.select(-3, 0), 0), coefficients.select(-3, 1)};
}

at::Tensor DFlashGroupedConv::finish(const at::Tensor& hidden, const at::Tensor& coefficients) const {
  return convolve(hidden, coefficients, 1);
}

CandidateSelector::CandidateSelector(ModelWeights& weights, std::string prefix,
    std::int64_t hidden_size, std::int64_t vocab_size, std::int64_t state_rank,
    std::int64_t top_k, at::TensorOptions options, const PackageKernels* kernels)
    : top_k_(top_k), kernels_(kernels),
      predecessor_codebook_(at::zeros({vocab_size, state_rank}, options)),
      successor_codebook_(at::zeros({vocab_size, state_rank}, options)),
      hidden_projection_(at::empty({state_rank, hidden_size}, options)) {
  weights.add(prefix + ".predecessor_codebook", predecessor_codebook_);
  weights.add(prefix + ".successor_codebook", successor_codebook_);
  weights.add(prefix + ".hidden_projection.weight", hidden_projection_);
}

at::Tensor CandidateSelector::build_lattice(const at::Tensor& ids, const at::Tensor& unary,
    const at::Tensor& hidden_states, const at::Tensor& anchors) const {
  // Fold the strided [batch, slots, hidden] input into one mm explicitly. The
  // weights carry no autograd metadata, so matmul would otherwise use bmm, with
  // different BF16 rounding.
  auto hidden = batch_invariant::linear(hidden_states.reshape({-1, hidden_states.size(-1)}),
      hidden_projection_, kernels_).view({hidden_states.size(0), hidden_states.size(1), -1});
  auto keys = successor_codebook_.index({ids});
  auto predecessors = at::cat({anchors.view({-1, 1, 1}).expand({-1, 1, top_k_}),
                               ids.slice(1, 0, -1)}, 1);
  auto rows = predecessor_codebook_.index({predecessors});
  return unary.unsqueeze(2) + at::einsum("blpr,blcr->blpc", {rows * hidden.unsqueeze(2), keys});
}

std::pair<at::Tensor, at::Tensor> CandidateSelector::sample_path(
    const at::Tensor& ids, const at::Tensor& scores, const at::Tensor& uniforms,
    const at::Tensor& temperatures, const at::Tensor& greedy) const {
  if (scores.is_cuda()) {
    if (!kernels_) throw std::runtime_error("DFLASH selector requires a kernel package");
    return selector_walk_triton(*kernels_, ids, scores, uniforms, temperatures, greedy);
  }
  const auto temps = temperatures.view({-1, 1});
  const auto initial = at::softmax(scores.select(1, 0).select(1, 0).to(at::kFloat) / temps, -1);
  auto index = uniforms.slice(1, 0, 1).ge(initial.cumsum(-1)).sum(-1).clamp_max(top_k_ - 1);
  const auto transitions = at::softmax(scores.slice(1, 1).to(at::kFloat) / temps.unsqueeze(-1).unsqueeze(-1), -1);
  auto maps = uniforms.slice(1, 1).unsqueeze(-1).unsqueeze(-1)
      .ge(transitions.cumsum(-1)).sum(-1).clamp_max(top_k_ - 1);
  index = at::where(greedy, scores.select(1, 0).select(1, 0).argmax(-1), index);
  maps = at::where(greedy.unsqueeze(-1).unsqueeze(-1), scores.slice(1, 1).argmax(-1), maps);
  std::vector<at::Tensor> path{index};
  for (std::int64_t edge = 0; edge < scores.size(1) - 1; ++edge) {
    index = maps.select(1, edge).gather(-1, index.unsqueeze(-1)).select(1, 0);
    path.push_back(index);
  }
  auto indices = at::stack(path, 1);
  auto tokens = ids.gather(-1, indices.unsqueeze(-1)).select(2, 0);
  auto realized = transitions.gather(2, indices.slice(1, 0, -1).unsqueeze(-1).unsqueeze(-1)
      .expand({-1, -1, 1, top_k_})).select(2, 0);
  auto q = at::cat({initial.unsqueeze(1), realized}, 1);
  q = at::where(greedy.unsqueeze(-1).unsqueeze(-1), at::one_hot(indices, top_k_).to(at::kFloat), q);
  return {tokens, q};
}
}  // namespace qvac_grid
