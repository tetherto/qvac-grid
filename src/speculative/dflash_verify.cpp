#include "qvac_grid/speculative/dflash_verify.h"
#include "qvac_grid/sampling/sampling_batch_info.h"

#include <algorithm>
#include <limits>
#include <map>
#include <stdexcept>

namespace qvac_grid {

DFlashVerifySamplingInfo dflash_verify_sampling_snapshot(const SamplingBatchInfo& sampling) {
  DFlashVerifySamplingInfo result;
  result.batch_size = sampling.size();
  result.logit_bias = sampling.logit_bias;
  return result;
}

std::pair<at::Tensor, at::Tensor> dflash_selector_sampling_accept(
    at::Tensor& buffer, const at::Tensor& candidates, const at::Tensor& logits,
    const at::Tensor& ids, const at::Tensor& q, const DFlashSelectorAccept& accept) {
  const auto bs = candidates.size(0), gamma = candidates.size(1) - 1;
  const auto vocab = logits.size(-1);
  if (!buffer.defined() || buffer.size(0) < bs ||
      buffer.size(1) != gamma || buffer.size(2) != vocab) {
    const auto capacity = !buffer.defined() ? bs : std::max(bs, buffer.size(0) * 2);
    buffer = at::zeros({capacity, gamma, vocab}, candidates.options().dtype(at::kFloat));
  }
  auto dense = buffer.slice(0, 0, bs);
  std::pair<at::Tensor, at::Tensor> result;
  try {
    dense.scatter_(-1, ids, q.to(at::kFloat));
    result = accept(candidates, logits, dense);
  } catch (...) {
    // Clear on every exit, including scatter failures. Do not defer this until
    // the next proposal: ids can alias a graph sampler's reusable output.
    dense.scatter_(-1, ids, 0.0);
    throw;
  }
  dense.scatter_(-1, ids, 0.0);
  return {result.first.to(at::kInt), result.second.to(at::kLong)};
}

void apply_dflash_verify_logits_adjustments(at::Tensor& logits,
    const DFlashVerifySamplingInfo* info, std::int64_t width) {
  if (!info) return;
  TORCH_CHECK(logits.dim() == 2, "next_token_logits must be 2D");
  TORCH_CHECK(width > 0, "draft_token_num must be positive, got ", width, ".");
  const auto bs = info->batch_size;
  TORCH_CHECK(bs >= 0 && bs <= std::numeric_limits<std::int64_t>::max() / width &&
      logits.size(0) == bs * width,
      "next_token_logits row count mismatch for DFlash verify adjustments.");
  if (info->custom_logit_processor) info->custom_logit_processor(logits, width);

  at::Tensor rows;
  const auto get_rows = [&]() -> at::Tensor& {
    if (!rows.defined()) rows = logits.reshape({bs, width, -1});
    return rows;
  };
  if ((info->penalizer_required && !info->acc_linear_penalties.defined()) ||
      info->has_grammar_mask) {
    auto penalty = at::zeros({bs, logits.size(1)}, logits.options().dtype(at::kFloat));
    TORCH_CHECK(info->apply_logits_bias, "DFLASH sampling bias callback is missing");
    info->apply_logits_bias(penalty, info->has_grammar_mask);
    get_rows().add_(penalty.unsqueeze(1).to(logits.scalar_type()));
    return;
  }
  for (const auto& field : {info->acc_linear_penalties, info->logit_bias}) {
    if (!field.defined()) continue;
    const auto values = field.to(logits.device(), logits.scalar_type());
    get_rows().add_(values.unsqueeze(1));
  }
}

DFlashChainVerifyBuffers get_or_create_dflash_chain_verify_buffers(
    std::int64_t bs, std::int64_t width, at::Device device) {
  TORCH_CHECK(bs >= 0 && width > 0, "DFLASH chain requires nonnegative batch and positive block width");
  // Ranks can be threads, so each thread keeps its own cache.
  using Key = std::pair<at::Device, std::int64_t>;
  struct Less {
    bool operator()(const Key& a, const Key& b) const {
      return std::tuple(a.first.type(), a.first.index(), a.second) <
          std::tuple(b.first.type(), b.first.index(), b.second);
    }
  };
  struct Entry { std::int64_t capacity = 0; DFlashChainVerifyBuffers buffers; };
  static thread_local std::map<Key, Entry, Less> cache;
  auto& entry = cache[{device, width}];
  if (entry.capacity < bs) {
    TORCH_CHECK(entry.capacity <= std::numeric_limits<std::int64_t>::max() / 2,
        "DFLASH chain batch capacity overflow");
    const auto cap = std::max(bs, entry.capacity * 2);
    TORCH_CHECK(cap <= std::numeric_limits<std::int64_t>::max() / width,
        "DFLASH chain token capacity overflow");
    const auto options = at::TensorOptions().device(device);
    auto next = at::arange(1, width + 1, options.dtype(at::kLong));
    next.select(0, width - 1).fill_(-1);
    DFlashChainVerifyBuffers buffers{
        at::arange(cap * width, options.dtype(at::kLong)).view({cap, width}),
        next.unsqueeze(0).expand({cap, -1}).clone(),
        at::full({cap, width}, -1, options.dtype(at::kLong)),
        at::zeros({cap * width}, options.dtype(at::kInt)),
        at::zeros({cap, width}, options.dtype(at::kInt)),
        at::zeros({cap}, options.dtype(at::kInt))};
    entry = {cap, std::move(buffers)};
  }
  // A first-ever empty batch is an error, but empty views of an existing entry
  // are allowed. Keep that distinction instead of fabricating buffers.
  TORCH_CHECK(entry.buffers.retrieve_index.defined(), "DFLASH chain buffers are not initialized");
  const auto& b = entry.buffers;
  return {b.retrieve_index.slice(0, 0, bs), b.retrieve_next_token.slice(0, 0, bs),
      b.retrieve_next_sibling.slice(0, 0, bs), b.predicts.slice(0, 0, bs * width),
      b.accept_index.slice(0, 0, bs), b.accept_token_num.slice(0, 0, bs)};
}

}  // namespace qvac_grid
