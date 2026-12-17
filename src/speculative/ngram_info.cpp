#include "qvac_grid/speculative/ngram_info.h"

namespace qvac_grid {
SpecAttentionArgs NgramVerifyInput::generate_attn_arg_prefill(
    const at::Tensor& req_pool_indices, const at::Tensor& paged_kernel_lens,
    std::int64_t paged_kernel_lens_sum, const SpecReadStream& pack_read_stream) {
  const auto bs = req_pool_indices.numel();
  const auto options = custom_mask.options().dtype(at::kInt);
  auto cum_kv_seq_len = at::zeros({bs + 1}, options);
  const auto widened = paged_kernel_lens + draft_token_num;
  cum_kv_seq_len.slice(0, 1).copy_(at::cumsum(widened, 0));
  qo_indptr = at::arange(bs + 1, options) * draft_token_num;
  auto kv_indices = at::empty({paged_kernel_lens_sum + draft_token_num * bs}, options);
  pack_read_stream(req_pool_indices, widened, cum_kv_seq_len, kv_indices);
  const auto mask_numel = paged_kernel_lens_sum * draft_token_num +
      draft_token_num * draft_token_num * bs;
  auto mask = custom_mask;
  if (mask.numel() < mask_numel)
    mask = at::cat({mask, at::ones({mask_numel - mask.numel()},
                                  mask.options().dtype(at::kBool))});
  // custom_mask stays untouched when padding; only the returned view grows.
  return {kv_indices, cum_kv_seq_len, qo_indptr, mask};
}

void NgramVerifyInput::filter_batch(const at::Tensor& indices) {
  if (future_indices.defined()) {
    future_indices = future_indices.index({indices});
    return;
  }
  if (new_seq_lens.defined()) new_seq_lens = new_seq_lens.index({indices});
  accept_tokens = accept_tokens.reshape({-1, draft_token_num})
      .index({indices}).flatten();
  accept_lens = accept_lens.index({indices});
}

void NgramVerifyInput::merge_batch(const NgramVerifyInput& other) {
  if (future_indices.defined()) {
    TORCH_CHECK(other.future_indices.defined(), "NGRAM future relay missing from merged batch");
    future_indices = at::cat({future_indices, other.future_indices});
    return;
  }
  if (new_seq_lens.defined()) {
    TORCH_CHECK(other.new_seq_lens.defined(), "NGRAM sequence lengths missing from merged batch");
    new_seq_lens = at::cat({new_seq_lens, other.new_seq_lens});
  }
  accept_tokens = at::cat({accept_tokens, other.accept_tokens});
  accept_lens = at::cat({accept_lens, other.accept_lens});
}
}  // namespace qvac_grid
