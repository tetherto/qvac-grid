#include "qvac_grid/speculative/ngram_verify.h"

#include "qvac_grid/utils/host_tensor.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/kernels/tvm_ffi_call.h"

#include <limits>

namespace qvac_grid {
NgramVerifyBuffers::NgramVerifyBuffers(const PackageKernels& kernels,
    const at::Device& device, std::int64_t max_batch_size, std::int64_t width)
    : device_(device), max_batch_size_(max_batch_size), draft_token_num_(width),
      reconstruct_(kernels.tvm_function("speculative_tree", "reconstruct_indices_from_tree_mask")) {
  TORCH_CHECK(max_batch_size > 0 && width > 0 && width <= 1024 &&
      max_batch_size <= std::numeric_limits<std::int64_t>::max() / width / width,
      "NGRAM verify buffers require a positive batch limit and a draft width in 1..1024");
  const auto options = at::TensorOptions().device(device).dtype(at::kLong);
  draft_tokens_ = at::empty({max_batch_size * width}, options);
  retrieve_indexes_ = at::empty({max_batch_size, width}, options);
  retrieve_next_token_ = at::empty_like(retrieve_indexes_);
  retrieve_next_sibling_ = at::empty_like(retrieve_indexes_);
  positions_ = at::empty_like(draft_tokens_);
  tree_mask_ = at::empty({max_batch_size * width * width}, options.dtype(at::kBool));
}

std::vector<at::Tensor> NgramVerifyBuffers::prefix_masks(
    std::span<const std::int64_t> seq_lens_cpu) const {
  TORCH_CHECK(seq_lens_cpu.size() <= static_cast<std::size_t>(max_batch_size_),
      "NGRAM batch exceeds its target request capacity");
  std::vector<at::Tensor> result;
  result.reserve(seq_lens_cpu.size());
  for (const auto length : seq_lens_cpu)
    result.push_back(at::ones({draft_token_num_, length},
        tree_mask_.options()));
  return result;
}

NgramVerifyInput NgramVerifyBuffers::prepare(const NgramCorpusResult& proposals,
    const at::Tensor& seq_lens, const std::vector<at::Tensor>& prefix_masks) {
  const auto bs = static_cast<std::int64_t>(prefix_masks.size());
  const auto width = draft_token_num_;
  TORCH_CHECK(bs > 0 && bs <= max_batch_size_ && seq_lens.dim() == 1 &&
      seq_lens.numel() == bs && seq_lens.device() == device_ &&
      seq_lens.scalar_type() == at::kLong && seq_lens.is_contiguous(),
      "NGRAM verify requires target int64 sequence lengths in decode row order");
  TORCH_CHECK(proposals.tokens.size() == static_cast<std::size_t>(bs * width) &&
      proposals.mask.size() == static_cast<std::size_t>(bs * width * width),
      "NGRAM proposal token/mask shape does not match the decode batch");
  auto mask = tree_mask_.narrow(0, 0, bs * width * width);
  auto tokens = draft_tokens_.narrow(0, 0, bs * width);
  copy_host_values(mask, proposals.mask, at::kByte);
  copy_host_values(tokens, proposals.tokens, at::kInt);
  NgramVerifyInput result;
  result.draft_token_num = width;
  result.draft_token = tokens;
  result.positions = positions_.narrow(0, 0, bs * width);
  result.retrieve_index = retrieve_indexes_.narrow(0, 0, bs);
  result.retrieve_next_token = retrieve_next_token_.narrow(0, 0, bs);
  result.retrieve_next_sibling = retrieve_next_sibling_.narrow(0, 0, bs);
  tvm_ffi_call(reconstruct_, device_, mask, seq_lens, result.positions,
      result.retrieve_index, result.retrieve_next_token, result.retrieve_next_sibling,
      bs, width);
  std::vector<at::Tensor> full_masks;
  full_masks.reserve(bs);
  for (std::int64_t i = 0; i < bs; ++i) {
    const auto& prefix = prefix_masks[i];
    TORCH_CHECK(prefix.dim() == 2 && prefix.size(0) == width &&
        prefix.device() == device_ && prefix.scalar_type() == at::kBool,
        "NGRAM prefix mask must match the target device and draft width");
    full_masks.push_back(at::cat({prefix, mask.view({bs, width, width})[i]}, 1).flatten());
  }
  result.custom_mask = at::cat(full_masks);
  return result;
}
}  // namespace qvac_grid
