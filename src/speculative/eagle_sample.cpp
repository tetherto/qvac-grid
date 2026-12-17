#include "qvac_grid/speculative/eagle_sample.h"

#include "qvac_grid/sampling/argmax.h"
#include "qvac_grid/sampling/sampler.h"
#include "qvac_grid/speculative/speculative_aot_ops.h"

namespace qvac_grid {
EagleSampleBuffers EagleSampleBuffers::allocate(std::int64_t capacity,
    std::int64_t width, const at::Device& device) {
  TORCH_CHECK(capacity > 0 && width > 0, "invalid speculative acceptance capacity");
  const auto longs = at::TensorOptions().device(device).dtype(at::kLong);
  const auto ints = longs.dtype(at::kInt);
  return {at::empty({capacity, width}, ints), at::empty({capacity, width}, ints),
      at::empty({capacity}, ints),
      at::arange(capacity * width, longs).view({capacity, width}),
      at::cat({at::arange(1, width, longs), at::full({1}, -1, longs)})
          .view({1, width}).expand({capacity, width}).contiguous(),
      at::full({capacity, width}, -1, longs)};
}

EagleSampleOutput eagle_sample(const EagleSampleInput& input,
    const at::Tensor& logits, const at::Tensor& seq_lens,
    const SamplingBatchInfo* sampling, const SpeculativeAotOps& ops,
    Sampler* sampler, const EagleSampleBuffers& buffers,
    const PackageKernels* argmax_kernels, const SpeculativeAcceptanceSync& sync) {
  const auto& candidates = input.candidates;
  TORCH_CHECK(candidates.dim() == 2 && candidates.scalar_type() == at::kLong,
      "speculative acceptance requires int64 candidate rows");
  const auto bs = candidates.size(0), width = candidates.size(1);
  const auto depth = input.max_tree_depth;
  TORCH_CHECK(bs > 0 && width > 0 && depth > 0 && depth <= width,
      "invalid speculative acceptance dimensions");
  const auto longs = candidates.options(), ints = longs.dtype(at::kInt);
  const bool reusable = bs <= buffers.counts.size(0) &&
      buffers.predicts.size(1) == width;
  auto predict = reusable ? buffers.predicts.narrow(0, 0, bs).view({bs * width})
                         : at::empty({bs * width}, ints);
  auto indices = reusable && depth == width && !input.retrieve_index.defined()
      ? buffers.indices.narrow(0, 0, bs) : at::empty({bs, depth}, ints);
  auto counts = reusable ? buffers.counts.narrow(0, 0, bs) : at::empty({bs}, ints);
  predict.zero_();
  indices.fill_(-1);
  const auto retrieve = input.retrieve_index.defined() ? input.retrieve_index
      : reusable ? buffers.retrieve_index.narrow(0, 0, bs)
                 : at::arange(bs * width, longs).view({bs, width});
  const auto next = input.retrieve_next_token.defined() ? input.retrieve_next_token
      : reusable ? buffers.next_token.narrow(0, 0, bs)
                 : at::cat({at::arange(1, width, longs), at::full({1}, -1, longs)})
                       .view({1, width}).expand({bs, width}).contiguous();
  const auto sibling = input.retrieve_next_sibling.defined() ? input.retrieve_next_sibling
      : reusable ? buffers.next_sibling.narrow(0, 0, bs)
                 : at::full({bs, width}, -1, longs);
  if (!sampling || sampling->is_all_greedy) {
    const auto target = (argmax_kernels ? sampling_argmax(*argmax_kernels, logits)
                                        : logits.argmax(-1))
                            .to(at::kLong).view(candidates.sizes());
    ops.verify_tree_greedy(predict, indices, counts, candidates, retrieve, next,
                           sibling, target);
  } else {
    TORCH_CHECK(sampler, "sampled speculative verification requires a Sampler");
    const auto probs = sampler->speculative_target_probs(logits, sampling->params, width);
    const auto [coins, final_coins] = sampler->speculative_verify_coins(
        sampling->sampling_seed, seq_lens, bs, width);
    ops.sample_target_only(predict, indices, counts, candidates, retrieve, next,
                           sibling, coins, final_coins, probs);
    if (sync) sync(predict, indices, counts);
  }
  return {predict.view({bs, width}), counts, indices};
}
}  // namespace qvac_grid
