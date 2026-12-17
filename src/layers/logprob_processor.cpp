#include "qvac_grid/layers/input_logprob_processor.h"

#include "qvac_grid/kernels/triton_specialization.h"

#include <c10/cuda/CUDAStream.h>

#include <algorithm>
#include <stdexcept>
#include <string_view>

namespace qvac_grid {
namespace {

// Largest k of the fused logsumexp + top-k kernel.
constexpr std::int64_t kFusedTopKMaxK = 8;
// Both logsumexp wrappers launch with num_warps=8.
constexpr std::string_view kLogsumexpOptions =
    "{'num_warps': 8, 'debug': False, 'instrumentation_mode': ''}";

std::int64_t next_power_of_2(std::int64_t value) {
  std::int64_t result = 1;
  while (result < value) result <<= 1;
  return result;
}

at::Tensor to_device(const std::vector<std::int64_t>& values, const at::Device& device) {
  return at::tensor(values, at::kLong).to(device);
}

}  // namespace

InputLogprobProcessor::InputLogprobProcessor(const PackageKernels& kernels,
                                             std::int64_t chunk_size)
    : InputLogprobProcessor(&kernels, chunk_size) {}

InputLogprobProcessor::InputLogprobProcessor(const PackageKernels* kernels, std::int64_t chunk_size)
    : kernels_(kernels), chunk_size_(chunk_size) {
  if (chunk_size_ <= 0) throw std::invalid_argument("logprob chunk size must be positive");
}

void InputLogprobProcessor::normalize(const at::Tensor& logits, std::int64_t k,
                                      at::Tensor& row_max, at::Tensor& row_log_sum,
                                      at::Tensor& top_values, at::Tensor& top_indices) const {
  // row_logsumexp / row_logsumexp_topk.
  const std::int64_t rows = logits.size(0);
  const std::int64_t cols = logits.size(1);
  const auto f32 = logits.options().dtype(at::kFloat);
  row_max = at::empty({rows}, f32);
  row_log_sum = at::empty({rows}, f32);
  const bool fused = k > 0 && k <= kFusedTopKMaxK;
  if (fused || (rows == 0 && k > 0)) {
    top_values = at::empty({rows, k}, f32);
    top_indices = at::empty({rows, k}, logits.options().dtype(at::kLong));
  }
  if (rows == 0) return;
  if (logits.device().is_cpu()) {
    row_max = std::get<0>(logits.max(1));
    row_log_sum = at::logsumexp(logits - row_max.unsqueeze(1), {-1});
    row_log_sum = at::where(row_max.isinf(), 0.0, row_log_sum);
    if (k > 0) {
      auto top = logits.topk(k, 1);
      top_values = std::get<0>(top);
      top_indices = std::get<1>(top);
    }
    return;
  }
  if (!kernels_) throw std::invalid_argument("CUDA input logprobs require PackageKernels");
  const CUstream stream =
      reinterpret_cast<CUstream>(c10::cuda::getCurrentCUDAStream(logits.device().index()).stream());
  const std::int64_t block = next_power_of_2(std::min<std::int64_t>(cols, 16384));
  TritonLaunchArgs args;
  if (fused) {
    const std::int64_t k_pad = std::max<std::int64_t>(2, next_power_of_2(k));
    args.pointer(logits).pointer(row_max).pointer(row_log_sum).pointer(top_values)
        .pointer(top_indices).integer(logits.stride(0)).integer(logits.stride(1))
        .integer(cols).constexpr_int(k).constexpr_int(k_pad)
        .constexpr_int(std::max(block, k_pad));
    kernels_->launch_triton("_row_logsumexp_topk_kernel", args, kLogsumexpOptions,
                           {static_cast<std::uint32_t>(rows), 1, 1}, stream);
    return;
  }
  args.pointer(logits).pointer(row_max).pointer(row_log_sum).integer(logits.stride(0))
      .integer(logits.stride(1)).integer(cols).constexpr_int(block);
  kernels_->launch_triton("_row_logsumexp_kernel", args, kLogsumexpOptions,
                         {static_cast<std::uint32_t>(rows), 1, 1}, stream);
  if (k > 0) {
    // get_top_logprobs_chunk without a precomputed top-k: torch.topk of the
    // raw logits.
    auto top = logits.topk(k, 1);
    top_values = std::get<0>(top).to(at::kFloat);
    top_indices = std::get<1>(top);
  }
}

InputLogprobOutput InputLogprobProcessor::forward(const at::Tensor& hidden,
                                                  const std::vector<InputLogprobRow>& rows,
                                                  const LogitsFn& logits_fn,
                                                  bool skip_chunking_for_dp_attn) const {
  const at::Device device = hidden.device();
  // Prune the hidden states to the logprob rows (prefill with input logprobs).
  std::vector<std::int64_t> pruned_rows;        // hidden row of each pruned row
  std::vector<std::size_t> pruned_sequence;     // token_to_seq_idx
  std::vector<std::int64_t> logprob_indices;    // input_logprob_indices
  std::vector<std::int64_t> logprob_tokens;     // extend_input_logprob_token_ids
  std::vector<std::size_t> logprob_sequence;
  std::vector<std::int64_t> sample_indices;
  std::int64_t token_offset = 0;
  std::int64_t pruned_offset = 0;
  bool any_top = false;
  for (std::size_t seq = 0; seq < rows.size(); ++seq) {
    const auto& row = rows[seq];
    if (row.extend_len <= 0 || row.extend_logprob_start < 0 ||
        row.extend_logprob_start > row.extend_len)
      throw std::invalid_argument("invalid input logprob extend length/start");
    const std::int64_t count = row.extend_len - row.extend_logprob_start;
    if (static_cast<std::int64_t>(row.token_ids.size()) != count)
      throw std::invalid_argument("input logprob token ids do not match the logprob rows");
    // A chunk whose logprob rows are all past its end still samples its
    // last row without returning it as an input logprob.
    const std::int64_t start = row.extend_len == row.extend_logprob_start
                                   ? row.extend_logprob_start - 1
                                   : row.extend_logprob_start;
    if (row.extend_len <= start) throw std::invalid_argument("extend row has nothing to sample");
    for (std::int64_t j = start; j < row.extend_len; ++j) {
      pruned_rows.push_back(token_offset + j);
      pruned_sequence.push_back(seq);
    }
    for (std::int64_t i = 0; i < count; ++i) {
      logprob_indices.push_back(pruned_offset + i);
      logprob_tokens.push_back(row.token_ids[static_cast<std::size_t>(i)]);
      logprob_sequence.push_back(seq);
    }
    token_offset += row.extend_len;
    pruned_offset += row.extend_len - start;
    sample_indices.push_back(pruned_offset - 1);
    any_top |= row.top_logprobs > 0;
  }

  InputLogprobOutput output;
  output.token_logprobs.resize(rows.size());
  output.top_logprobs.resize(rows.size());
  const at::Tensor pruned = to_device(pruned_rows, device);
  const std::int64_t total = pruned_offset;
  // Chunking is off when the head gathers across attention DP: each shard
  // must issue exactly one collective, regardless of local row count.
  const auto chunk_size = skip_chunking_for_dp_attn ? std::max<std::int64_t>(total, 1) : chunk_size_;
  if (total == 0 && skip_chunking_for_dp_attn) {
    output.sampled_logits = logits_fn(hidden.narrow(0, 0, 0));
    return output;
  }
  std::size_t next_logprob = 0;
  for (std::int64_t begin = 0; begin < total; begin += chunk_size) {
    const std::int64_t end = std::min(begin + chunk_size, total);
    const at::Tensor chunk_logits = logits_fn(hidden.index_select(0, pruned.slice(0, begin, end)));
    if (!output.sampled_logits.defined())
      output.sampled_logits = at::empty({static_cast<std::int64_t>(rows.size()), chunk_logits.size(1)},
                                        chunk_logits.options());
    std::vector<std::int64_t> sampled_seq, sampled_local;
    for (std::size_t seq = 0; seq < rows.size(); ++seq)
      if (sample_indices[seq] >= begin && sample_indices[seq] < end) {
        sampled_seq.push_back(static_cast<std::int64_t>(seq));
        sampled_local.push_back(sample_indices[seq] - begin);
      }
    if (!sampled_seq.empty())
      output.sampled_logits.index_copy_(
          0, to_device(sampled_seq, device),
          chunk_logits.index_select(0, to_device(sampled_local, device)));

    // This chunk's logprob rows (input_logprob_indices are ascending).
    std::vector<std::int64_t> local, tokens;
    std::vector<std::size_t> owners;
    while (next_logprob < logprob_indices.size() && logprob_indices[next_logprob] < end) {
      local.push_back(logprob_indices[next_logprob] - begin);
      tokens.push_back(logprob_tokens[next_logprob]);
      owners.push_back(logprob_sequence[next_logprob]);
      ++next_logprob;
    }
    const at::Tensor chunk_logprobs = chunk_logits.index_select(0, to_device(local, device));
    // max(top_logprobs_nums[chunk_slice]): every sequence with a pruned row
    // in this chunk.
    std::int64_t max_k = 0;
    if (any_top)
      for (std::size_t seq = pruned_sequence[static_cast<std::size_t>(begin)];
           seq <= pruned_sequence[static_cast<std::size_t>(end - 1)]; ++seq)
        max_k = std::max<std::int64_t>(max_k, rows[seq].top_logprobs);
    at::Tensor row_max, row_log_sum, top_values, top_indices;
    normalize(chunk_logprobs, max_k, row_max, row_log_sum, top_values, top_indices);
    const at::Tensor picked =
        chunk_logprobs.gather(1, to_device(tokens, device).view({-1, 1})).squeeze(1);
    const at::Tensor host_logprobs = ((picked.to(at::kFloat) - row_max) - row_log_sum).cpu();
    at::Tensor host_top_values, host_top_indices;
    if (max_k > 0) {
      host_top_values = ((top_values - row_max.unsqueeze(1)) - row_log_sum.unsqueeze(1)).cpu();
      host_top_indices = top_indices.cpu();
    }
    const float* values = host_logprobs.data_ptr<float>();
    for (std::size_t i = 0; i < owners.size(); ++i) {
      const std::size_t seq = owners[i];
      output.token_logprobs[seq].push_back(values[i]);
      const std::int64_t k = rows[seq].top_logprobs;
      if (k == 0) continue;
      std::vector<std::pair<std::uint32_t, float>> top;
      for (std::int64_t j = 0; j < k; ++j)
        top.emplace_back(
            static_cast<std::uint32_t>(host_top_indices[static_cast<std::int64_t>(i)][j].item<std::int64_t>()),
            host_top_values[static_cast<std::int64_t>(i)][j].item<float>());
      output.top_logprobs[seq].push_back(std::move(top));
    }
  }
  return output;
}

}  // namespace qvac_grid
