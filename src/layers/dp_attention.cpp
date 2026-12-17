#include "qvac_grid/layers/dp_attention.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/model_executor/forward_batch.h"
#include "qvac_grid/distributed/nccl_group.h"
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <algorithm>
#include <limits>
#include <numeric>

namespace qvac_grid {
DpPaddingMode get_dp_padding_mode(bool extend, std::span<const std::int64_t> counts,
    const DpAttentionConfig& config, std::int64_t custom_max_bytes) {
  if (counts.empty() || std::any_of(counts.begin(), counts.end(), [](auto n) { return n < 0; }))
    throw std::invalid_argument("DP padding requires nonempty, nonnegative token counts");
  const auto width = config.topology.attn_dp_size();
  const auto maximum = *std::max_element(counts.begin(), counts.end());
  const auto minimum = *std::min_element(counts.begin(), counts.end());
  const auto total = std::accumulate(counts.begin(), counts.end(), std::int64_t{0});
  if (config.force_max_len) return DpPaddingMode::MAX_LEN;
  if (extend && width > 1)
    return config.max_len_with_idle && minimum == 0 ? DpPaddingMode::MAX_LEN : DpPaddingMode::SUM_LEN;
  if (get_dp_padding_mode_in_cuda_graph(counts, config, custom_max_bytes) == DpPaddingMode::SUM_LEN)
    return DpPaddingMode::SUM_LEN;
  return total * 2 >= maximum * width ? DpPaddingMode::MAX_LEN : DpPaddingMode::SUM_LEN;
}

DpPaddingMode get_dp_padding_mode_in_cuda_graph(std::span<const std::int64_t> counts,
    const DpAttentionConfig& config, std::int64_t custom_max_bytes) {
  const auto total = std::accumulate(counts.begin(), counts.end(), std::int64_t{0});
  const auto row_bytes = config.hidden_size * c10::elementSize(config.dtype);
  // Non-speculative decode whose rows fit the custom all-reduce takes SUM_LEN.
  // Graph capture otherwise uses MAX_LEN, irrespective of live-shard imbalance.
  if (!config.speculative && config.topology.attn_dp_size() > 1 && counts.size() > 1 &&
      std::all_of(counts.begin(), counts.end(), [](auto n) { return n > 0; }) &&
      custom_max_bytes > 0 && row_bytes > 0 && total <= custom_max_bytes / row_bytes)
    return DpPaddingMode::SUM_LEN;
  return DpPaddingMode::MAX_LEN;
}

std::int64_t speculative_dp_padded_requests(std::span<const std::int64_t> requests,
    std::int64_t width, const DpAttentionConfig& config, std::int64_t custom_max_bytes) {
  if (width <= 0 || requests.empty() ||
      (requests.size() != 1 &&
       requests.size() != static_cast<std::size_t>(config.topology.attn_dp_size())))
    throw std::invalid_argument("speculative DP rows need a positive width and one count per shard");
  const auto alignment = config.topology.attn_tp_size();
  std::vector<std::int64_t> tokens;
  tokens.reserve(requests.size());
  for (const auto n : requests) {
    if (n < 0 || n > (std::numeric_limits<std::int64_t>::max() - alignment) / width)
      throw std::invalid_argument("speculative DP request count is out of range");
    tokens.push_back((n * width + alignment - 1) / alignment * alignment);
  }
  const auto slot = requests.size() == 1 ? 0 : config.topology.attn_dp_rank(config.tp_rank);
  const auto local = get_dp_padding_mode(false, tokens, config, custom_max_bytes) ==
          DpPaddingMode::MAX_LEN
      ? *std::max_element(tokens.begin(), tokens.end()) : tokens[slot];
  if (local % width)
    throw std::invalid_argument("speculative DP padding does not cover whole windows");
  return local / width;
}

at::Tensor dp_uniform_live_rows(const ForwardBatch& batch) {
  const auto mode = batch.forward_mode;
  if (!(is_decode(mode) || is_target_verify(mode) || is_draft_extend_v2(mode) || is_idle(mode)))
    return {};
  const auto tokens = batch.num_tokens();
  const auto requests = batch.batch_size;
  if (requests <= 0 || tokens <= 0 || tokens % requests || !batch.req_pool_indices.defined() ||
      batch.req_pool_indices.dim() != 1 || batch.req_pool_indices.size(0) < requests ||
      batch.req_pool_indices.device() != batch.input_ids.device())
    return {};
  const auto live = batch.req_pool_indices.narrow(0, 0, requests).ne(0).to(at::kLong);
  return live.unsqueeze(1).expand({requests, tokens / requests}).reshape({tokens, 1});
}

void write_dp_token_counts(at::Tensor& output, std::span<const std::int64_t> counts,
                           const PackageKernels* kernels) {
  if (!output.defined() || output.dim() != 1 || !output.is_contiguous() ||
      output.scalar_type() != at::kLong || output.numel() != static_cast<std::int64_t>(counts.size()))
    throw std::invalid_argument("DP token counts require matching contiguous int64 storage");
  if (output.device().is_cpu()) {
    std::copy(counts.begin(), counts.end(), output.data_ptr<std::int64_t>());
    return;
  }
  if (!output.is_cuda() || !kernels)
    throw std::invalid_argument("CUDA DP token counts require the kernel package");
  std::vector<TritonLaunchArgs> encoded_row;
  encoded_row.reserve(counts.size());
  for (const auto value : counts) {
    if (value < 0 || value > (std::numeric_limits<std::int64_t>::max() - 3) / 16)
      throw std::invalid_argument("DP token count exceeds write_host_ints encoding range");
    encoded_row.push_back(TritonLaunchArgs().integer(16 * value + 3));
  }
  TritonLaunchArgs args;
  args.tuple({TritonLaunchArgs().pointer(output)})
      .tuple({TritonLaunchArgs().tuple(encoded_row)});
  const c10::cuda::CUDAGuard guard(output.device());
  kernels->launch_triton("sglang.kernels.ops.memory.small_copy._write_host_ints_kernel", args,
      "{'num_warps': 1, 'debug': False, 'instrumentation_mode': ''}", {1, 1, 1},
      reinterpret_cast<CUstream>(c10::cuda::getCurrentCUDAStream(output.get_device()).stream()));
}

std::pair<at::Tensor, at::Tensor> get_dp_local_info(
    ForwardBatch& batch, const DpAttentionConfig& config) {
  if (!batch.dp_local_start_pos.defined()) {
    const auto& counts = batch.global_num_tokens_gpu;
    if (!counts.defined() || counts.dim() != 1 || counts.scalar_type() != at::kLong ||
        (counts.numel() != 1 && counts.numel() != config.topology.attn_dp_size()))
      throw std::invalid_argument("DP local slice requires per-replica int64 counts");
    const auto slot = counts.numel() == 1 ? 0 : config.topology.attn_dp_rank(config.tp_rank);
    const auto cumulative = at::cumsum(counts, 0);
    batch.dp_local_start_pos = slot == 0 ? at::zeros_like(cumulative[0]) : cumulative[slot - 1];
    batch.dp_local_num_tokens = counts[slot];
  }
  return {batch.dp_local_start_pos, batch.dp_local_num_tokens};
}

namespace {
void validate_rows(const at::Tensor& global, const at::Tensor& local, bool allow_alias = false) {
  if (!global.defined() || !local.defined() || global.dim() < 1 || local.dim() < 1 ||
      global.sizes().slice(1) != local.sizes().slice(1) ||
      global.device() != local.device() || global.scalar_type() != local.scalar_type() ||
      !global.is_contiguous() || !local.is_contiguous() || (!allow_alias && global.is_alias_of(local)))
    throw std::invalid_argument("DP transport requires distinct contiguous buffers with matching row shapes");
}
void validate_groups(const DpAttentionConfig& config, const NcclGroup& tp,
                     const NcclGroup& attention) {
  if (tp.rank() != config.tp_rank || tp.world_size() != config.topology.tp_size() ||
      attention.rank() != config.topology.attn_tp_rank(config.tp_rank) ||
      attention.world_size() != config.topology.attn_tp_size() || tp.devices() != attention.devices())
    throw std::invalid_argument("DP transport groups do not match the worker topology");
}
void copy_rows(at::Tensor& dst, const at::Tensor& src, const at::Tensor& offset,
               const at::Tensor& count, bool offset_src, const PackageKernels* kernels) {
  if (src.device().is_cpu()) {
    const auto start = offset.item<std::int64_t>(), n = count.item<std::int64_t>();
    const auto src_start = offset_src ? start : 0, dst_start = offset_src ? 0 : start;
    const auto length = std::min({n, src.size(0) - src_start, dst.size(0) - dst_start});
    if (length > 0) dst.narrow(0, dst_start, length).copy_(src.narrow(0, src_start, length));
    return;
  }
  if (!src.is_cuda() || !kernels || offset.device() != src.device() || count.device() != src.device())
    throw std::invalid_argument("CUDA DP row transport requires device counts and the kernel package");
  const auto max_size = std::min(src.numel(), dst.numel());
  if (!max_size) return;
  std::int64_t chunk_size = 1;
  for (auto dimension : src.sizes().slice(1)) chunk_size *= dimension;
  constexpr std::int64_t block = 8192;  // memcpy_triton's launch contract.
  TritonLaunchArgs args;
  args.pointer(dst).pointer(src).pointer(offset).pointer(count)
      .constexpr_bool(offset_src).integer(chunk_size).constexpr_int(block);
  const c10::cuda::CUDAGuard guard(src.device());
  kernels->launch_triton("sglang.kernels.ops.memory.memcpy_triton.memcpy_triton_kernel", args,
      "{'num_warps': 4, 'num_stages': 3}",
      {static_cast<unsigned>((max_size + block - 1) / block), 1, 1},
      reinterpret_cast<CUstream>(c10::cuda::getCurrentCUDAStream(src.get_device()).stream()));
}
void dp_gather(at::Tensor& global, at::Tensor& local, ForwardBatch& batch,
               const DpAttentionConfig& config, NcclGroup& tp, NcclGroup& attention,
               const PackageKernels* kernels, bool partial) {
  validate_rows(global, local);
  validate_groups(config, tp, attention);
  const auto attn_width = config.topology.attn_tp_size();
  const auto attn_rank = config.topology.attn_tp_rank(config.tp_rank);
  if (batch.dp_padding_mode == DpPaddingMode::MAX_LEN) {
    if (local.size(0) % attn_width || global.size(0) != local.size(0) * config.topology.attn_dp_size())
      throw std::invalid_argument("MAX_LEN DP rows must align to attention TP and fill each DP slot");
    if (attn_width == 1) {
      tp.all_gather_into_tensor(global, local);
    } else {
      if (!partial && attn_rank != 0) local.zero_();
      auto scattered = local.narrow(0, attn_rank * (local.size(0) / attn_width), local.size(0) / attn_width);
      attention.reduce_scatter_tensor(scattered, local);
      tp.all_gather_into_tensor(global, scattered);
    }
    return;
  }
  const auto [start, count] = get_dp_local_info(batch, config);
  global.zero_();
  if (local.size(0) > 0 && (partial || attn_rank == 0))
    copy_rows(global, local, start, count, false, kernels);
  if (!local.is_floating_point()) {
    tp.inplace_all_reduce(global);
  } else {
    std::vector<at::Tensor> result{global};
    tp.all_reduce_sum(result);
    // Custom all-reduce can return fresh storage; keep the caller's buffer.
    if (!result.front().is_same(global)) global.copy_(result.front());
  }
}
}  // namespace

void dp_gather_partial(at::Tensor& global, at::Tensor& local, ForwardBatch& batch,
    const DpAttentionConfig& config, NcclGroup& tp, NcclGroup& attention,
    const PackageKernels* kernels) {
  dp_gather(global, local, batch, config, tp, attention, kernels, true);
}
void dp_gather_replicate(at::Tensor& global, at::Tensor& local, ForwardBatch& batch,
    const DpAttentionConfig& config, NcclGroup& tp, NcclGroup& attention,
    const PackageKernels* kernels) {
  dp_gather(global, local, batch, config, tp, attention, kernels, false);
}
void dp_scatter(at::Tensor& local, const at::Tensor& global, ForwardBatch& batch,
    const DpAttentionConfig& config, const PackageKernels* kernels) {
  validate_rows(global, local);
  const auto [start, count] = get_dp_local_info(batch, config);
  local.zero_();
  if (local.size(0) > 0) copy_rows(local, global, start, count, true, kernels);
}
void dp_reduce_scatter_tensor(at::Tensor& output, at::Tensor& input,
    const DpAttentionConfig& config, NcclGroup& tp, NcclGroup& attention) {
  validate_rows(input, output, true);
  validate_groups(config, tp, attention);
  if (input.size(0) % tp.world_size() ||
      input.size(0) != output.size(0) * config.topology.attn_dp_size())
    throw std::invalid_argument("DP reduce-scatter requires rank-aligned global/local row buffers");
  if (config.topology.attn_tp_size() == 1) {
    tp.reduce_scatter_tensor(output, input);
  } else {
    auto scattered = input.narrow(0, config.tp_rank * (input.size(0) / tp.world_size()),
                                  input.size(0) / tp.world_size());
    tp.reduce_scatter_tensor(scattered, input);
    attention.all_gather_into_tensor(output, scattered);
  }
}
}  // namespace qvac_grid
