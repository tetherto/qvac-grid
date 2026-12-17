#include "qvac_grid/kernels/dflash_ops.h"
#include "qvac_grid/kernels/package_kernels.h"

#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <bit>
#include <set>
#include <stdexcept>
#include <string>

namespace qvac_grid {
namespace {
constexpr const char* module = "sglang.kernels.ops.speculative.dflash.";
constexpr const char* kPrepareBlock = "_prepare_dflash_draft_block_contig_kernel";
constexpr const char* kAcceptBonus = "_dflash_accept_bonus_contig_kernel";
// Both contiguous block kernels: num_warps from next_power_of_2(block_size).
std::string block_options(std::int64_t block_size) {
  const auto block = std::bit_ceil(static_cast<std::uint64_t>(block_size));
  const int warps = block <= 16 ? 1 : block <= 32 ? 2 : block <= 64 ? 4 : 8;
  return "{'num_warps': " + std::to_string(warps) + ", 'debug': False, 'instrumentation_mode': ''}";
}
CUstream stream(const at::Tensor& t) {
  return reinterpret_cast<CUstream>(c10::cuda::getCurrentCUDAStream(t.get_device()).stream());
}
void device(const PackageKernels& kernels, const at::Tensor& ref,
            std::initializer_list<at::Tensor> tensors) {
  if (!ref.is_cuda() || ref.get_device() != kernels.device_index())
    throw std::invalid_argument("DFLASH kernel requires its package's CUDA device");
  for (const auto& t : tensors)
    if (!t.defined() || t.device() != ref.device())
      throw std::invalid_argument("DFLASH kernel tensors must share a device");
}
}

void prepare_dflash_draft_block_unchecked(const PackageKernels& kernels,
    const at::Tensor& bonus, const at::Tensor& prefix, const at::Tensor& reqs,
    const at::Tensor& table, const at::Tensor& ids, const at::Tensor& positions,
    const at::Tensor& locs, std::int64_t mask_token_id) {
  auto bs = bonus.numel();
  if (!bs) return;
  TORCH_CHECK(table.dim() == 2 && table.stride(1) == 1,
      "DFLASH Triton prepare_block requires row-major req_to_token");
  for (const auto& t : {ids, positions, locs})
    TORCH_CHECK(t.dim() == 2 && t.is_contiguous(), "DFLASH Triton prepare_block requires contiguous outputs");
  device(kernels, bonus, {prefix, reqs, table, ids, positions, locs});
  const c10::cuda::CUDAGuard guard(bonus.device());
  auto args = prepare_dflash_draft_block_args(bonus, prefix, reqs, table, ids, positions, locs,
                                              mask_token_id);
  kernels.launch_triton(std::string(module) + kPrepareBlock, args, block_options(ids.size(1)),
      {static_cast<std::uint32_t>(bs), 1, 1}, stream(bonus));
}

TritonLaunchArgs prepare_dflash_draft_block_args(const at::Tensor& bonus,
    const at::Tensor& prefix, const at::Tensor& reqs, const at::Tensor& table,
    const at::Tensor& ids, const at::Tensor& positions, const at::Tensor& locs,
    std::int64_t mask_token_id) {
  const auto block_size = ids.size(1);
  TritonLaunchArgs args;
  args.pointer(bonus).pointer(prefix).pointer(reqs).pointer(table).pointer(ids)
      .pointer(positions).pointer(locs).integer(bonus.stride(0)).integer(prefix.stride(0))
      .integer(reqs.stride(0)).integer(table.stride(0)).integer(ids.stride(0))
      .integer(positions.stride(0)).integer(locs.stride(0)).integer(table.size(1))
      .integer(block_size).integer(mask_token_id)
      .constexpr_int(std::bit_ceil(static_cast<std::uint64_t>(block_size)));
  return args;
}

TritonLaunchArgs dflash_accept_bonus_args(const at::Tensor& candidates,
    const at::Tensor& target, const at::Tensor& accept, const at::Tensor& commit,
    const at::Tensor& bonus, const at::Tensor& out, const at::Tensor& prefix,
    const at::Tensor& next) {
  const auto block_size = candidates.size(1);
  TritonLaunchArgs args;
  args.pointer(candidates).pointer(target).pointer(accept).pointer(commit)
      .pointer(bonus).pointer(out).pointer(prefix).pointer(next)
      .integer(candidates.stride(0)).integer(target.stride(0)).integer(accept.stride(0))
      .integer(commit.stride(0)).integer(bonus.stride(0)).integer(out.stride(0))
      .integer(prefix.stride(0)).integer(next.stride(0)).integer(block_size)
      .constexpr_int(std::bit_ceil(static_cast<std::uint64_t>(block_size)));
  return args;
}

std::vector<std::pair<std::string, std::string>> dflash_step_warmup_keys(
    const at::Tensor& req_to_token, std::int64_t max_requests, std::int64_t block_size,
    std::int64_t mask_token_id) {
  // The worker's per-step launches over its own [bs] / [bs, block] buffers
  // and the request table: keys follow the batch size only through Triton's
  // integer classes.
  std::set<std::pair<std::string, std::string>> keys;
  if (block_size <= 0) return {};
  const auto options = block_options(block_size);
  for (const auto bs : triton_integer_class_values(max_requests)) {
    const auto i64 = triton_key_tensor(at::kLong, {bs});
    const auto i32 = triton_key_tensor(at::kInt, {bs});
    const auto rows = triton_key_tensor(at::kLong, {bs, block_size});
    keys.emplace(std::string(module) + kPrepareBlock, prepare_dflash_draft_block_args(
        i64, i64, i64, req_to_token, rows, rows, rows, mask_token_id).key(options));
    keys.emplace(std::string(module) + kAcceptBonus, dflash_accept_bonus_args(
        rows, rows, i32, i32, i64, rows, i64, i64).key(options));
  }
  return {keys.begin(), keys.end()};
}

at::Tensor assign_extend_cache_locs(const PackageKernels& kernels,
    const at::Tensor& reqs, const at::Tensor& table, const at::Tensor& start,
    const at::Tensor& end, std::int64_t bs, std::int64_t tokens) {
  device(kernels, table, {reqs, start, end});
  const c10::cuda::CUDAGuard guard(table.device());
  auto out = at::empty({bs * tokens}, table.options().dtype(at::kLong));
  if (!bs) return out;
  TritonLaunchArgs args;
  args.pointer(reqs).pointer(table).pointer(start).pointer(end).pointer(out)
      .constexpr_int(table.size(1)).constexpr_int(std::bit_ceil(static_cast<std::uint64_t>(bs)));
  kernels.launch_triton("sglang.kernels.ops.speculative.cache_locs.assign_extend_cache_locs", args,
      "{'num_warps': 4, 'debug': False, 'instrumentation_mode': ''}",
      {static_cast<std::uint32_t>(bs), 1, 1}, stream(table));
  return out;
}

void compute_dflash_accept_bonus_triton_unchecked(const PackageKernels& kernels,
    const at::Tensor& candidates, const at::Tensor& target,
    const at::Tensor& accept, const at::Tensor& commit, const at::Tensor& bonus,
    const at::Tensor& out, const at::Tensor& prefix, const at::Tensor& next) {
  TORCH_CHECK(candidates.dim() == 2, "DFLASH candidates must be 2D");
  auto bs = candidates.size(0), block_size = candidates.size(1);
  if (!bs) return;
  for (const auto& t : {candidates, target, out})
    TORCH_CHECK(t.dim() == 2 && t.is_contiguous(), "DFLASH Triton accept_bonus requires contiguous rows");
  for (const auto& t : {accept, commit, bonus, next})
    TORCH_CHECK(t.is_contiguous(), "DFLASH Triton accept_bonus requires contiguous outputs");
  TORCH_CHECK(prefix.dim() == 1, "DFLASH Triton accept_bonus requires 1D prefix_lens");
  device(kernels, candidates, {target, accept, commit, bonus, out, prefix, next});
  const c10::cuda::CUDAGuard guard(candidates.device());
  auto args = dflash_accept_bonus_args(candidates, target, accept, commit, bonus, out, prefix, next);
  kernels.launch_triton(std::string(module) + kAcceptBonus, args, block_options(block_size),
      {static_cast<std::uint32_t>(bs), 1, 1}, stream(candidates));
}

std::pair<at::Tensor, at::Tensor> compute_dflash_correct_drafts_and_bonus(
    const PackageKernels& kernels, const at::Tensor& candidates, const at::Tensor& target) {
  TORCH_CHECK(candidates.dim() == 2, "candidates must be 2D");
  TORCH_CHECK(target.sizes() == candidates.sizes(), "target_predict must have the same shape as candidates");
  auto bs = candidates.size(0), block_size = candidates.size(1);
  TORCH_CHECK(bs > 0, "batch size must be positive");
  TORCH_CHECK(block_size > 0, "block_size must be positive");
  if (!candidates.is_cuda()) {
    auto matches = candidates.slice(1, 1) == target.slice(1, 0, block_size - 1);
    auto count = matches.to(at::kInt).cumprod(1).sum(1);
    auto bonus = target.index({at::arange(bs, target.options().dtype(at::kLong)), count});
    return {count.to(at::kInt), bonus.to(at::kLong)};
  }
  device(kernels, candidates, {target});
  const c10::cuda::CUDAGuard guard(candidates.device());
  auto accept = at::empty({bs}, candidates.options().dtype(at::kInt));
  auto bonus = at::empty({bs}, candidates.options().dtype(at::kLong));
  auto c = candidates.contiguous(), t = target.contiguous();
  TritonLaunchArgs args;
  args.pointer(c).pointer(t).pointer(accept).pointer(bonus).integer(block_size)
      .constexpr_int(std::bit_ceil(static_cast<std::uint64_t>(std::max<std::int64_t>(block_size - 1, 1))));
  kernels.launch_triton(std::string(module) + "_fused_correct_drafts_and_bonus_kernel", args,
      "{'num_warps': 4, 'debug': False, 'instrumentation_mode': ''}",
      {static_cast<std::uint32_t>(bs), 1, 1}, stream(candidates));
  return {accept, bonus};
}

void rebuild_compact_draft_req_to_token(const PackageKernels& kernels,
    const at::Tensor& draft, const at::Tensor& target, const at::Tensor& reqs,
    const at::Tensor& start, const at::Tensor& prefix, const at::Tensor& verify,
    std::int64_t bs, std::int64_t block, const at::Tensor& full_to_swa) {
  device(kernels, draft, {target, reqs, start, prefix, verify});
  if (full_to_swa.defined()) device(kernels, draft, {full_to_swa});
  // Triton's NVIDIA driver suppresses a zero-volume grid.
  if (bs == 0) return;
  const c10::cuda::CUDAGuard guard(draft.device());
  TritonLaunchArgs args;
  args.pointer(draft).pointer(target).pointer(reqs).pointer(start).pointer(prefix)
      .pointer(verify).integer(verify.stride(0))
      .pointer(full_to_swa.defined() ? full_to_swa : draft)
      .constexpr_int(draft.size(1)).constexpr_int(target.size(1))
      .constexpr_int(block).constexpr_bool(full_to_swa.defined());
  kernels.launch_triton("sglang.kernels.ops.speculative.cache_locs.rebuild_compact_draft_req_to_token",
      args, "{'num_warps': 4, 'num_stages': 3, 'debug': False, 'instrumentation_mode': ''}",
      {static_cast<std::uint32_t>(bs), 1, 1}, stream(draft));
}

at::Tensor dflash_grouped_conv(const PackageKernels& kernels,
    const at::Tensor& hidden, const at::Tensor& delta, const at::Tensor& base,
    std::int64_t block_size, std::int64_t group_size, std::int64_t taps) {
  device(kernels, hidden, {delta, base});
  if (hidden.dim() != 2 || delta.dim() != 3 || base.dim() != 2 ||
      block_size <= 0 || group_size <= 0 || taps <= 0 ||
      hidden.size(1) % group_size || hidden.stride(1) != 1 ||
      delta.stride(2) != 1 || base.stride(1) != 1 ||
      delta.sizes() != at::IntArrayRef({hidden.size(0), taps, hidden.size(1) / group_size}) ||
      base.sizes() != at::IntArrayRef({taps, hidden.size(1)}))
    throw std::invalid_argument("DFLASH grouped convolution requires [tokens,hidden], [tokens,taps,groups], [taps,hidden]");
  const c10::cuda::CUDAGuard guard(hidden.device());
  auto out = at::empty_like(hidden);
  if (hidden.size(0) == 0) return out;
  TritonLaunchArgs args;
  args.pointer(hidden).pointer(delta).pointer(base).pointer(out)
      .integer(hidden.size(1)).integer(hidden.stride(0)).integer(delta.stride(0))
      .integer(delta.stride(1)).integer(base.stride(0)).integer(out.stride(0))
      .integer(block_size).constexpr_int(taps).constexpr_int(group_size).constexpr_int(1024);
  const auto options = hidden.size(0) < 256
      ? "{'num_warps': 4, 'debug': False, 'instrumentation_mode': ''}"
      : "{'num_warps': 2, 'debug': False, 'instrumentation_mode': ''}";
  kernels.launch_triton(std::string(module) + "_dflash_grouped_conv_kernel", args, options,
      {static_cast<std::uint32_t>(hidden.size(0)),
       static_cast<std::uint32_t>((hidden.size(1) + 1023) / 1024), 1}, stream(hidden));
  return out;
}

std::pair<at::Tensor, at::Tensor> selector_walk_triton(
    const PackageKernels& kernels, const at::Tensor& ids, const at::Tensor& scores,
    const at::Tensor& uniforms, const at::Tensor& temperatures, const at::Tensor& greedy) {
  device(kernels, scores, {ids, uniforms, temperatures, greedy});
  if (ids.dim() != 3 || ids.scalar_type() != at::kLong ||
      scores.sizes() != at::IntArrayRef({ids.size(0), ids.size(1), ids.size(2), ids.size(2)}) ||
      uniforms.sizes() != at::IntArrayRef({ids.size(0), ids.size(1)}) ||
      temperatures.numel() != ids.size(0) || greedy.numel() != ids.size(0) ||
      ids.size(1) <= 0 || ids.size(2) <= 0)
    throw std::invalid_argument("DFLASH selector requires candidate [batch,slots,k] and score [batch,slots,k,k] tensors");
  const c10::cuda::CUDAGuard guard(scores.device());
  auto tokens = at::empty({ids.size(0), ids.size(1)}, scores.options().dtype(at::kLong));
  auto q = at::empty(ids.sizes(), scores.options().dtype(at::kFloat));
  auto s = scores.contiguous(), c = ids.contiguous(), u = uniforms.contiguous();
  auto t = temperatures.contiguous(), g = greedy.contiguous();
  TritonLaunchArgs args;
  args.pointer(s).pointer(c).pointer(u).pointer(t).pointer(g).pointer(tokens).pointer(q)
      .constexpr_int(ids.size(1)).constexpr_int(ids.size(2));
  kernels.launch_triton(std::string(module) + "_selector_walk_kernel", args,
      "{'num_warps': 1, 'debug': False, 'instrumentation_mode': ''}",
      {static_cast<std::uint32_t>(ids.size(0)), 1, 1}, stream(scores));
  return {tokens, q};
}
}  // namespace qvac_grid
