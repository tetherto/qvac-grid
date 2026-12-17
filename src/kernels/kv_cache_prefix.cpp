#include "qvac_grid/kernels/kv_cache_prefix.h"
#include "qvac_grid/kernels/package_kernels.h"
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <set>
#include <string>
#include <vector>

namespace qvac_grid {
namespace {
constexpr const char* kPrefixValidKernel =
    "sglang.kernels.ops.kvcache.cache_move.set_kv_buffer_prefix_valid_tiled";
std::int64_t prefix_valid_tile(std::int64_t row_bytes) {
  return row_bytes >= 8192 ? 512 : row_bytes >= 4096 ? 256 : 128;
}
std::string prefix_valid_options(std::int64_t row_bytes) {
  return "{'num_warps': " + std::to_string(row_bytes >= 8192 ? 8 : 4) +
         ", 'num_stages': 2, 'debug': False, 'instrumentation_mode': ''}";
}
}  // namespace

at::Tensor quantize_e4m3_cache_row(const at::Tensor& input, const at::Tensor& scale) {
  auto values = scale.defined() ? input.to(at::kFloat).div(scale) : input;
  return values.clamp(-448., 448.).to(at::kFloat8_e4m3fn);
}

std::optional<double> resolve_fused_kv_scale(const KVCacheScale& scale,
    const at::Tensor& layer_scale, std::optional<double> host_scale) {
  if (const auto* value = std::get_if<double>(&scale)) return *value;
  const auto* tensor = std::get_if<at::Tensor>(&scale);
  if (!tensor || !tensor->defined() || tensor->dim() != 0) return std::nullopt;
  if (tensor->device().is_cpu()) return tensor->item<double>();
  if (tensor->is_cuda() && tensor->is_same(layer_scale) && host_scale) return host_scale;
  return std::nullopt;
}

TritonLaunchArgs set_kv_buffer_prefix_valid_args(const at::Tensor& k, const at::Tensor& v,
    const at::Tensor& k_cache, const at::Tensor& v_cache, const at::Tensor& loc,
    const at::Tensor& commit, std::int64_t row_dim) {
  const auto row_bytes = row_dim * static_cast<std::int64_t>(k_cache.element_size());
  TritonLaunchArgs args;
  args.pointer(k).pointer(v).pointer(k_cache).pointer(v_cache).pointer(loc).pointer(commit)
      .integer(k.stride(0) * k.element_size()).integer(v.stride(0) * v.element_size())
      .integer(k_cache.stride(0) * k_cache.element_size())
      .integer(v_cache.stride(0) * v_cache.element_size()).integer(loc.size(1))
      .constexpr_int(row_bytes).constexpr_int(prefix_valid_tile(row_bytes));
  return args;
}

std::vector<std::string> set_kv_buffer_prefix_valid_warmup_keys(const at::Tensor& k_cache,
    const at::Tensor& v_cache, std::int64_t max_requests, std::int64_t width) {
  // Contiguous [requests * width, row...] rows of the cache dtype, an int64
  // [requests, width] location table and int32 [requests] commit lengths:
  // the batch size reaches no integer argument. Rows whose bytes are not a
  // multiple of 16 may start unaligned (a layer's slice of a stacked
  // workspace).
  const auto row_dim = k_cache.numel() / k_cache.size(0);
  const auto row_bytes = row_dim * static_cast<std::int64_t>(k_cache.element_size());
  if (width <= 0 || row_bytes <= 0 || k_cache.element_size() == 1) return {};
  std::set<std::string> keys;
  std::vector<std::int64_t> rows(k_cache.sizes().begin(), k_cache.sizes().end());
  for (const auto requests : triton_integer_class_values(max_requests)) {
    rows.front() = requests * width;
    const auto loc = triton_key_tensor(at::kLong, {requests, width});
    const auto commit = triton_key_tensor(at::kInt, {requests});
    for (const bool aligned : {true, false}) {
      if (!aligned && row_bytes % 16 == 0) continue;
      const auto kv = triton_key_tensor(k_cache.scalar_type(), rows, aligned);
      keys.insert(set_kv_buffer_prefix_valid_args(kv, kv, k_cache, v_cache, loc, commit, row_dim)
                      .key(prefix_valid_options(row_bytes)));
    }
  }
  return {keys.begin(), keys.end()};
}

void prepare_set_kv_buffer_prefix_valid(const PackageKernels& kernels,
    const at::Tensor& k_cache, const at::Tensor& v_cache, std::int64_t max_requests,
    std::int64_t width) {
  for (const auto& key : set_kv_buffer_prefix_valid_warmup_keys(k_cache, v_cache, max_requests, width))
    kernels.prepare_triton(kPrefixValidKernel, key);
}

void set_kv_buffer_prefix_valid(const PackageKernels& kernels, at::Tensor k,
    at::Tensor v, const at::Tensor& k_cache, const at::Tensor& v_cache,
    at::Tensor loc, at::Tensor commit, std::int64_t row_dim) {
  if (!k.numel() || !loc.numel() || !commit.numel()) return;
  const auto row_bytes = row_dim * static_cast<std::int64_t>(k_cache.element_size());
  if (row_bytes <= 0) return;
  const c10::cuda::CUDAGuard guard(k_cache.device());
  k = k.contiguous(); v = v.contiguous();
  loc = loc.contiguous(); commit = commit.contiguous();
  auto args = set_kv_buffer_prefix_valid_args(k, v, k_cache, v_cache, loc, commit, row_dim);
  kernels.launch_triton(kPrefixValidKernel, args, prefix_valid_options(row_bytes),
      {static_cast<std::uint32_t>(loc.size(0)), static_cast<std::uint32_t>(loc.size(1)),
       static_cast<std::uint32_t>((row_bytes + prefix_valid_tile(row_bytes) - 1) /
                                  prefix_valid_tile(row_bytes))},
      reinterpret_cast<CUstream>(c10::cuda::getCurrentCUDAStream(k_cache.get_device()).stream()));
}

void set_kv_buffer_prefix_valid_fp8(const PackageKernels& kernels, at::Tensor k,
    at::Tensor v, const at::Tensor& k_cache, const at::Tensor& v_cache,
    double k_scale, double v_scale, at::Tensor loc, at::Tensor commit,
    std::int64_t row_dim, bool k_tensor, bool v_tensor) {
  if (!k.numel() || !loc.numel() || !commit.numel() || row_dim <= 0) return;
  const c10::cuda::CUDAGuard guard(k_cache.device());
  k = k.contiguous(); v = v.contiguous();
  loc = loc.contiguous(); commit = commit.contiguous();
  const auto tile = row_dim >= 4096 ? 256 : row_dim >= 2048 ? 128 : 64;
  const auto warps = row_dim >= 4096 ? 8 : 4;
  TritonLaunchArgs args;
  args.pointer(k).pointer(v).pointer(k_cache).pointer(v_cache).pointer(loc).pointer(commit)
      .float32(k_scale).float32(v_scale)
      .integer(k.stride(0)).integer(v.stride(0))
      .integer(k_cache.stride(0)).integer(v_cache.stride(0)).integer(loc.size(1))
      .constexpr_int(row_dim).constexpr_int(tile).constexpr_float(448.0)
      .constexpr_bool(k_tensor).constexpr_bool(v_tensor);
  kernels.launch_triton("sglang.kernels.ops.kvcache.cache_move.set_kv_buffer_prefix_valid_tiled_fp8",
      args, "{'num_warps': " + std::to_string(warps) +
          ", 'num_stages': 2, 'debug': False, 'instrumentation_mode': ''}",
      {static_cast<std::uint32_t>(loc.size(0)), static_cast<std::uint32_t>(loc.size(1)),
       static_cast<std::uint32_t>((row_dim + tile - 1) / tile)},
      reinterpret_cast<CUstream>(c10::cuda::getCurrentCUDAStream(k_cache.get_device()).stream()));
}
}  // namespace qvac_grid
