#pragma once
#include "qvac_grid/kernels/triton_specialization.h"
#include <ATen/ATen.h>
#include <optional>
#include <string>
#include <variant>
#include <vector>

namespace qvac_grid {
class PackageKernels;
// Python's None / number / Tensor scale contract. Undefined tensors also
// represent None, so model-owned optional scale tensors can be passed directly.
using KVCacheScale = std::variant<std::monostate, double, at::Tensor>;
// Per-tensor E4M3 cache conversion used by the Hopper sparse/draft reference.
at::Tensor quantize_e4m3_cache_row(const at::Tensor&, const at::Tensor& scale = {});
std::optional<double> resolve_fused_kv_scale(const KVCacheScale&,
    const at::Tensor& layer_scale, std::optional<double> layer_scale_float);

// Inputs have already been converted to the pool's storage dtype by its
// quantization boundary. Writes only each request's committed prefix; locations
// are physical ids.
void set_kv_buffer_prefix_valid(const PackageKernels&, at::Tensor key,
    at::Tensor value, const at::Tensor& key_cache, const at::Tensor& value_cache,
    at::Tensor locations, at::Tensor commit_lens, std::int64_t row_dim);
// The launch arguments set_kv_buffer_prefix_valid passes (contiguous inputs).
TritonLaunchArgs set_kv_buffer_prefix_valid_args(const at::Tensor& key,
    const at::Tensor& value, const at::Tensor& key_cache, const at::Tensor& value_cache,
    const at::Tensor& locations, const at::Tensor& commit_lens, std::int64_t row_dim);
// Keys of set_kv_buffer_prefix_valid into these 16-bit caches for up to
// max_requests requests of `width` locations each (int64 [requests, width]
// locations, int32 [requests] commit lengths); none for 8-bit caches, which
// take the FP8 kernel. prepare_* compiles them before serving.
std::vector<std::string> set_kv_buffer_prefix_valid_warmup_keys(const at::Tensor& key_cache,
    const at::Tensor& value_cache, std::int64_t max_requests, std::int64_t width);
void prepare_set_kv_buffer_prefix_valid(const PackageKernels&, const at::Tensor& key_cache,
    const at::Tensor& value_cache, std::int64_t max_requests, std::int64_t width);
void set_kv_buffer_prefix_valid_fp8(const PackageKernels&, at::Tensor key,
    at::Tensor value, const at::Tensor& key_cache, const at::Tensor& value_cache,
    double key_scale, double value_scale, at::Tensor locations,
    at::Tensor commit_lens, std::int64_t row_dim,
    bool key_scale_is_tensor = false, bool value_scale_is_tensor = false);
}  // namespace qvac_grid
