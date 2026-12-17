#include "qvac_grid/layers/attention/vision_flash4_attention.h"
#include "qvac_grid/kernels/tvm_ffi_call.h"
#include "qvac_grid/entrypoints/http_json.h"

#include <c10/cuda/CUDAGuard.h>
#include <tvm/ffi/container/tuple.h>

#include <cmath>
#include <limits>

namespace qvac_grid {

VisionFlash4Attention::VisionFlash4Attention(const PackageKernels& kernels,
    at::ScalarType dtype, std::int64_t heads, std::int64_t kv_heads,
    std::int64_t head_dim, std::int64_t head_dim_v)
    : device_(kernels.device_index()), dtype_(dtype), heads_(heads),
      kv_heads_(kv_heads), head_dim_(head_dim), head_dim_v_(head_dim_v) {
  if (dtype_ != at::kBFloat16 && dtype_ != at::kHalf)
    throw std::invalid_argument("VisionFlash4Attention supports BF16/FP16 vision attention");
  if (heads <= 0 || kv_heads <= 0 || heads % kv_heads || head_dim <= 0 || head_dim_v <= 0)
    throw std::invalid_argument("VisionFlash4Attention requires positive head dims and Q heads divisible by KV heads");
  cudaDeviceProp properties{};
  if (cudaGetDeviceProperties(&properties, device_) != cudaSuccess || properties.major != 10)
    throw std::invalid_argument("VisionFlash4Attention requires a CUDA SM10x device; select another vision attention backend on this platform");
  const c10::cuda::CUDAGuard guard(device_);
  for (int stage = 1; stage <= 2; ++stage) {
    const json::Value entry(json::Value::Object{
        {"recipe", json::Value(std::string("sglang_fa4_varlen"))},
        {"parameters", json::Value(json::Value::Object{
            {"query_heads", json::Value(heads)}, {"kv_heads", json::Value(kv_heads)},
            {"head_dim", json::Value(head_dim)}, {"head_dim_v", json::Value(head_dim_v)},
            {"dtype", json::Value(std::string(dtype_ == at::kBFloat16 ? "bfloat16" : "float16"))},
            {"tile_m", json::Value(tile_m)}, {"q_stage", json::Value(std::int64_t(stage))}})}});
    functions_[stage - 1] = kernels.cute_dsl_function("vision_fa4_varlen",
        http_json::serialize_json(entry), "func");
  }
}

at::Tensor VisionFlash4Attention::forward(const at::Tensor& q_in,
    const at::Tensor& k_in, const at::Tensor& v_in, const at::Tensor& cu,
    std::int64_t max_seqlen, double scale) const {
  // A non-unit last stride is made contiguous, and Q/K/V are dense for the
  // dedicated hd256 kernel, which assumes dense strides.
  const bool dense = head_dim_ == 256 && head_dim_v_ == 256;
  const auto prepare = [&](const at::Tensor& t, std::int64_t heads, std::int64_t dim) {
    if (!t.defined() || !t.is_cuda() || t.get_device() != device_ ||
        t.scalar_type() != dtype_ || t.dim() != 3 || t.size(0) <= 0 ||
        t.size(1) != heads || t.size(2) != dim)
      throw std::invalid_argument("VisionFlash4Attention expects CUDA [tokens, heads, dim] Q/K/V of its prepared geometry, device and dtype");
    auto result = (dense || t.stride(-1) != 1) ? t.contiguous() : t;
    if (reinterpret_cast<std::uintptr_t>(result.data_ptr()) % 16)
      throw std::invalid_argument("VisionFlash4Attention requires 16-byte aligned Q/K/V");
    return result;
  };
  const auto q = prepare(q_in, heads_, head_dim_), k = prepare(k_in, kv_heads_, head_dim_),
             v = prepare(v_in, kv_heads_, head_dim_v_);
  if (k.size(0) != q.size(0) || v.size(0) != q.size(0) || !cu.is_cuda() ||
      cu.get_device() != device_ || cu.scalar_type() != at::kInt || cu.dim() != 1 ||
      !cu.is_contiguous() || cu.numel() < 2 || max_seqlen <= 0 || max_seqlen > q.size(0) ||
      !std::isfinite(scale) || scale <= 0)
    throw std::invalid_argument("VisionFlash4Attention expects matching Q/K/V tokens, int32 cumulative lengths, a positive max_seqlen and a positive finite scale");
  const c10::cuda::CUDAGuard guard(device_);
  auto output = at::empty({q.size(0), heads_, head_dim_v_}, q.options());
  const tvm::ffi::Tuple<tvm::ffi::Any, tvm::ffi::Any> aux(nullptr, nullptr);
  // interface._flash_attn_fwd: no LSE, seqused, pages, window, sink,
  // descales, sparse mask, auxiliary data or bias for encoder self-attention.
  // The dedicated hd256 kernel takes no scale-factor (SFQ/SFK/SFV) arguments.
  const auto function = functions_[q_stage(max_seqlen, heads_ / kv_heads_) - 1];
  if (dense)
    tvm_ffi_call(function, q.device(), q, k, v, output, nullptr, float(scale), cu, cu,
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, aux, nullptr);
  else
    tvm_ffi_call(function, q.device(), q, k, v, output, nullptr, float(scale), cu, cu,
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, aux, nullptr,
        nullptr, nullptr, nullptr);
  return output;
}

}  // namespace qvac_grid
