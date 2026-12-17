#include "qvac_grid/mem_cache/dsa_kv_pool.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/kernels/tvm_ffi_call.h"
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

#include <stdexcept>
#include <cmath>

namespace qvac_grid {
namespace {
CUstream stream(const at::Tensor& tensor) {
  return reinterpret_cast<CUstream>(c10::cuda::getCurrentCUDAStream(tensor.get_device()).stream());
}
void require_locations(const at::Tensor& loc, const at::Tensor& buffer) {
  if (!buffer.is_cuda() || loc.device() != buffer.device() || loc.dim() != 1 ||
      !loc.is_contiguous() || (loc.scalar_type() != at::kInt && loc.scalar_type() != at::kLong))
    throw std::invalid_argument("DSA cache writes require contiguous integer locations on the CUDA pool device");
}
}
void DSATokenToKVPool::set_mla_kv_buffer(const PackageKernels& kernels,
    std::int64_t id, const at::Tensor& loc, const at::Tensor& source, bool use_gdc,
    std::optional<double> fp8_scale) {
  const auto& buffer = raw_key_buffer(id);
  require_locations(loc, buffer);
  if (descriptor_.qk_rope_head_dim != 0)
    throw std::invalid_argument("DSA RoPE pool writes require the k_nope/k_rope overload");
  auto key = source;
  if (fp8_scale) {
    if (descriptor_.dtype != at::kFloat8_e4m3fn || !(*fp8_scale > 0) || !std::isfinite(*fp8_scale) ||
        !key.defined() || key.scalar_type() != at::kBFloat16)
      throw std::invalid_argument("scaled DSA cache writes require BF16 latents, E4M3 storage and a positive finite scale");
    // Scaled FP8 stores saturate to finite values: the Triton scatter converts
    // to the destination pointer dtype on store (cvt.rn.satfinite).
    if (*fp8_scale != 1.0) key = key.to(at::kFloat).div_(*fp8_scale);
  } else if (key.defined() && key.is_floating_point() && key.scalar_type() != descriptor_.dtype) {
    // A raw-dtype pool casts the written rows to its dtype, e.g. BF16 latents
    // into an FP8 pool.
    key = key.to(descriptor_.dtype);
  }
  if (!key.defined() || key.device() != buffer.device() || (!fp8_scale && key.scalar_type() != descriptor_.dtype) ||
      (key.dim() != 2 && key.dim() != 3) || key.size(0) != loc.numel() ||
      key.numel() != loc.numel() * descriptor_.kv_lora_rank || key.stride(-1) != 1 ||
      (key.dim() == 3 && key.size(1) != 1))
    throw std::invalid_argument("DSA NoPE cache write requires [tokens, 1, kv_lora_rank] or [tokens, kv_lora_rank]");
  if (kernels.device_index() != buffer.get_device())
    throw std::invalid_argument("DSA KV writer package is bound to another CUDA device");
  if (!loc.numel()) return;
  const c10::cuda::CUDAGuard guard(buffer.device());
  std::int64_t block = 1;
  while (block < descriptor_.kv_lora_rank) block *= 2;
  // set_mla_kv_buffer_kernel_norope takes reserved_skip_index; the package
  // declares it as reserved_skip_index_v1.
  bool declared = false;
  for (const auto& data : kernels.manifest().data_files()) {
    if (data.name != "triton_call_abis") continue;
    const auto& abis = kernels.data(data.name).object();
    const auto entry = abis.find("set_mla_kv_buffer_kernel_norope");
    if (entry == abis.end()) continue;
    if (entry->second.string() != "reserved_skip_index_v1")
      throw std::runtime_error("unsupported DSA NoPE writer ABI: " + entry->second.string());
    declared = true;
  }
  if (!declared)
    throw std::runtime_error("kernel package does not declare the DSA NoPE writer ABI "
                             "(triton_call_abis set_mla_kv_buffer_kernel_norope)");
  TritonLaunchArgs args;
  args.pointer(buffer).pointer(key).pointer(loc)
      .integer(0)  // reserved_skip_index: slot zero is reserved.
      .constexpr_int(buffer.stride(0)).constexpr_int(key.stride(0))
      .constexpr_int(descriptor_.kv_lora_rank).constexpr_int(block).constexpr_bool(use_gdc);
  // The NoPE branch is taken before the TMA path. The package-declared ABI
  // skips the reserved slot zero.
  kernels.launch_triton("sglang.kernels.ops.kvcache.mla_buffer.set_mla_kv_buffer_kernel_norope", args,
      use_gdc ? "{'launch_pdl': True, 'debug': False, 'instrumentation_mode': ''}"
              : "{'debug': False, 'instrumentation_mode': ''}",
      {static_cast<std::uint32_t>(loc.numel()), 1, 1}, stream(buffer));
}
void DSATokenToKVPool::set_mla_kv_buffer(const PackageKernels& kernels,
    std::int64_t id, const at::Tensor& loc, const at::Tensor& nope_in,
    const at::Tensor& rope_in, bool use_gdc) {
  const auto& d = descriptor_;
  if (d.qk_rope_head_dim == 0) {
    if (rope_in.defined() && rope_in.numel())
      throw std::invalid_argument("DSA NoPE pool received a RoPE tail");
    set_mla_kv_buffer(kernels, id, loc, nope_in, use_gdc);
    return;
  }
  const auto& buffer = raw_key_buffer(id);
  require_locations(loc, buffer);
  const auto rows = loc.numel();
  const auto cast = [&](const at::Tensor& t) {
    return t.defined() && t.is_floating_point() && t.scalar_type() != d.dtype ? t.to(d.dtype) : t;
  };
  const auto nope = cast(nope_in), rope = cast(rope_in);
  const auto shaped = [&](const at::Tensor& t, std::int64_t width) {
    return t.defined() && t.device() == buffer.device() && t.scalar_type() == d.dtype &&
        (t.dim() == 2 || (t.dim() == 3 && t.size(1) == 1)) && t.size(0) == rows &&
        t.size(-1) == width && t.stride(-1) == 1;
  };
  if (!shaped(nope, d.kv_lora_rank) || !shaped(rope, d.qk_rope_head_dim))
    throw std::invalid_argument("DSA RoPE cache write requires pool-dtype [tokens(,1), kv_lora_rank] and [tokens(,1), qk_rope_head_dim] rows");
  if (kernels.device_index() != buffer.get_device())
    throw std::invalid_argument("DSA KV writer package is bound to another CUDA device");
  const auto element = static_cast<std::int64_t>(buffer.element_size());
  const auto nope_bytes = d.kv_lora_rank * element, rope_bytes = d.qk_rope_head_dim * element;
  // The TMA row writer needs programmatic dependent launch and 16-byte rows.
  if (!use_gdc || (nope_bytes + rope_bytes) % 16)
    throw std::invalid_argument("DSA RoPE cache write requires the SM90+ TMA writer (PDL, 16-byte rows); the Triton fallback is not packaged");
  if (!rows) return;
  const c10::cuda::CUDAGuard guard(buffer.device());
  // MLATokenToKVPool stores FP8 as uint8 (store_dtype) and writes byte views.
  const auto bytes = [&](at::Tensor t) {
    t = t.reshape({rows, t.size(-1)});
    return d.dtype == at::kFloat8_e4m3fn ? t.view(at::kByte) : t;
  };
  auto table = buffer.view({buffer.size(0), d.kv_cache_dim()});
  if (d.dtype == at::kFloat8_e4m3fn) table = table.view(at::kByte);
  // set_mla_kv_buffer_module: load_jit(f"set_mla_kv_buffer_{nope}_{rope}",
  // *make_cpp_args(nope_bytes, rope_bytes, use_pdl)).
  const auto widths = std::to_string(nope_bytes) + "_" + std::to_string(rope_bytes);
  const auto operation = "set_mla_kv_buffer_" + widths + "_" + widths + "_true";
  // num_warps is ignored by the module; reserved_skip_index = 0. The table is
  // token-major: page_size 1, row_stride 0.
  tvm_ffi_call(kernels.tvm_function(operation, "set_mla_kv_buffer"), buffer.device(),
      table, loc, bytes(nope), bytes(rope), std::int64_t{0}, std::int64_t{0},
      std::int64_t{1}, std::int64_t{0});
}
void DSATokenToKVPool::set_index_k_scale_buffer(const PackageKernels& kernels,
    std::int64_t id, const at::Tensor& loc, const at::Tensor& key, const at::Tensor& scale) {
  const auto& buffer = raw_index_k_with_scale_buffer(id);
  require_locations(loc, buffer);
  if (!buffer.size(0)) throw std::invalid_argument("DSA index-share layer has no writable index cache");
  if (key.device() != buffer.device() || scale.device() != buffer.device() ||
      key.scalar_type() != at::kFloat8_e4m3fn || scale.scalar_type() != at::kFloat ||
      key.sizes() != at::IntArrayRef({loc.numel(), descriptor_.index_head_dim}) ||
      scale.numel() != loc.numel() || !key.is_contiguous() || !scale.is_contiguous())
    throw std::invalid_argument("DSA index writes require contiguous FP8 [tokens, 128] keys and one FP32 scale per token");
  if (kernels.device_index() != buffer.get_device())
    throw std::invalid_argument("DSA index writer package is bound to another CUDA device");
  if (!loc.numel()) return;
  const c10::cuda::CUDAGuard guard(buffer.device());
  const auto loc64 = loc.to(at::kLong);
  TritonLaunchArgs args;
  args.pointer(buffer.view(at::kFloat8_e4m3fn)).pointer(buffer.view(at::kFloat))
      .pointer(loc64).pointer(key).pointer(scale).integer(key.stride(0))
      .constexpr_int(descriptor_.index_page_size()).constexpr_int(descriptor_.index_page_bytes())
      .constexpr_int(descriptor_.index_head_dim)
      .constexpr_int(descriptor_.index_page_size() * descriptor_.index_head_dim)
      .constexpr_int(0);  // CUDA uses the unshuffled index layout
  kernels.launch_triton("sglang.kernels.ops.kvcache.dsa_index_k_cache._set_k_and_s_triton_kernel", args,
      "{'debug': False, 'instrumentation_mode': ''}",
      {static_cast<std::uint32_t>(loc.numel()), 1, 1}, stream(buffer));
}
}  // namespace qvac_grid
