#include "qvac_grid/layers/attention/flashinfer_gdn_kernel.h"
#include "qvac_grid/layers/attention/gdn_attention_metadata.h"
#include "qvac_grid/kernels/tvm_ffi_call.h"
#include <algorithm>
#include <sstream>
#include <stdexcept>

namespace qvac_grid {
at::Tensor FlashInferGDNKernel::decode(
    const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
    const at::Tensor& a, const at::Tensor& b, const at::Tensor& a_log,
    const at::Tensor& dt_bias, const at::Tensor& state,
    const at::Tensor& indices, bool state_pool) const {
  if (q.dim() != 4 || v.dim() != 4 || state.dim() != 4)
    throw std::invalid_argument("FlashInfer GDN decode requires Q/K/V [B,1,H,D] and state [slots,HV,V,K]");
  const auto B = q.size(0), H = q.size(2), K = q.size(3);
  const auto HV = v.size(2), V = v.size(3);
  // The pretranspose implementation in the FlashInfer release the build uses
  // tiles only the first 128 keys and uses one 128-thread output row. Its
  // public API accepts wider heads, but width-256 state updates fail
  // repeatability; do not expose that path.
  if (K != 128 || V != 128)
    throw std::invalid_argument("FlashInfer GDN decode recipe supports head dimensions 128 only; wider pinned kernels have unqualified state updates");
  if (B < 1 || q.size(1) != 1 || H < 1 || HV < 1 || HV % H || K < 128 || V < 128 || V % 8 ||
      k.sizes() != q.sizes() || v.size(0) != B || v.size(1) != 1 ||
      a.sizes() != at::IntArrayRef({B,1,HV}) || b.sizes() != a.sizes() ||
      a_log.sizes() != at::IntArrayRef({HV}) || dt_bias.sizes() != a_log.sizes() ||
      indices.sizes() != at::IntArrayRef({B}) ||
      state.sizes() != at::IntArrayRef({state.size(0),HV,V,K}))
    throw std::invalid_argument("invalid FlashInfer GDN decode shape");
  for (const auto* tensor : {&q, &k, &v, &a, &b, &dt_bias})
    if (tensor->scalar_type() != at::kBFloat16)
      throw std::invalid_argument("FlashInfer GDN decode recipe requires BF16 inputs");
  if (state.scalar_type() != at::kFloat || a_log.scalar_type() != at::kFloat ||
      indices.scalar_type() != at::kInt || !state.is_contiguous())
    throw std::invalid_argument("FlashInfer GDN decode requires contiguous FP32 state and int32 indices");
  for (const auto* tensor : {&q, &k, &v, &a, &b, &a_log, &dt_bias, &state, &indices})
    if (!tensor->is_cuda() || tensor->device() != q.device())
      throw std::invalid_argument("FlashInfer GDN decode requires tensors on one CUDA device");
  if (reinterpret_cast<std::uintptr_t>(state.data_ptr()) % 32)
    throw std::invalid_argument("FlashInfer GDN decode requires aligned mutable state");
  const auto prepare = [](const at::Tensor& tensor) {
    if (!tensor.is_contiguous() || reinterpret_cast<std::uintptr_t>(tensor.data_ptr()) % 32)
      return tensor.clone(at::MemoryFormat::Contiguous);
    return tensor;
  };
  const auto query = prepare(q), key = prepare(k), value = prepare(v);
  const auto gate_a = prepare(a), gate_b = prepare(b);
  const auto log = prepare(a_log), bias = prepare(dt_bias), slots = prepare(indices);
  std::ostringstream entry;
  entry << R"({"recipe":"flashinfer_gdn_decode","parameters":{"B":)" << B
        << R"(,"H":)" << H << R"(,"HV":)" << HV << R"(,"K":)" << K << R"(,"V":)" << V
        << R"(,"state_pool":)" << (state_pool ? "true" : "false") << "}}";
  auto& module = modules_[entry.str()];
  if (!module.function) {
    module.function = kernels_.cute_dsl_function("flashinfer_gdn_decode", entry.str(), "gdn_decode");
    module.cu_seqlens = at::zeros({B + 1}, indices.options());
    module.scatter_indices = at::zeros({B}, indices.options());
  }
  // SM90 uses an indexed gather/scatter (a -1 slot wraps to the last row);
  // SM100+ uses the kernel's pool-indexed padding semantics.
  const auto long_slots = slots.to(at::kLong);
  auto working_state = state_pool ? state : state.index({long_slots}).contiguous();
  auto kernel_state = state_pool ? working_state : working_state.view({-1,V,K});
  const auto kernel_slots = state_pool ? slots : module.scatter_indices;
  auto output = at::empty({B,1,HV,V}, v.options());
  tvm_ffi_call(module.function, q.device(), kernel_state, log, gate_a, bias,
      query, key, value, gate_b, output, kernel_slots, kernel_slots, module.cu_seqlens,
      static_cast<void*>(c10::cuda::getCurrentCUDAStream(q.get_device()).stream()));
  if (!state_pool) state.index_put_({long_slots}, working_state);
  return output;
}

at::Tensor FlashInferGDNKernel::target_verify(
    const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
    const at::Tensor& a, const at::Tensor& b, const at::Tensor& a_log,
    const at::Tensor& dt_bias, const at::Tensor& state,
    const at::Tensor& indices, const at::Tensor& intermediate,
    bool disable_state_update) const {
  if (q.dim() != 4 || v.dim() != 4 || state.dim() != 4 || intermediate.dim() != 5)
    throw std::invalid_argument("FlashInfer GDN MTP requires Q/K/V [B,T,H,D] and intermediate [B,steps,HV,V,K]");
  const auto B = q.size(0), T = q.size(1), H = q.size(2), K = q.size(3);
  const auto HV = v.size(2), V = v.size(3), steps = intermediate.size(1);
  if (B < 1 || T < 2 || H < 1 || HV < 1 || HV % H || K < 128 || V < 128 ||
      k.sizes() != q.sizes() || v.size(0) != B || v.size(1) != T ||
      a.sizes() != at::IntArrayRef({B,T,HV}) || b.sizes() != a.sizes() ||
      a_log.sizes() != at::IntArrayRef({HV}) || dt_bias.sizes() != a_log.sizes() ||
      indices.sizes() != at::IntArrayRef({B}) ||
      state.sizes() != at::IntArrayRef({state.size(0),HV,V,K}) ||
      intermediate.sizes() != at::IntArrayRef({intermediate.size(0),steps,HV,V,K}) ||
      intermediate.size(0) < B || steps < T)
    throw std::invalid_argument("invalid FlashInfer GDN MTP shape or cache_steps");
  for (const auto* tensor : {&q, &k, &v, &a, &b, &dt_bias})
    if (tensor->scalar_type() != at::kBFloat16)
      throw std::invalid_argument("FlashInfer GDN MTP recipe requires BF16 inputs");
  if (state.scalar_type() != at::kFloat || intermediate.scalar_type() != at::kFloat ||
      a_log.scalar_type() != at::kFloat || indices.scalar_type() != at::kInt ||
      !state.is_contiguous() || !intermediate.is_contiguous())
    throw std::invalid_argument("FlashInfer GDN MTP requires contiguous FP32 state and int32 indices");
  for (const auto* tensor : {&q, &k, &v, &a, &b, &a_log, &dt_bias, &state, &indices, &intermediate})
    if (!tensor->is_cuda() || tensor->device() != q.device())
      throw std::invalid_argument("FlashInfer GDN MTP requires tensors on one CUDA device");
  for (const auto* tensor : {&state, &intermediate})
    if (reinterpret_cast<std::uintptr_t>(tensor->data_ptr()) % 32)
      throw std::invalid_argument("FlashInfer GDN MTP requires aligned mutable state");
  // The sidecar specializes contiguous strides: non-contiguous inputs and
  // contiguous views with unaligned offsets are copied.
  const auto prepare = [](const at::Tensor& tensor) {
    if (!tensor.is_contiguous() ||
        reinterpret_cast<std::uintptr_t>(tensor.data_ptr()) % 32)
      return tensor.clone(at::MemoryFormat::Contiguous);
    return tensor;
  };
  const auto query = prepare(q), key = prepare(k), value = prepare(v);
  const auto gate_a = prepare(a), gate_b = prepare(b);
  const auto log = prepare(a_log), bias = prepare(dt_bias), slots = prepare(indices);
  std::ostringstream entry;
  entry << R"({"recipe":"flashinfer_gdn_mtp","parameters":{"B":)" << B
        << R"(,"T":)" << T << R"(,"H":)" << H << R"(,"HV":)" << HV
        << R"(,"K":)" << K << R"(,"V":)" << V << R"(,"cache_steps":)" << steps
        << R"(,"disable_state_update":)" << (disable_state_update ? "true" : "false") << "}}";
  auto [it, inserted] = modules_.try_emplace(entry.str());
  auto& module = it->second;
  if (!module.function) {
    module.function = kernels_.cute_dsl_function("flashinfer_gdn_mtp", entry.str(), "gdn_mtp");
    module.cu_seqlens = at::zeros({B + 1}, indices.options());
    module.scatter_indices = at::zeros({B, T}, indices.options());
  }
  // The public wrapper zero-initializes padding rows (negative state indices).
  auto output = at::zeros({B,T,HV,V}, v.options());
  auto flat_state = state.view({-1,V,K});
  auto flat_intermediate = intermediate.view({-1,V,K});
  tvm_ffi_call(module.function, q.device(), flat_state, flat_intermediate,
      log, gate_a, bias, query, key, value, gate_b, output, slots, slots,
      module.cu_seqlens, module.scatter_indices, value, key, log, log, true,
      static_cast<void*>(c10::cuda::getCurrentCUDAStream(q.get_device()).stream()));
  return output;
}

at::Tensor FlashInferGDNKernel::target_verify(
    const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
    const at::Tensor& a, const at::Tensor& b, const at::Tensor& a_log,
    const at::Tensor& dt_bias, const at::Tensor& state,
    const at::Tensor& intermediate, const GatedDeltaBatch& batch, bool stable_rows) const {
  if (batch.retrieve_parent_token.defined())
    throw std::invalid_argument("FlashInfer GDN verify requires a linear chain; tree verification requires Triton");
  const auto count = batch.num_sequences, width = batch.draft_tokens;
  if (!batch.target_verify || count <= 0 || width < 2 ||
      q.dim() != 4 || v.dim() != 4 || q.size(0) != 1 ||
      q.size(1) != count * width || v.size(0) != 1 || v.size(1) != q.size(1) ||
      intermediate.dim() != 5 ||
      batch.cache_indices.sizes() != at::IntArrayRef({count}) ||
      (stable_rows && (!batch.intermediate_indices.defined() ||
       batch.intermediate_indices.dim() != 1 || batch.intermediate_indices.size(0) > count)))
    throw std::invalid_argument("invalid packed FlashInfer GDN verify metadata");
  // FlashInfer writes positional rows. Pool row ownership is independent of
  // persistent-state slots, and a padded graph bucket can exceed pool rows.
  // Seed owned rows to preserve unwritten padding and steps beyond the draft
  // width, then scatter them back.
  const bool needs_scratch = stable_rows || intermediate.size(0) < count;
  const auto owned = stable_rows ? batch.intermediate_indices.size(0)
                                 : std::min(count, intermediate.size(0));
  const auto rows = stable_rows
      ? batch.intermediate_indices.to(intermediate.device(), at::kLong) : at::Tensor();
  at::Tensor scratch;
  if (needs_scratch) {
    auto shape = intermediate.sizes().vec();
    shape[0] = count;
    // Per-stream verify-buffer storage remains stable across graph warmup,
    // capture and replay.
    std::ostringstream key;
    key << intermediate.device() << ':' << intermediate.scalar_type() << ':'
        << c10::cuda::getCurrentCUDAStream(intermediate.get_device()).stream();
    for (const auto dim : shape) key << ':' << dim;
    auto& buffer = verify_buffers_[key.str()];
    if (!buffer.defined()) buffer = at::empty(shape, intermediate.options());
    scratch = buffer;
    scratch.narrow(0, 0, owned).copy_(stable_rows ? intermediate.index_select(0, rows)
                                                : intermediate.narrow(0, 0, owned));
  } else scratch = intermediate.narrow(0, 0, count);
  auto output = target_verify(
      q.reshape({count, width, q.size(2), q.size(3)}),
      k.reshape({count, width, k.size(2), k.size(3)}),
      v.reshape({count, width, v.size(2), v.size(3)}),
      a.reshape({count, width, v.size(2)}), b.reshape({count, width, v.size(2)}),
      a_log, dt_bias, state, batch.cache_indices, scratch, true);
  if (stable_rows) {
    auto destination = intermediate;
    destination.index_copy_(0, rows, scratch.narrow(0, 0, owned));
  } else if (needs_scratch) intermediate.narrow(0, 0, owned).copy_(scratch.narrow(0, 0, owned));
  return output.reshape({1, count * width, v.size(2), v.size(3)});
}
}  // namespace qvac_grid
