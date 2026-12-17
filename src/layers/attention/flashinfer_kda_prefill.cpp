#include "qvac_grid/utils/word_copy.h"
#include "qvac_grid/layers/attention/flashinfer_kda_prefill.h"
#include "qvac_grid/kernels/tvm_ffi_call.h"
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime_api.h>
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace qvac_grid {
FlashInferKDAPrefill::FlashInferKDAPrefill(const PackageKernels& kernels, double lower)
    : device_(at::kCUDA, kernels.device_index()) {
  if (!std::isfinite(lower) || lower >= 0)
    throw std::invalid_argument("FlashInfer KDA prefill requires a finite negative safe-gate bound");
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&sms_, cudaDevAttrMultiProcessorCount, device_.index()));
  std::ostringstream encoded_lower;
  encoded_lower << std::setprecision(17) << lower;
  for (const bool tracking : {false, true}) {
    json::Value metadata;
    const std::string entry = "{\"recipe\":\"flashinfer_kda_prefill\",\"parameters\":{\"lower_bound\":" +
        encoded_lower.str() + ",\"checkpoints\":" + (tracking ? "true" : "false") + "}}";
    const auto fn = kernels.cute_dsl_function("flashinfer_kda_prefill", entry,
        "kda_prefill", &metadata);
    if (tracking) checkpoints_ = fn; else plain_ = fn;
    const auto integer = [&](const char* name) { return metadata.object().at(name).integer(); };
    tile_ = integer("tile"); dim_ = integer("dim");
    qk_elements_ = integer("qk_elements"); diag_elements_ = integer("diag_elements");
    chunks_per_cta_ = integer("chunks_per_cta");
    if (tile_ <= 0 || dim_ <= 0 || qk_elements_ <= 0 || diag_elements_ <= 0 || chunks_per_cta_ <= 0)
      throw std::runtime_error("invalid FlashInfer KDA launch metadata");
  }
}

at::Tensor FlashInferKDAPrefill::forward(
    const at::Tensor& query, const at::Tensor& key, const at::Tensor& value,
    const at::Tensor& raw_gate, const at::Tensor& raw_beta, const at::Tensor& al,
    const at::Tensor& dt, const at::Tensor& state, const at::Tensor& slots,
    const at::Tensor& offsets, const Checkpoints* ckpt) const {
  if (query.dim() != 4 || query.size(0) != 1 || query.size(1) <= 1 || query.size(2) <= 0 ||
      query.size(3) != dim_ || query.scalar_type() != at::kBFloat16 ||
      key.sizes() != query.sizes() || value.sizes() != query.sizes() ||
      raw_gate.dim() != 4 || raw_gate.size(0) != 1 || raw_gate.size(1) < query.size(1) ||
      raw_gate.size(2) != query.size(2) || raw_gate.size(3) != dim_ ||
      raw_beta.dim() != 3 || raw_beta.size(0) != 1 || raw_beta.size(1) < query.size(1) ||
      raw_beta.size(2) != query.size(2) || offsets.dim() != 1 || offsets.numel() < 2 ||
      (offsets.scalar_type() != at::kInt && offsets.scalar_type() != at::kLong) ||
      slots.sizes() != at::IntArrayRef({offsets.numel() - 1}) || slots.scalar_type() != at::kInt ||
      state.dim() != 4 || state.size(0) < 1 || state.size(1) != query.size(2) ||
      state.size(2) != dim_ || state.size(3) != dim_ || state.scalar_type() != at::kFloat ||
      !state.is_contiguous() || al.numel() != query.size(2) || dt.numel() != query.size(2) * dim_)
    throw std::invalid_argument("invalid FlashInfer KDA packed BF16/FP32 state-pool inputs");
  for (const auto& t : {query, key, value, raw_gate, raw_beta, al, dt, state, slots, offsets})
    if (t.device() != device_) throw std::invalid_argument("FlashInfer KDA inputs must share the package CUDA device");
  for (const auto& t : {key, value, raw_gate, raw_beta})
    if (t.scalar_type() != query.scalar_type()) throw std::invalid_argument("FlashInfer KDA requires BF16 activations");
  const auto tokens = query.size(1), heads = query.size(2), sequences = offsets.numel() - 1;
  const auto q = contiguous_by_words(query), k = contiguous_by_words(key), v = contiguous_by_words(value);
  const auto gate = raw_gate.narrow(1, 0, tokens).contiguous();
  const auto beta = raw_beta.narrow(1, 0, tokens).contiguous();
  const auto a_log = al.reshape({heads}).to(at::kFloat).contiguous();
  const auto dt_bias = dt.reshape({heads, dim_}).to(at::kFloat).contiguous();
  const auto cu = offsets.to(at::kLong).contiguous(), indices = slots.contiguous();
  const auto ints = query.options().dtype(at::kInt);
  const bool decomp = sequences * heads * 2 <= sms_;
  auto order = decomp ? at::arange(sequences, ints) : at::empty({sequences}, ints);
  // Same graph-static sum(ceil(seq_len / BT)) bound as RecurrentKDAPrefillWrapper.
  const auto nonempty = std::min(tokens, sequences);
  const auto chunks = nonempty + (tokens - nonempty) / tile_;
  auto cu_chunks = decomp ? at::empty({sequences + 1}, ints) : at::zeros({1}, ints);
  const auto workspace_chunks = decomp ? chunks : 1;
  auto kd = at::empty({1, heads, workspace_chunks * tile_, dim_}, query.options());
  auto qd = at::empty_like(kd), w = at::empty_like(kd);
  auto qk = at::empty({1, heads, workspace_chunks, qk_elements_}, query.options());
  auto diag = at::empty({1, heads, workspace_chunks, diag_elements_}, query.options().dtype(at::kFloat));
  // Engine-only operands are unused and get dummy shapes.
  if (!decomp) {
    kd = kd.reshape({1, heads, tile_, dim_});
    qd = kd; w = kd;
  }
  at::Tensor snapshots;
  if (ckpt) {
    if (ckpt->every_n_tokens <= 0 || ckpt->every_n_tokens % tile_ != 0 ||
        ckpt->track_state.dim() != 4 || ckpt->track_state.size(1) != heads ||
        ckpt->track_state.size(2) != dim_ || ckpt->track_state.size(3) != dim_ ||
        ckpt->track_state.scalar_type() != at::kFloat ||
        ckpt->track_rows.dim() != 1 || ckpt->track_rows.scalar_type() != at::kLong ||
        ckpt->cu_starts.sizes() != at::IntArrayRef({sequences + 1}) ||
        ckpt->cu_starts.scalar_type() != at::kLong || ckpt->indices.dim() != 1 ||
        ckpt->indices.scalar_type() != at::kInt)
      throw std::invalid_argument("invalid FlashInfer KDA mapped checkpoint tensors");
    for (const auto& t : {ckpt->track_state, ckpt->track_rows, ckpt->cu_starts, ckpt->indices})
      if (t.device() != device_ || !t.is_contiguous())
        throw std::invalid_argument("FlashInfer KDA checkpoints must be contiguous on the package CUDA device");
    snapshots = ckpt->direct_output ? ckpt->track_state :
        at::empty({ckpt->track_rows.numel(), heads, dim_, dim_}, state.options());
  }
  auto output = at::empty_like(q);
  const auto stream = reinterpret_cast<void*>(c10::cuda::getCurrentCUDAStream(device_.index()).stream());
  const auto launch = [&](const auto& checkpoint_arg, const auto& checkpoint_starts, const auto& checkpoint_indices) {
    tvm_ffi_call(ckpt ? checkpoints_ : plain_, device_, q, k, v, gate, a_log, dt_bias, beta,
        cu, order, std::int64_t{!decomp}, indices, cu_chunks, std::int64_t{decomp},
        kd, qd, w, qk, diag, state, output, state, stream, std::int64_t{1},
        std::int64_t{sms_}, ckpt ? ckpt->every_n_tokens / tile_ : 0,
        decomp ? (chunks + chunks_per_cta_ - 1) / chunks_per_cta_ : 1,
        decomp ? chunks_per_cta_ : 1, static_cast<float>(std::pow(dim_, -.5)),
        checkpoint_arg, checkpoint_starts, checkpoint_indices);
  };
  if (ckpt) {
    launch(snapshots, ckpt->cu_starts, ckpt->indices);
    if(!ckpt->direct_output) ckpt->track_state.index_copy_(0, ckpt->track_rows, snapshots);
  } else {
    launch(nullptr, nullptr, nullptr);
  }
  return output;
}
}  // namespace qvac_grid
