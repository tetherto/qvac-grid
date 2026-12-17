#include "qvac_grid/kernels/flash_attention_ops.h"

#include <c10/cuda/CUDAGuard.h>

#include <algorithm>
#include <stdexcept>
#include <utility>
#include <vector>

namespace qvac_grid {
namespace {
c10::OperatorHandle fa3_operator(const char* name) {
  // The sgl_fa3 dispatcher library registers these operators.
  const std::string qualified = std::string("sgl_fa3::") + name;
  if (auto op = c10::Dispatcher::singleton().findSchema({qualified, ""})) return *op;
  throw std::invalid_argument("FA3 library does not register " + qualified +
                              " (the sgl_fa3 dispatcher library)");
}
}  // namespace

const KernelArtifactRecord& resolve_fa3_artifact(const KernelManifest& manifest, KernelSelection selection) {
  const KernelArtifactRecord* found = nullptr;
  selection.dtype = "any";
  selection.forward_mode = "any";
  for (const auto& record : manifest.artifacts()) {
    const auto has = [&](const std::string& name) {
      return std::find(record.entrypoints.begin(), record.entrypoints.end(), name) != record.entrypoints.end();
    };
    if (record.abi_kind != "c10_dispatcher" ||
        !(has("sgl_fa3::fwd") && has("sgl_fa3::get_scheduler_metadata"))) continue;
    if (record.architecture != selection.architecture || record.sm_target != selection.sm_target ||
        !record.supports_tensor_parallel_size(selection.tensor_parallel_size)) continue;
    selection.operation = record.operation;
    selection.selectors = {{"library", record.selectors.at("library")}, {"abi_family", "c10_dispatcher"}};
    const auto& exact = manifest.resolve_exact(selection);
    if (found && found != &exact) throw std::invalid_argument("FA3 package declares ambiguous dispatcher libraries");
    found = &exact;
  }
  if (!found)
    throw std::invalid_argument(
        "FA3 package is missing matching sgl_fa3::fwd/get_scheduler_metadata dispatcher exports");
  return *found;
}

FlashAttentionOps::FlashAttentionOps(std::string flash_ops_path)
    : FlashAttentionOps(std::make_unique<AotLibrary>(std::move(flash_ops_path))) {}

FlashAttentionOps::FlashAttentionOps(std::unique_ptr<AotLibrary> library)
    : flash_ops_(std::move(library)),
      forward_(fa3_operator("fwd")),
      scheduler_(fa3_operator("get_scheduler_metadata")) {}

at::Tensor FlashAttentionOps::varlen(
    const at::Tensor& query,
    const at::Tensor& key,
    const at::Tensor& value,
    const at::Tensor& cu_seqlens_query,
    const at::Tensor& cu_seqlens_key,
    std::int64_t max_query_length,
    std::int64_t max_key_length,
    double softmax_scale,
    const at::Tensor& seqused_key, bool causal) const {
  c10::cuda::CUDAGuard device_guard(query.device());
  auto output_shape = query.sizes().vec();
  output_shape.back() = value.size(-1);
  at::Tensor output = value.size(-1) == query.size(-1)
      ? at::empty_like(query) : at::empty(output_shape, query.options());
  std::vector<c10::IValue> stack;
  stack.reserve(37);
  stack.emplace_back(query);
  stack.emplace_back(key);
  stack.emplace_back(value);
  stack.emplace_back();  // k_new
  stack.emplace_back();  // v_new
  stack.emplace_back();  // q_v
  stack.emplace_back(output);
  stack.emplace_back(cu_seqlens_query);
  stack.emplace_back(cu_seqlens_key);
  stack.emplace_back();  // cu_seqlens_k_new
  stack.emplace_back();  // seqused_q
  if (seqused_key.defined())
    stack.emplace_back(seqused_key);
  else
    stack.emplace_back();
  stack.emplace_back(max_query_length);
  stack.emplace_back(max_key_length);
  stack.emplace_back();  // page_table
  stack.emplace_back();  // kv_batch_idx
  stack.emplace_back();  // leftpad_k
  stack.emplace_back();  // rotary_cos
  stack.emplace_back();  // rotary_sin
  stack.emplace_back();  // seqlens_rotary
  stack.emplace_back();  // q_descale
  stack.emplace_back();  // k_descale
  stack.emplace_back();  // v_descale
  stack.emplace_back(softmax_scale);
  stack.emplace_back(causal);
  stack.emplace_back(std::int64_t{-1});
  stack.emplace_back(std::int64_t{-1});
  stack.emplace_back(std::int64_t{0});  // attention_chunk
  stack.emplace_back(0.0);             // softcap
  stack.emplace_back(true);            // is_rotary_interleaved
  stack.emplace_back();                // scheduler_metadata
  stack.emplace_back(std::int64_t{1}); // num_splits
  stack.emplace_back();                // pack_gqa
  stack.emplace_back(std::int64_t{0}); // sm_margin
  stack.emplace_back();                // sinks
  stack.emplace_back();                // sparse_mask_fine
  stack.emplace_back(false);           // only_qv
  forward_.callBoxed(&stack);
  return stack.at(0).toTensor();
}

at::Tensor FlashAttentionOps::paged(const at::Tensor& q,
    const at::Tensor& k, const at::Tensor& v, const at::Tensor& pages,
    const at::Tensor& lengths, const at::Tensor& cu_q, const at::Tensor& cu_new,
    std::int64_t max_q, double scale, bool causal, std::int64_t left,
    std::int64_t right, double softcap, std::int64_t splits,
    const at::Tensor& metadata, const at::Tensor& output,
    const at::Tensor& k_descale, const at::Tensor& v_descale) const {
  c10::cuda::CUDAGuard guard(q.device());
  const c10::IValue none;
  std::vector<c10::IValue> stack = {
      q, k, v, none, none, none,
      output.defined() ? c10::IValue(output) : none, cu_q, none,
      cu_new.defined() ? c10::IValue(cu_new) : none, none, lengths,
      max_q, none, pages, none, none, none, none, none, none,
      k_descale.defined() ? c10::IValue(k_descale) : none,
      v_descale.defined() ? c10::IValue(v_descale) : none,
      scale, causal, left, right, std::int64_t{0}, softcap, true,
      metadata.defined() ? c10::IValue(metadata) : none, splits, none,
      std::int64_t{0}, none, none, false};
  forward_.callBoxed(&stack);
  return stack.at(0).toTensor();
}

at::Tensor FlashAttentionOps::scheduler_metadata(std::int64_t bs,
    std::int64_t max_k, std::int64_t heads, std::int64_t kv_heads,
    std::int64_t dim, at::ScalarType dtype, const at::Tensor& lengths,
    const at::Tensor& cu_q, std::int64_t page_size, bool softcap,
    std::int64_t splits) const {
  c10::cuda::CUDAGuard guard(lengths.device());
  const c10::IValue none;
  std::vector<c10::IValue> stack = {bs, std::int64_t{1}, max_k, heads,
      kv_heads, dim, dim, dtype, lengths, cu_q, none, none, none, none,
      page_size, std::int64_t{0}, true, std::int64_t{-1}, std::int64_t{-1},
      std::int64_t{0}, softcap, splits, none, std::int64_t{0}};
  scheduler_.callBoxed(&stack);
  return stack.at(0).toTensor();
}

at::Tensor FlashAttentionOps::mla_nope(const at::Tensor& qv,
    const at::Tensor& latent, const at::Tensor& table, const at::Tensor& lengths,
    const at::Tensor& cu_q, const at::Tensor& cu_k, double scale, double cap,
    std::int64_t splits) const {
  const c10::cuda::CUDAGuard guard(qv.device());
  const c10::IValue none;
  // Placeholders are materialized before calling the dispatcher: fwd's first
  // three arguments are non-optional Tensors even though only_qv ignores Q/K
  // values. The absent-Q/K fallback width is 64.
  auto k_shape = latent.sizes().vec(); k_shape.back() = 64;
  auto q_shape = qv.sizes().vec(); q_shape.back() = 64;
  auto k_placeholder = at::empty(k_shape, latent.options());
  auto q_placeholder = at::empty(q_shape, qv.options());
  std::vector<c10::IValue> stack = {
      q_placeholder, k_placeholder, latent, none, none, qv, none, cu_q, none, cu_k,
      none, lengths, std::int64_t{1}, none, table, none, none, none,
      none, none, none, none, none, scale, true, std::int64_t{-1},
      std::int64_t{-1}, std::int64_t{0}, cap, true, none, splits, none,
      std::int64_t{0}, none, none, true};
  forward_.callBoxed(&stack);
  return stack.at(0).toTensor();
}

}  // namespace qvac_grid
