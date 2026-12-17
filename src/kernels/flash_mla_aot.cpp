#include "qvac_grid/kernels/flash_mla_aot.h"
#include "qvac_grid/kernels/boxed_operator.h"

#include <c10/cuda/CUDAGuard.h>

#include <stdexcept>
#include <string>
#include <vector>

namespace qvac_grid {
namespace {

const KernelArtifactRecord& flashmla_artifact(
    const AotKernelPackage& package) {
  // One FlashMLA library per package target (flashmla_sm90, flashmla_sm103).
  const std::string operation = "flashmla_" + package.manifest().target();
  const KernelArtifactRecord* result = nullptr;
  for (const auto& artifact : package.manifest().artifacts()) {
    if (artifact.abi_kind != "c10_dispatcher" ||
        artifact.operation != operation)
      continue;
    if (result != nullptr)
      throw std::runtime_error("ambiguous FlashMLA AOT artifact");
    result = &artifact;
  }
  if (result == nullptr)
    throw std::runtime_error("kernel package is missing FlashMLA AOT");
  return *result;
}

void optional_tensor(std::vector<c10::IValue>& stack,
                     const at::Tensor& tensor) {
  if (tensor.defined())
    stack.emplace_back(tensor);
  else
    stack.emplace_back();
}

std::vector<at::Tensor> take_tensor_list(std::vector<c10::IValue>& stack) {
  if (stack.size() != 1 || !stack.front().isList())
    throw std::runtime_error("FlashMLA returned an unexpected boxed value");
  if (stack.front().isTensorList()) return stack.front().toTensorVector();
  // Tensor?[]: every entry is defined when the statistics are requested.
  std::vector<at::Tensor> result;
  for (const c10::IValue& entry : stack.front().toListRef()) {
    if (!entry.isTensor())
      throw std::runtime_error("FlashMLA returned an undefined tensor");
    result.push_back(entry.toTensor());
  }
  return result;
}

}  // namespace

FlashMlaAot::FlashMlaAot(
    const AotKernelPackage& package, int device_index)
    : library_(package.load_c10_dispatcher(flashmla_artifact(package))),
      device_index_(device_index),
      metadata_(c10::Dispatcher::singleton().findSchemaOrThrow(
          "flash_mla_legacy::get_mla_decoding_metadata", "")),
      sparse_prefill_(c10::Dispatcher::singleton().findSchemaOrThrow(
          "flash_mla_legacy::sparse_prefill_fwd", "")),
      sparse_decode_(c10::Dispatcher::singleton().findSchemaOrThrow(
          "flash_mla_legacy::sparse_decode_fwd", "")) {
  if (device_index < 0)
    throw std::invalid_argument("FlashMLA device index must be nonnegative");
  mega_prefill_ = c10::Dispatcher::singleton().findSchema(
      {"flash_mla_legacy::fused_norm_rope_attn_rope_cast_fwd", ""});
}

std::vector<at::Tensor> FlashMlaAot::mega_prefill(
    const at::Tensor& query, const at::Tensor& kv, const at::Tensor& indices,
    double softmax_scale, std::int64_t value_head_dimension,
    const at::Tensor& attention_sink, const at::Tensor& topk_length,
    const at::Tensor& positions, const at::Tensor& cos_sin_cache,
    std::int64_t rope_dim, std::int64_t wv_groups) const {
  if (!mega_prefill_)
    throw std::runtime_error("FlashMLA library has no fused_norm_rope_attn_rope_cast_fwd");
  c10::cuda::CUDAGuard guard(device_index_);
  std::vector<c10::IValue> stack;
  stack.reserve(18);
  stack.emplace_back(query);
  stack.emplace_back(kv);
  stack.emplace_back(indices);
  stack.emplace_back(softmax_scale);
  stack.emplace_back(value_head_dimension);
  optional_tensor(stack, attention_sink);
  optional_tensor(stack, topk_length);
  stack.emplace_back(false);  // enable_q_norm: V4.1 norms q_lora before wq_b
  stack.emplace_back(0.0);    // rms_norm_eps
  stack.emplace_back(positions);
  stack.emplace_back(false);  // is_rope_neox_style
  stack.emplace_back(rope_dim);
  stack.emplace_back(cos_sin_cache);
  stack.emplace_back(wv_groups);
  stack.emplace_back(std::int64_t{32});  // num_per_channels
  stack.emplace_back(true);   // use_tma_aligned_col_major_sf
  stack.emplace_back(true);   // round_sf
  stack.emplace_back(true);   // use_packed_ue8m0
  mega_prefill_->callBoxed(&stack);
  return take_tensor_list(stack);
}

FlashMlaSparseDecodeResult FlashMlaAot::sparse_decode(
    const at::Tensor& query, const at::Tensor& kv_cache,
    const at::Tensor& indices, const at::Tensor& topk_length,
    const at::Tensor& attention_sink,
    const at::Tensor& scheduler_metadata, const at::Tensor& num_splits,
    const at::Tensor& extra_kv_cache, const at::Tensor& extra_indices,
    const at::Tensor& extra_topk_length,
    std::int64_t value_head_dimension, double softmax_scale) const {
  c10::cuda::CUDAGuard guard(device_index_);
  std::vector<c10::IValue> stack;
  stack.reserve(13);
  stack.emplace_back(query);
  stack.emplace_back(kv_cache);
  stack.emplace_back(indices);
  optional_tensor(stack, topk_length);
  optional_tensor(stack, attention_sink);
  optional_tensor(stack, scheduler_metadata);
  optional_tensor(stack, num_splits);
  optional_tensor(stack, extra_kv_cache);
  optional_tensor(stack, extra_indices);
  optional_tensor(stack, extra_topk_length);
  stack.emplace_back(value_head_dimension);
  stack.emplace_back(softmax_scale);
  // kv_format: None, as the DeepSeek-V4 backend's flash_mla_with_kvcache
  // call passes it; FlashMLA infers the format from the cache row bytes.
  stack.emplace_back(c10::IValue());
  // FlashMLA's schema adds heads_per_group=0. Boxed dispatch does not insert
  // schema defaults, so append declared defaults (P has no trailing field).
  append_boxed_defaults(sparse_decode_, stack);
  sparse_decode_.callBoxed(&stack);
  if (stack.size() != 4 || !stack[0].isTensor() || !stack[1].isTensor())
    throw std::runtime_error("FlashMLA sparse decode returned an unexpected boxed value");
  const auto take_optional = [&](std::size_t index) {
    if (stack[index].isNone()) return at::Tensor{};
    if (!stack[index].isTensor())
      throw std::runtime_error("FlashMLA sparse decode returned invalid metadata");
    return stack[index].toTensor();
  };
  return {
      .output = stack[0].toTensor(),
      .logsumexp = stack[1].toTensor(),
      .scheduler_metadata = take_optional(2),
      .num_splits = take_optional(3),
  };
}

std::vector<at::Tensor> FlashMlaAot::decoding_metadata(
    const at::Tensor& sequence_lengths, std::int64_t query_tokens_per_head,
    std::int64_t kv_heads, std::optional<std::int64_t> query_heads,
    bool fp8_kv_cache, std::optional<std::int64_t> topk) const {
  c10::cuda::CUDAGuard guard(device_index_);
  std::vector<c10::IValue> stack;
  stack.reserve(6);
  stack.emplace_back(sequence_lengths);
  stack.emplace_back(query_tokens_per_head);
  stack.emplace_back(kv_heads);
  if (query_heads)
    stack.emplace_back(*query_heads);
  else
    stack.emplace_back();
  stack.emplace_back(fp8_kv_cache);
  if (topk)
    stack.emplace_back(*topk);
  else
    stack.emplace_back();
  metadata_.callBoxed(&stack);
  return take_tensor_list(stack);
}

std::vector<at::Tensor> FlashMlaAot::sparse_prefill(
    const at::Tensor& query, const at::Tensor& kv,
    const at::Tensor& indices, double softmax_scale,
    std::int64_t value_head_dimension, const at::Tensor& attention_sink,
    const at::Tensor& topk_length, bool log2_statistics) const {
  c10::cuda::CUDAGuard guard(device_index_);
  std::vector<c10::IValue> stack;
  stack.reserve(9);
  stack.emplace_back(query);
  stack.emplace_back(kv);
  stack.emplace_back(indices);
  stack.emplace_back(softmax_scale);
  stack.emplace_back(value_head_dimension);
  optional_tensor(stack, attention_sink);
  optional_tensor(stack, topk_length);
  stack.emplace_back(log2_statistics);  // return_log2_stats
  stack.emplace_back(true);             // return_stats
  sparse_prefill_.callBoxed(&stack);
  return take_tensor_list(stack);
}

}  // namespace qvac_grid
