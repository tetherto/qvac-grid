#include "qvac_grid/layers/moe/trtllm_moe_common.h"
#include "qvac_grid/kernels/tvm_ffi_call.h"
#include <tvm/ffi/optional.h>

#include <stdexcept>
#include <vector>

namespace qvac_grid {
at::Tensor trtllm_shuffle_row_indices(std::int64_t rows, bool gated, const at::Device& device) {
  if (rows <= 0 || rows % 32 || (gated && rows % 2))
    throw std::invalid_argument("TRT-LLM MoE row shuffle requires a positive multiple of 32 rows");
  std::vector<std::int64_t> indices(rows);
  for (std::int64_t old = 0; old < rows; ++old) {
    const auto lane = old % 32;
    const auto dst = (old / 32) * 32 + (lane % 4) * 8 + lane / 4;
    indices[dst] = gated ? old / 2 + (old % 2) * (rows / 2) : old;
  }
  return at::tensor(indices, at::TensorOptions().dtype(at::kLong)).to(device);
}

at::Tensor trtllm_bf16_block_layout(at::Tensor weight, bool gated) {
  constexpr std::int64_t kBlockBytes = 128;  // _TRTLLM_BF16_BLOCK_K
  if (weight.dim() != 3 || weight.scalar_type() != at::kBFloat16 || !weight.is_contiguous() ||
      (weight.size(2) * 2) % kBlockBytes)
    throw std::invalid_argument("TRT-LLM BF16 MoE block layout requires contiguous [E, M, K] BF16 with K % 64 == 0");
  const auto experts = weight.size(0), rows = weight.size(1), cols = weight.size(2);
  const auto permutation = trtllm_shuffle_row_indices(rows, gated, weight.device());
  const auto blocks = cols * 2 / kBlockBytes;
  for (std::int64_t e = 0; e < experts; ++e) {
    auto expert = weight.select(0, e);
    // tile.clone().view(uint8)[permute].contiguous(), then
    // view(M, K/blockK, blockK).permute(1, 0, 2).contiguous().
    auto tile = expert.view(at::kByte).index_select(0, permutation)
        .view({rows, blocks, kBlockBytes}).permute({1, 0, 2}).contiguous();
    expert.copy_(tile.view(at::kBFloat16).reshape({rows, cols}));
  }
  return weight.view({experts, blocks, rows, kBlockBytes / 2});
}

TrtllmMoEFinalize::TrtllmMoEFinalize(const PackageKernels& kernels, int64_t top_k,
    std::string_view method) : top_k_(top_k) {
  const KernelArtifactRecord* selected = nullptr;
  bool specialized = false;
  for (const auto& a : kernels.manifest().artifacts()) {
    const auto it = a.selectors.find("operation_family");
    if (it == a.selectors.end() || it->second != "moe_finalize") continue;
    specialized = true;
    if (a.selectors.at("top_k") != std::to_string(top_k)) continue;
    if (selected) throw std::runtime_error("ambiguous specialized MoE finalize top-k");
    selected = &a;
  }
  if (specialized) {
    if (!selected) throw std::invalid_argument(std::string(method) +
        ": missing specialized MoE finalize top-k=" + std::to_string(top_k));
    for (const auto& dtype : {"fp32_t", "bf16_t"})
      for (const auto vec : {8, 4, 2})
        for (const auto shared : {"false", "true"})
          for (const auto pdl : {"false", "true"}) {
            const auto name = std::string(dtype) + "_" + std::to_string(vec) + "_" + shared + "_" + pdl;
            functions_[name] = kernels.tvm_function(selected->operation, name);
          }
    return;
  }
  const std::string finalize = kernels.has_module("moe_finalize_fuse_shared")
      ? "moe_finalize_fuse_shared" : "sgl_kernel_jit_moe_finalize_fuse_shared";
  if (!kernels.has_module(finalize))
    throw std::invalid_argument(std::string(method) +
        ": kernel package lacks moe_finalize_fuse_shared (deferred finalize); "
        "rebuild the package from kernels/specs");
  legacy_ = kernels.tvm_function(finalize, "moe_finalize_fuse_shared");
}

at::Tensor TrtllmMoEFinalize::forward(const DeferredFinalizeOutput& deferred,
    const at::Tensor& shared) const {
  const auto& weights = deferred.expert_weights;
  if (weights.dim() != 2 || weights.size(1) != deferred.top_k ||
      deferred.top_k != top_k_ || deferred.gemm2_out.dim() != 2)
    throw std::invalid_argument("moe_finalize_fuse_shared: invalid deferred output");
  const auto tokens = weights.size(0);
  auto hidden = deferred.gemm2_out.size(1);
  if (shared.defined()) {
    if (shared.scalar_type() != at::kBFloat16 || shared.dim() != 2 || shared.size(0) != tokens ||
        shared.size(1) > hidden)
      throw std::invalid_argument("moe_finalize_fuse_shared: invalid shared output");
    hidden = shared.size(1);
  }
  auto out = at::empty({tokens, hidden}, deferred.gemm2_out.options().dtype(at::kBFloat16));
  const auto shared_contiguous = shared.defined() ? shared.contiguous() : at::Tensor{};
  if (legacy_) {
    const auto empty = shared.defined() ? shared_contiguous : at::empty({0, 0}, out.options());
    tvm_ffi_call(legacy_, out.device(), out, deferred.gemm2_out,
        deferred.expanded_idx_to_permuted_idx, weights, empty, deferred.top_k, tokens <= 8192);
  } else {
    const auto dtype = weights.scalar_type() == at::kFloat ? "fp32_t" :
        weights.scalar_type() == at::kBFloat16 ? "bf16_t" : "";
    const auto vec = hidden % 8 == 0 ? 8 : hidden % 4 == 0 ? 4 : hidden % 2 == 0 ? 2 : 0;
    const auto name = std::string(dtype) + "_" + std::to_string(vec) + "_" +
        (shared.defined() ? "true" : "false") + "_" + (tokens <= 8192 ? "true" : "false");
    const auto it = functions_.find(name);
    if (it == functions_.end()) throw std::invalid_argument("MoE finalize: unsupported weight dtype/hidden width");
    const tvm::ffi::Optional<tvm::ffi::Tensor> none;
    if (shared.defined())
      tvm_ffi_call(it->second, out.device(), out, deferred.gemm2_out,
          deferred.expanded_idx_to_permuted_idx, weights, shared_contiguous, true);
    else
      tvm_ffi_call(it->second, out.device(), out, deferred.gemm2_out,
          deferred.expanded_idx_to_permuted_idx, weights, none, true);
  }
  return out;
}
}  // namespace qvac_grid
