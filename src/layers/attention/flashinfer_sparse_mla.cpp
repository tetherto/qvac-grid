#include "qvac_grid/layers/attention/flashinfer_sparse_mla.h"
#include "qvac_grid/kernels/tvm_ffi_call.h"
#include <c10/cuda/CUDAGraphsC10Utils.h>
#include <tvm/ffi/container/tuple.h>
#include <algorithm>
#include <cmath>
#include <limits>

namespace qvac_grid {
FlashInferSparseMla::FlashInferSparseMla(const PackageKernels& kernels,
    std::int64_t heads, std::int64_t dim, std::int64_t width)
    : heads_(heads), dim_(dim), width_(width) {
  const RuntimeModuleRecord* selected = nullptr;
  for (const auto& recipe : kernels.manifest().flashinfer_modules()) {
    const auto matches = [&](const char* key, std::string_view value) {
      auto entry = recipe.selectors.find(key);
      return entry != recipe.selectors.end() && entry->second == value;
    };
    if (matches("operation", "flashinfer_mla_sparse") && matches("head_dim_ckv", std::to_string(dim)) &&
        matches("head_dim_kpe", "0") && matches("q_dtype", "bfloat16") && matches("kv_dtype", "fp8_e4m3")) {
      if (selected) throw std::invalid_argument("ambiguous FlashInfer sparse NoPE MLA recipes");
      selected = &recipe;
    }
  }
  if (!selected)
    throw std::invalid_argument("missing FlashInfer sparse NoPE MLA recipe for BF16 Q, E4M3 KV, latent dimension " +
        std::to_string(dim));
  if (heads <= 0 || heads > std::numeric_limits<int>::max() || width <= 0 ||
      width > std::numeric_limits<int>::max() / 2)
    throw std::invalid_argument("FlashInfer sparse MLA requires positive int32 head and top-k geometry");
  plan_ = kernels.tvm_function(selected->operation, "plan");
  run_ = kernels.tvm_function(selected->operation, "run");
  const auto sms = kernels.compile_device().multiprocessors;
  const auto cluster = heads > 64 ? 2 : 1;
  const auto clusters = sms / cluster;
  const auto tile = 64 * cluster;
  // FlashInfer 0.7.4 MLAPlan's fixed capacity is 16384 work items. With
  // uniform KV upper bounds, splitting adds at most one work item per
  // cluster beyond the unsplit query tiles. Chunk before invoking the C ABI.
  chunk_rows_ = std::min<std::int64_t>((16384 - clusters) / ((heads + tile - 1) / tile),
      (std::numeric_limits<int>::max() - 256) / std::max(width, heads));
  if (clusters <= 0 || chunk_rows_ <= 0)
    throw std::invalid_argument("FlashInfer sparse MLA geometry exceeds planner capacity");
  const auto bytes = at::TensorOptions().device(at::Device(at::kCUDA, kernels.device_index())).dtype(at::kByte);
  // scheduler.cuh reserves BF16 partial outputs and FP32 partial LSE.
  float_workspace_ = at::empty({2LL * clusters * tile * (dim * 2 + 4)}, bytes);
  planning_workspace_ = at::empty({8 * 1024 * 1024}, bytes);
}

FlashInferSparseMla::Schedule FlashInferSparseMla::plan_chunk(std::int64_t rows) const {
  auto qo = at::arange(rows + 1, at::TensorOptions().dtype(at::kInt));
  auto kv = qo * width_;
  auto lengths = at::full({rows}, width_, qo.options());
  auto host = at::empty(planning_workspace_.sizes(), at::TensorOptions().dtype(at::kByte).pinned_memory(true));
  using PlanResult = tvm::ffi::Tuple<tvm::ffi::Array<std::int64_t>, std::int64_t>;
  const auto device = float_workspace_.device();
  const auto result = tvm_ffi_call(plan_, device, float_workspace_, planning_workspace_, host,
      qo, kv, lengths, heads_, dim_, false).cast<PlanResult>();
  const auto info = result.get<0>();
  const auto bytes = result.get<1>();
  if (info.size() != 18 || bytes <= 0 || bytes > host.numel() || bytes % 4)
    throw std::runtime_error("incompatible FlashInfer MLAPlanInfo or staged workspace size");
  auto cpu = host.narrow(0, 0, bytes).view(at::kInt);
  // 0.7.4 planabi2 stages the schedule on the host. Only its live byte span
  // belongs to the graph bucket. The nonblocking copy retains pinned storage.
  auto workspace = cpu.to(device, at::kInt, true);
  const auto num_works = cpu.data_ptr<int>()[info[15] / 4 + info[1]];
  const auto field = [&](int index) { return workspace.narrow(0, info[index] / 4, num_works); };
  auto end = field(14);
  return {info, workspace, field(2).to(at::kLong), field(13), end.clone(), end, field(11), rows};
}

FlashInferSparseMla::Plan FlashInferSparseMla::plan(std::int64_t rows) const {
  if (rows <= 0 || c10::cuda::currentStreamCaptureStatusMayInitCtx() != c10::cuda::CaptureStatus::None)
    throw std::invalid_argument("FlashInfer sparse MLA requires positive query rows and planning outside capture");
  Plan result;
  while (rows > 0) {
    auto count = std::min(rows, chunk_rows_);
    result.push_back(plan_chunk(count));
    rows -= count;
  }
  return result;
}

void FlashInferSparseMla::update(const Plan& plan, const at::Tensor& lengths) const {
  if (lengths.device() != float_workspace_.device() || lengths.scalar_type() != at::kInt || lengths.dim() != 1)
    throw std::invalid_argument("FlashInfer sparse MLA requires device int32 row lengths");
  std::int64_t row = 0;
  for (const auto& chunk : plan) {
    // Clamp every scheduled split to the current device-side count.
    // Grid already has physical indices in fixed-stride rows. Set kv_len
    // too so the Hopper kernel bounds its last tile's speculative loads.
    auto kv_length = chunk.kv_length;
    at::index_select_out(kv_length, lengths.narrow(0, row, chunk.rows),
        0, chunk.work_rows);
    auto end = chunk.end;
    at::minimum_out(end, chunk.upper_end, chunk.kv_length);
    at::maximum_out(end, end, chunk.start);
    row += chunk.rows;
  }
  if (row != lengths.numel()) throw std::invalid_argument("FlashInfer sparse MLA plan row count mismatch");
}

at::Tensor FlashInferSparseMla::forward(const Plan& plan, const at::Tensor& q, const at::Tensor& cache,
    const at::Tensor& topk, double scale, double kv_scale) const {
  if (q.device() != float_workspace_.device() || q.dim() != 3 || q.size(1) != heads_ || q.size(2) != dim_ ||
      q.scalar_type() != at::kBFloat16 || cache.device() != q.device() ||
      cache.dim() != 3 || cache.size(1) != 1 || cache.size(2) != dim_ || !cache.is_contiguous() ||
      cache.scalar_type() != at::kFloat8_e4m3fn || topk.device() != q.device() || topk.scalar_type() != at::kInt ||
      topk.sizes() != at::IntArrayRef({q.size(0), width_}) || !topk.is_contiguous() ||
      !std::isfinite(scale) || !std::isfinite(kv_scale) || scale <= 0 || kv_scale <= 0)
    throw std::invalid_argument("FlashInfer sparse MLA requires BF16 queries, E4M3 NoPE cache, physical top-k and positive scales");
  // The MLA loader uses uint32 token/head offsets and 16-byte vector loads.
  // A narrowed head-major BMM result retains its original head stride.
  const auto vector_elements = 16 / q.element_size();
  const bool aligned = reinterpret_cast<std::uintptr_t>(q.data_ptr()) % 16 == 0 &&
      q.stride(2) == 1 && q.stride(0) % vector_elements == 0 && q.stride(1) % vector_elements == 0;
  const auto input = q.is_contiguous() ||
      (aligned && q.storage().nbytes() / q.element_size() <= std::numeric_limits<std::uint32_t>::max())
      ? q : q.contiguous();
  auto output = at::empty(q.sizes(), q.options());
  auto kpe = cache.narrow(2, 0, 0);
  // Padded request rows may contain -1 even in their scheduled prefix.
  auto safe_slots = topk.clamp_min(0);
  std::int64_t row = 0;
  for (const auto& chunk : plan) {
    auto query = input.narrow(0, row, chunk.rows);
    tvm_ffi_call(run_, q.device(), float_workspace_, chunk.workspace, chunk.info,
        query, query.narrow(2, 0, 0), cache, kpe, safe_slots.narrow(0, row, chunk.rows).view({-1}),
        output.narrow(0, row, chunk.rows), nullptr, std::int64_t{0}, heads_, std::int64_t{1},
        scale, false, kv_scale, 1.0, nullptr);
    row += chunk.rows;
  }
  if (row != q.size(0)) throw std::invalid_argument("FlashInfer sparse MLA plan/query row count mismatch");
  return output;
}
}  // namespace qvac_grid
