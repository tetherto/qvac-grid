#include "qvac_grid/layers/attention/triton_paged_attention.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

#include <algorithm>
#include <stdexcept>

namespace qvac_grid {
namespace {
std::int64_t power2(std::int64_t v) {
  std::int64_t n = 1;
  while (n < v) n *= 2;
  return n;
}
CUstream stream(const at::Device& d) {
  return reinterpret_cast<CUstream>(
      c10::cuda::getCurrentCUDAStream(d.index()).stream());
}
std::string options(std::int64_t warps, std::int64_t stages) {
  return "{'num_warps': " + std::to_string(warps) +
         ", 'num_stages': " + std::to_string(stages) +
         ", 'debug': False, 'instrumentation_mode': ''}";
}
constexpr auto extend_kernel =
    "sglang.kernels.ops.attention.extend_attention._fwd_kernel";
constexpr auto decode_grouped =
    "sglang.kernels.ops.attention.decode_attention._fwd_grouped_kernel_stage1";
constexpr auto decode_normal =
    "sglang.kernels.ops.attention.decode_attention._fwd_kernel_stage1";
constexpr auto reduce_kernel =
    "sglang.kernels.ops.attention.decode_attention._fwd_kernel_stage2";
}  // namespace
TritonPagedAttention::TritonPagedAttention(const PackageKernels& kernels,
                                           std::int64_t heads,
                                           std::int64_t kv_heads,
                                           std::int64_t dim)
    : kernels_(kernels),
      device_(at::kCUDA, kernels.device_index()),
      heads_(heads),
      kv_heads_(kv_heads),
      dim_(dim) {
  const auto& root = kernels.data("tuning").object();
  const auto found = root.find("triton_attention");
  if (found == root.end())
    throw std::runtime_error("package lacks Triton attention launch geometry");
  const auto& geometry = found->second.object();
  const auto entry = geometry.find(std::to_string(dim));
  if (entry == geometry.end())
    throw std::runtime_error("package lacks Triton attention head dimension " +
                             std::to_string(dim));
  const auto& config = entry->second.object();
  block_m_ = config.at("block_m").integer();
  block_n_ = config.at("block_n").integer();
  warps_ = config.at("num_warps").integer();
  max_splits_ = config.at("max_kv_splits").integer();
  if (heads <= 0 || kv_heads <= 0 || heads % kv_heads || dim <= 0 ||
      block_m_ <= 0 || block_n_ <= 0 || warps_ <= 0 || max_splits_ <= 0)
    throw std::invalid_argument("invalid Triton attention geometry");
}
void TritonPagedAttention::plan(const at::Tensor& qo_host,
                                const at::Tensor& kv_host, bool decode) {
  const c10::cuda::CUDAGuard guard(device_);
  qo_host_ = qo_host.contiguous();
  kv_host_ = kv_host.contiguous();
  decode_ = decode;
  batch_ = qo_host_.numel() - 1;
  max_extend_ = 0;
  const auto* q = qo_host_.data_ptr<std::int32_t>();
  for (std::int64_t i = 0; i < batch_; ++i)
    max_extend_ = std::max<std::int64_t>(max_extend_, q[i + 1] - q[i]);
  if (!decode) {
    const auto* kv = kv_host_.data_ptr<std::int32_t>();
    std::vector<std::int32_t> lengths;
    std::int64_t total = 0;
    for (std::int64_t i = 0; i < batch_; ++i) {
      const auto length = kv[i + 1] - kv[i] - (q[i + 1] - q[i]);
      if (length < 0)
        throw std::invalid_argument("Triton attention KV shorter than query");
      lengths.push_back(length);
      total += length;
    }
    auto lens = at::tensor(lengths, at::kInt).pin_memory().to(device_, true);
    prefix_indptr_ = at::cat({at::zeros({1}, lens.options()), lens.cumsum(0, at::kInt)});
    auto starts = kv_host_.narrow(0, 0, batch_).pin_memory().to(device_, true);
    // output_size is already known on the host: repeat_interleave must not
    // synchronize to discover the flattened length.
    auto shifts = starts - prefix_indptr_.narrow(0, 0, batch_);
    prefix_take_ = at::arange(total, lens.options().dtype(at::kLong)) +
        at::repeat_interleave(shifts, lens, 0, total);
    return;
  }
  const auto f = at::TensorOptions().device(device_).dtype(at::kFloat);
  if (!partial_.defined() || partial_.size(0) < batch_) {
    partial_ = at::empty({batch_, heads_, max_splits_, dim_}, f);
    lse_ = at::empty({batch_, heads_, max_splits_}, f);
    splits_ = at::empty({batch_}, f.dtype(at::kInt));
  }
  // triton_backend decode metadata: uneven_batch = zeros((1,), int32), which
  // get_num_kv_splits_triton sets when the batch's lengths differ. The decode
  // kernels take it with ROTATE_BATCH (HIP only) off.
  if (!uneven_batch_.defined())
    uneven_batch_ = at::zeros({1}, f.dtype(at::kInt));
  const auto lens =
      (kv_host_.narrow(0, 1, batch_) - kv_host_.narrow(0, 0, batch_))
          .to(device_);
  // The driver attribute, not LibTorch's cudaDeviceProp (whose layout follows
  // LibTorch's CUDA build, not the headers this file is compiled with).
  int sm_count = 0;
  if (cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, device_.index()) !=
          cudaSuccess ||
      sm_count <= 0)
    throw std::runtime_error("could not query the multiprocessor count");
  TritonLaunchArgs args;
  args.pointer(splits_)
      .pointer(lens)
      .integer(batch_)
      .integer(1)
      .integer(heads_)
      .integer(kv_heads_)
      .integer(max_splits_)
      .integer(sm_count)
      .constexpr_int(std::max<std::int64_t>(256, power2(batch_)))
      .pointer(uneven_batch_);  // uneven_batch_ptr
  kernels_.launch_triton("get_num_kv_splits_triton", args, options(4, 2),
                         {1, 1, 1}, stream(device_));
}
void TritonPagedAttention::copy_plan_to(TritonPagedAttention& rank) const {
  rank.plan(qo_host_, kv_host_, decode_);
}
void TritonPagedAttention::run(const at::Tensor& q, const at::Tensor& k,
                               const at::Tensor& v, const at::Tensor& kc,
                               const at::Tensor& vc, const at::Tensor& qo,
                               const at::Tensor& kv, const at::Tensor& indices,
                               at::Tensor& out, double scale, double ks,
                               double vs) const {
  if (indices.scalar_type() != at::kLong)
    throw std::invalid_argument("Triton attention requires int64 KV indices for its address arithmetic");
  const auto kc3 = kc.reshape({kc.size(0), kv_heads_, dim_});
  const auto vc3 = vc.reshape({vc.size(0), kv_heads_, dim_});
  const auto d = power2(dim_);
  if (!decode_) {
    const auto prefix_indices = indices.index_select(0, prefix_take_);
    TritonLaunchArgs a;
    a.pointer(q)
        .pointer(k)
        .pointer(v)
        .pointer(out)
        .none()
        .pointer(kc3)
        .pointer(vc3)
        .pointer(qo)
        .pointer(prefix_indptr_)
        .pointer(prefix_indices)
        .none()
        .none()
        .none()
        .none()
        .float32(scale)
        .float32(ks)
        .float32(vs)
        .integer(heads_ / kv_heads_);
    for (const auto& t : {q, k, v, out})
      a.integer(t.stride(0)).integer(t.stride(1));
    a.integer(0)
        .integer(0)
        .integer(kc3.stride(0))
        .integer(kc3.stride(1))
        .integer(vc3.stride(0))
        .integer(vc3.stride(1));
    for (int i = 0; i < 4; ++i) a.integer(0);
    a.integer(batch_)
        .constexpr_int(-1)
        .constexpr_float(0.0)
        .constexpr_int(-1)
        .constexpr_int(dim_)
        .constexpr_int(dim_)
        .constexpr_int(d)
        .constexpr_int(0)
        .constexpr_int(d)
        .constexpr_int(block_m_)
        .constexpr_int(block_n_)
        .constexpr_int(block_n_)
        .constexpr_bool(false)
        .constexpr_bool(true)
        .constexpr_bool(true)
        .constexpr_bool(false)
        .constexpr_bool(false)
        .constexpr_bool(false)
        .constexpr_bool(false)
        .constexpr_bool(false)
        .constexpr_bool(false)
        .constexpr_bool(false)
        .constexpr_bool(false)
        .constexpr_bool(false)
        .constexpr_float(1.0)
        .constexpr_bool(false)
        .constexpr_int(1)
        .constexpr_bool(false)
        .constexpr_none()
        .none()
        .integer(0)
        .integer(0)
        .integer(0);
    kernels_.launch_triton(
        extend_kernel, a, options(warps_, 1),
        {static_cast<std::uint32_t>(batch_), static_cast<std::uint32_t>(heads_),
         static_cast<std::uint32_t>((max_extend_ + block_m_ - 1) / block_m_)},
        stream(device_));
    return;
  }
  TritonLaunchArgs a;
  a.pointer(q)
      .pointer(kc3)
      .pointer(vc3)
      .float32(scale * ks)
      .pointer(kv)
      .pointer(indices)
      .pointer(partial_)
      .pointer(lse_)
      .pointer(splits_)
      .integer(q.stride(0))
      .integer(q.stride(1))
      .integer(kc3.stride(0))
      .integer(kc3.stride(1))
      .integer(vc3.stride(0))
      .integer(vc3.stride(1));
  for (int i = 0; i < 4; ++i) a.integer(0);
  a.integer(partial_.stride(0))
      .integer(partial_.stride(1))
      .integer(partial_.stride(2))
      .constexpr_int(heads_ / kv_heads_);
  const bool grouped = heads_ != kv_heads_;
  if (grouped) {
    a.constexpr_int(heads_)
        .constexpr_int(d)
        .constexpr_int(0)
        .constexpr_int(d)
        .constexpr_int(32)
        .constexpr_int(16)
        .constexpr_int(32)
        .constexpr_float(0)
        .constexpr_int(-1)
        .constexpr_int(dim_)
        .constexpr_int(dim_)
        .constexpr_bool(false)
        .constexpr_bool(false)
        .constexpr_bool(false)
        .constexpr_int(1)
        .constexpr_none()
        .none()
        .integer(0)
        .integer(0)
        .integer(0)
        .integer(0)
        .constexpr_bool(false)
        .pointer(uneven_batch_)   // uneven_batch
        .constexpr_bool(false);   // ROTATE_BATCH (HIP only)
  } else {
    a.constexpr_int(d)
        .constexpr_int(d)
        .constexpr_int(64)
        .constexpr_int(32)
        .constexpr_float(0)
        .constexpr_int(dim_)
        .constexpr_int(dim_)
        .constexpr_int(-1)
        .constexpr_int(1)
        .constexpr_none()
        .none()
        .integer(0)
        .integer(0)
        .integer(0)
        .pointer(uneven_batch_)   // uneven_batch
        .constexpr_bool(false);   // ROTATE_BATCH (HIP only)
  }
  const auto tiles =
      grouped ? (heads_ + std::min<std::int64_t>(16, heads_ / kv_heads_) - 1) /
                    std::min<std::int64_t>(16, heads_ / kv_heads_)
              : heads_;
  kernels_.launch_triton(
      grouped ? decode_grouped : decode_normal, a, options(4, 2),
      {static_cast<std::uint32_t>(batch_), static_cast<std::uint32_t>(tiles),
       static_cast<std::uint32_t>(max_splits_)},
      stream(device_));
  TritonLaunchArgs b;
  b.pointer(partial_)
      .pointer(lse_)
      .pointer(out)
      .float32(vs)
      .pointer(kv)
      .pointer(splits_)
      .none()
      .integer(partial_.stride(0))
      .integer(partial_.stride(1))
      .integer(partial_.stride(2))
      .integer(out.stride(0))
      .integer(out.stride(1))
      .constexpr_int(max_splits_)
      .constexpr_int(32)
      .constexpr_int(d)
      .constexpr_int(dim_)
      .constexpr_bool(false)
      .constexpr_bool(false)
      .constexpr_int(0);
  kernels_.launch_triton(reduce_kernel, b, options(4, 2),
                         {static_cast<std::uint32_t>(batch_),
                          static_cast<std::uint32_t>(heads_), 1},
                         stream(device_));
}
}  // namespace qvac_grid
