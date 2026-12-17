#include "qvac_grid/layers/attention/dsa_kpool_plan.h"
#include "qvac_grid/utils/confidential_compute.h"
#include "qvac_grid/mem_cache/dsa_kv_pool.h"
#include "qvac_grid/kernels/package_kernels.h"
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

#include <numeric>
#include <limits>
#include <set>
#include <stdexcept>

namespace qvac_grid {
namespace {
constexpr const char* kOptions = "{'debug': False, 'instrumentation_mode': ''}";
const std::string kModule = "sglang.srt.layers.attention.dsa.kpool_fp8_index.";
CUstream stream(const at::Tensor& t) {
  return reinterpret_cast<CUstream>(c10::cuda::getCurrentCUDAStream(t.get_device()).stream());
}
at::Tensor upload(const std::vector<std::int64_t>& values, at::ScalarType dtype, at::Device device) {
  // Each integer dtype is packed into one pinned host allocation.
  auto host = at::empty({static_cast<std::int64_t>(values.size())},
      at::TensorOptions().dtype(dtype).pinned_memory(is_pin_memory_available(device)));
  if (dtype == at::kLong)
    std::copy(values.begin(), values.end(), host.mutable_data_ptr<std::int64_t>());
  else {
    auto* p = host.mutable_data_ptr<std::int32_t>();
    for (std::size_t i = 0; i < values.size(); ++i) {
      if (values[i] < 0 || values[i] > std::numeric_limits<std::int32_t>::max())
        throw std::invalid_argument("DSA device plan exceeds the int32 metadata range");
      p[i] = static_cast<std::int32_t>(values[i]);
    }
  }
  return host.to(device, dtype, true);
}
void vector(const at::Tensor& t, const at::Tensor& ref, std::int64_t n, at::ScalarType dtype) {
  if (!t.defined() || t.device() != ref.device() || t.scalar_type() != dtype ||
      t.dim() != 1 || t.numel() != n || !t.is_contiguous())
    throw std::invalid_argument("DSA compression plan requires contiguous device vectors with the kernel dtypes and row counts");
}
void compression_inputs(const DSATokenToKVPool& pool, const PackageKernels& kernels,
    std::int64_t id, const at::Tensor& key, const at::Tensor& score, const at::Tensor& ape) {
  const auto& d = pool.descriptor();
  const auto& buf = pool.get_index_k_with_scale_buffer(id);
  if (!d.index_kpool_compress || !buf.is_cuda() || !buf.size(0) ||
      kernels.device_index() != buf.get_device() || !kernels.runtime_compile_enabled())
    throw std::invalid_argument("DSA compression requires an owned CUDA index cache and compile-sidecar package");
  if (!key.defined() || !score.defined() || !ape.defined() ||
      key.device() != buf.device() || score.device() != buf.device() || ape.device() != buf.device() ||
      key.scalar_type() != at::kBFloat16 || score.scalar_type() != at::kBFloat16 || ape.scalar_type() != at::kFloat ||
      key.dim() != 2 || key.size(1) != d.index_head_dim || key.sizes() != score.sizes() ||
      ape.sizes() != at::IntArrayRef({d.index_kpool, d.index_head_dim}))
    throw std::invalid_argument("DSA compression requires BF16 [tokens,128] keys/scores and FP32 [pool_size,128] APE");
}
}

KPoolWritePlan make_kpool_write_plan(std::int64_t bs, std::int64_t width,
    std::int64_t kpool, at::Device device, bool extend) {
  if (bs <= 0 || width <= 0 || kpool <= 1 || 64 % kpool ||
      width > std::numeric_limits<std::int32_t>::max() / bs)
    throw std::invalid_argument("DSA speculative plan requires positive batch/width and pooling factor dividing 64");
  const auto o = at::TensorOptions().device(device);
  KPoolWritePlan p;
  p.num_draft_tokens = width;
  p.req = at::zeros({bs}, o.dtype(at::kLong));
  p.write_start = at::zeros({bs}, o.dtype(at::kInt));
  p.tail_logical_start = at::zeros_like(p.write_start);
  p.write_loc = at::zeros({bs, (width + kpool - 1) / kpool}, o.dtype(at::kLong));
  p.pool_seqlens_per_q = at::zeros({bs * width}, o.dtype(at::kInt));
  p.seqlens_per_q = at::zeros_like(p.pool_seqlens_per_q);
  if (extend) p.effective_n_per_batch = at::zeros_like(p.write_start);
  return p;
}

void update_kpool_write_plan(const PackageKernels& kernels, KPoolWritePlan& p,
    const at::Tensor& start, const at::Tensor& req, const at::Tensor& pages,
    std::int64_t kpool, const at::Tensor& effective) {
  const auto bs = p.req.numel(), width = p.num_draft_tokens;
  if (bs <= 0 || width <= 0 || kpool <= 1 || 64 % kpool || !start.is_cuda() ||
      kernels.device_index() != start.get_device() || !kernels.runtime_compile_enabled())
    throw std::invalid_argument("DSA speculative plan update requires an initialized CUDA plan");
  vector(start, start, bs, at::kInt); vector(req, start, bs, at::kLong);
  vector(p.req, start, bs, at::kLong);
  for (const auto* t : {&p.write_start, &p.tail_logical_start}) vector(*t, start, bs, at::kInt);
  for (const auto* t : {&p.pool_seqlens_per_q, &p.seqlens_per_q}) vector(*t, start, bs * width, at::kInt);
  if (pages.device() != start.device() || pages.scalar_type() != at::kInt ||
      pages.dim() != 2 || pages.size(0) != bs * width || pages.size(1) <= 0 || !pages.is_contiguous() ||
      p.write_loc.device() != start.device() || p.write_loc.scalar_type() != at::kLong ||
      p.write_loc.sizes() != at::IntArrayRef({bs, (width + kpool - 1) / kpool}) || !p.write_loc.is_contiguous() ||
      effective.defined() != p.effective_n_per_batch.defined())
    throw std::invalid_argument("DSA speculative plan requires repeated physical pages and matching accepted counts");
  if (effective.defined()) {
    vector(effective, start, bs, at::kInt);
    vector(p.effective_n_per_batch, start, bs, at::kInt);
    p.effective_n_per_batch.copy_(effective);
  }
  const c10::cuda::CUDAGuard guard(start.device());
  TritonLaunchArgs args;
  args.pointer(start).pointer(req).pointer(pages).pointer(p.req).pointer(p.write_start)
      .pointer(p.tail_logical_start).pointer(p.write_loc).pointer(p.pool_seqlens_per_q)
      .pointer(p.seqlens_per_q).integer(pages.stride(0)).integer(pages.size(1)).integer(p.write_loc.stride(0))
      .constexpr_int(kpool).constexpr_int(width).constexpr_int(64)
      .constexpr_int(p.write_loc.size(1)).constexpr_bool(true);
  kernels.launch_triton(kModule + "_update_kpool_write_plan_kernel", args, kOptions,
      {static_cast<std::uint32_t>(bs), 1, 1}, stream(start));
}

void DSATokenToKVPool::compress_index_speculative(const PackageKernels& kernels,
    std::int64_t id, const at::Tensor& key, const at::Tensor& score,
    const at::Tensor& ape, const KPoolWritePlan& p, const at::Tensor& loc, bool round_scale) {
  compression_inputs(*this, kernels, id, key, score, ape);
  const auto& d = descriptor();
  const auto bs = p.req.numel(), width = p.num_draft_tokens;
  if (width <= 0 || d.tail_extra_slots != width || key.size(0) != bs * width)
    throw std::invalid_argument("DSA speculative tail capacity must equal draft width and cover every candidate");
  vector(p.req, key, bs, at::kLong); vector(p.write_start, key, bs, at::kInt);
  vector(p.tail_logical_start, key, bs, at::kInt); vector(loc, key, bs * width, at::kLong);
  if (p.effective_n_per_batch.defined()) vector(p.effective_n_per_batch, key, bs, at::kInt);
  if (p.write_loc.device() != key.device() || p.write_loc.scalar_type() != at::kLong ||
      p.write_loc.sizes() != at::IntArrayRef({bs, (width + d.index_kpool - 1) / d.index_kpool}) ||
      !p.write_loc.is_contiguous())
    throw std::invalid_argument("DSA speculative compression requires candidate pool destinations");
  if (!bs) return;
  const c10::cuda::CUDAGuard guard(key.device());
  const auto& buf = get_index_k_with_scale_buffer(id);
  const auto& tk = compress_tail_k(id); const auto& ts = compress_tail_score(id);
  auto k = key.contiguous(), s = score.contiguous(), a = ape.contiguous();
  TritonLaunchArgs args;
  args.pointer(k).pointer(s).pointer(tk).pointer(ts).pointer(a).pointer(p.req).pointer(p.write_start)
      .pointer(p.tail_logical_start).pointer(p.write_loc).pointer(loc)
      .pointer(p.effective_n_per_batch.defined() ? p.effective_n_per_batch : p.write_start)
      .pointer(buf.view(at::kFloat8_e4m3fn)).pointer(buf.view(at::kFloat))
      .integer(k.stride(0)).integer(s.stride(0)).integer(tk.stride(0)).integer(tk.stride(1))
      .integer(a.stride(0)).integer(p.write_loc.stride(0))
      .constexpr_int(width).constexpr_int(d.index_kpool).constexpr_int(tk.size(1))
      .constexpr_int(d.index_head_dim).constexpr_int(128).constexpr_int(d.index_page_size())
      .constexpr_int(buf.size(1)).constexpr_int(d.index_page_size() * d.index_head_dim)
      .constexpr_int(0).constexpr_bool(round_scale).constexpr_bool(p.effective_n_per_batch.defined())
      .constexpr_int(p.write_loc.size(1));
  kernels.launch_triton(kModule + "_kpool_write_tail_and_maybe_compress_kernel", args, kOptions,
      {static_cast<std::uint32_t>(bs), 1, 1}, stream(key));
}

void warmup_kpool_extend_plan(const PackageKernels& kernels, std::int64_t max_requests,
    std::int64_t max_context_length, std::int64_t index_page_size, std::int64_t kpool) {
  for (const auto& signature : kpool_ragged_layout_warmup_signatures(
           max_requests, max_context_length, index_page_size, kpool))
    kernels.prepare_triton(kModule + "_kpool_build_ragged_layout_kernel", signature + kOptions);
}

TritonLaunchArgs kpool_tail_updates_args(const at::Tensor& k, const at::Tensor& s,
    const at::Tensor& tk, const at::Tensor& ts, const at::Tensor& tail_req,
    const at::Tensor& dst_start, const at::Tensor& chunk_src, const at::Tensor& n_write,
    std::int64_t kpool, std::int64_t head_dim) {
  TritonLaunchArgs args;
  args.pointer(k).pointer(s).pointer(tk).pointer(ts).pointer(tail_req)
      .pointer(dst_start).pointer(chunk_src).pointer(n_write)
      .integer(k.stride(0)).integer(tk.stride(0)).integer(tk.stride(1))
      .constexpr_int(kpool).constexpr_int(tk.size(1)).constexpr_int(head_dim).constexpr_int(128);
  return args;
}

std::vector<std::string> kpool_tail_updates_warmup_keys(const at::Tensor& tail_k,
    const at::Tensor& tail_score, std::int64_t max_requests, std::int64_t kpool,
    std::int64_t head_dim) {
  if (max_requests <= 0) return {};
  const auto rows = triton_key_tensor(at::kBFloat16, {1, head_dim});
  // make_kpool_extend_plan's packed uploads place, for n pool rows and nt
  // tail rows (one per request), tail_dst_logical_start at int32 element 2n,
  // tail_chunk_src at int64 element 4n + nt and tail_n_write at int32
  // element 2n + nt of 16-byte aligned allocations: the alignment classes
  // repeat with n and nt modulo 4.
  const auto i32 = [](std::int64_t element) {
    return triton_key_tensor(at::kInt, {1}, element % 4 == 0);
  };
  const auto i64 = [](std::int64_t element) {
    return triton_key_tensor(at::kLong, {1}, element % 2 == 0);
  };
  std::set<std::string> keys;
  for (std::int64_t n = 0; n < 4; ++n)
    for (std::int64_t nt = 1; nt <= std::min<std::int64_t>(max_requests, 4); ++nt)
      keys.insert(kpool_tail_updates_args(rows, rows, tail_k, tail_score, i64(4 * n), i32(2 * n),
          i64(4 * n + nt), i32(2 * n + nt), kpool, head_dim).key(kOptions));
  return {keys.begin(), keys.end()};
}

void warmup_kpool_tail_updates(const PackageKernels& kernels, const DSATokenToKVPool& pool,
    std::int64_t max_requests) {
  const auto& d = pool.descriptor();
  if (!d.index_kpool_compress || d.layer_ids.empty()) return;
  for (const auto& key : kpool_tail_updates_warmup_keys(pool.compress_tail_k(d.layer_ids.front()),
           pool.compress_tail_score(d.layer_ids.front()), max_requests, d.index_kpool,
           d.index_head_dim))
    kernels.prepare_triton(kModule + "_scatter_kpool_tail_updates_kernel", key);
}

KPoolExtendPlan make_kpool_extend_plan(const PackageKernels& kernels, const KPoolCpuPlan& cpu,
    const at::Tensor& pages, const at::Tensor& expanded, std::int64_t kpool, std::int64_t index_page) {
  const auto n = static_cast<std::int64_t>(cpu.pool_req.size());
  const auto nt = static_cast<std::int64_t>(cpu.tail_req.size());
  const auto nr = static_cast<std::int64_t>(cpu.ragged_q_len.size());
  if (!pages.is_cuda() || pages.scalar_type() != at::kInt || pages.dim() != 2 || !pages.is_contiguous() ||
      !expanded.defined() || expanded.device() != pages.device() || expanded.scalar_type() != at::kInt ||
      expanded.dim() != 1 || !expanded.is_contiguous() || pages.size(0) != nr ||
      kernels.device_index() != pages.get_device() || !kernels.runtime_compile_enabled() ||
      index_page != 64 || kpool <= 1 || 64 % kpool ||
      cpu.pool_pool_id.size() != n || cpu.pool_chunk_src.size() != n || cpu.pool_batch_idx.size() != n ||
      cpu.pool_n_from_tail.size() != n || cpu.pool_tail_logical_base.size() != n ||
      cpu.tail_chunk_src.size() != nt || cpu.tail_dst_logical_start.size() != nt || cpu.tail_n_write.size() != nt ||
      cpu.ragged_pool_pages.size() != nr || cpu.cu_pages_excl.size() != nr || cpu.cu_q_len_excl.size() != nr ||
      std::accumulate(cpu.ragged_q_len.begin(), cpu.ragged_q_len.end(), std::int64_t{0}) != expanded.numel())
    throw std::invalid_argument("DSA device extend plan requires the complete host plan, contiguous CUDA physical pages and expanded int32 lengths");
  for (std::int64_t i = 0; i < n; ++i) {
    if (cpu.pool_batch_idx[i] < 0 || cpu.pool_batch_idx[i] >= nr || cpu.pool_pool_id[i] < 0 ||
        (cpu.pool_pool_id[i] / index_page) * kpool >= pages.size(1) ||
        cpu.pool_n_from_tail[i] < 0 || cpu.pool_n_from_tail[i] >= kpool ||
        cpu.pool_chunk_src[i] < 0 || cpu.pool_chunk_src[i] > expanded.numel() - kpool + cpu.pool_n_from_tail[i])
      throw std::invalid_argument("DSA device plan pool row exceeds its page table or query chunk");
  }
  for (std::int64_t i = 0; i < nt; ++i) {
    if (cpu.tail_n_write[i] <= 0 || cpu.tail_n_write[i] >= kpool || cpu.tail_chunk_src[i] < 0 ||
        cpu.tail_chunk_src[i] > expanded.numel() - cpu.tail_n_write[i])
      throw std::invalid_argument("DSA device plan tail row exceeds its query chunk");
  }
  const c10::cuda::CUDAGuard guard(pages.device());
  KPoolExtendPlan p;
  std::vector<std::int64_t> i64, i32;
  for (const auto* v : {&cpu.pool_req, &cpu.pool_pool_id, &cpu.pool_chunk_src, &cpu.pool_batch_idx,
                        &cpu.tail_req, &cpu.tail_chunk_src}) i64.insert(i64.end(), v->begin(), v->end());
  for (const auto* v : {&cpu.pool_n_from_tail, &cpu.pool_tail_logical_base, &cpu.tail_dst_logical_start,
                        &cpu.tail_n_write, &cpu.ragged_pool_pages, &cpu.ragged_q_len,
                        &cpu.cu_pages_excl, &cpu.cu_q_len_excl}) i32.insert(i32.end(), v->begin(), v->end());
  auto packed64 = upload(i64, at::kLong, pages.device());
  auto packed32 = upload(i32, at::kInt, pages.device());
  std::int64_t c = 0;
  auto take64 = [&](std::int64_t count) { auto t = packed64.narrow(0, c, count); c += count; return t; };
  p.req = take64(n); p.pool_id = take64(n); p.chunk_src = take64(n);
  auto batch_idx = take64(n);
  p.tail_req = take64(nt); p.tail_chunk_src = take64(nt);
  c = 0;
  auto take32 = [&](std::int64_t count) { auto t = packed32.narrow(0, c, count); c += count; return t; };
  p.n_from_tail = take32(n); p.tail_logical_base = take32(n);
  p.tail_dst_logical_start = take32(nt); p.tail_n_write = take32(nt);
  auto pool_pages = take32(nr), q_len = take32(nr), cu_pages = take32(nr), cu_q = take32(nr);
  if (n) {
    auto token_page_row = at::floor_divide(p.pool_id, index_page) * kpool;
    auto packed_page = at::floor_divide(pages.index({batch_idx, token_page_row}).to(at::kLong), kpool);
    p.write_loc = packed_page * index_page + at::remainder(p.pool_id, index_page);
  } else p.write_loc = at::empty({0}, pages.options().dtype(at::kLong));
  p.pooled_seq_lens_expanded = at::floor_divide(expanded, kpool);
  p.ragged_total_k_rows = cpu.total_pool_pages * index_page;
  p.ragged_concat_page_table = at::empty({cpu.total_pool_pages}, pages.options());
  p.ragged_q_ks = at::empty_like(expanded); p.ragged_q_ke = at::empty_like(expanded);
  if (nr) {
    TritonLaunchArgs args;
    args.pointer(pages).pointer(cu_pages).pointer(pool_pages).pointer(cu_q).pointer(q_len)
        .pointer(p.pooled_seq_lens_expanded).pointer(p.ragged_concat_page_table)
        .pointer(p.ragged_q_ks).pointer(p.ragged_q_ke).integer(pages.size(1))
        .constexpr_int(index_page).constexpr_int(kpool).constexpr_int(128).constexpr_int(128);
    kernels.launch_triton(kModule + "_kpool_build_ragged_layout_kernel", args, kOptions,
        {static_cast<std::uint32_t>(nr), 1, 1}, stream(pages));
  }
  return p;
}

void DSATokenToKVPool::gather_index_prefix(const PackageKernels& kernels, std::int64_t id,
    const at::Tensor& pages, at::Tensor key, at::Tensor scale) const {
  const auto& d = descriptor();
  const auto& buf = get_index_k_with_scale_buffer(id);
  if (!buf.is_cuda() || kernels.device_index() != buf.get_device() ||
      !kernels.runtime_compile_enabled() || !buf.size(0) ||
      pages.device() != buf.device() || pages.scalar_type() != at::kInt ||
      pages.dim() != 1 || !pages.is_contiguous() || key.device() != buf.device() ||
      key.scalar_type() != at::kByte || key.dim() != 2 || key.size(1) != d.index_head_dim ||
      !key.is_contiguous() || scale.device() != buf.device() || scale.scalar_type() != at::kFloat ||
      scale.dim() != 1 || !scale.is_contiguous() || scale.numel() != key.size(0) ||
      key.size(0) > pages.numel() * d.index_page_size())
    throw std::invalid_argument("DSA pooled gather requires owned CUDA cache, int32 pages and contiguous byte keys/FP32 scales");
  if (!key.size(0)) return;
  const c10::cuda::CUDAGuard guard(buf.device());
  TritonLaunchArgs args;
  args.pointer(buf).pointer(buf.view(at::kFloat)).pointer(pages).pointer(key).pointer(scale)
      .constexpr_int(d.index_page_size()).constexpr_int(buf.size(1)).constexpr_int(d.index_head_dim)
      .constexpr_int(d.index_page_size() * d.index_head_dim).constexpr_int(0).constexpr_int(128);
  kernels.launch_triton(kModule + "_gather_index_k_scale_prefix_into_kernel", args, kOptions,
      {static_cast<std::uint32_t>(key.size(0)), 1, 1}, stream(buf));
}

void DSATokenToKVPool::compress_index_extend(const PackageKernels& kernels, std::int64_t id,
    const at::Tensor& key, const at::Tensor& score, const at::Tensor& ape,
    const KPoolExtendPlan& p, bool round_scale) {
  compression_inputs(*this, kernels, id, key, score, ape);
  const auto& d = descriptor();
  const auto& buf = get_index_k_with_scale_buffer(id);
  const auto& tk = compress_tail_k(id); const auto& ts = compress_tail_score(id);
  const auto n = p.req.numel(), nt = p.tail_req.numel();
  for (const auto* t : {&p.req, &p.chunk_src, &p.write_loc}) vector(*t, key, n, at::kLong);
  for (const auto* t : {&p.n_from_tail, &p.tail_logical_base}) vector(*t, key, n, at::kInt);
  for (const auto* t : {&p.tail_req, &p.tail_chunk_src}) vector(*t, key, nt, at::kLong);
  for (const auto* t : {&p.tail_dst_logical_start, &p.tail_n_write}) vector(*t, key, nt, at::kInt);
  const c10::cuda::CUDAGuard guard(key.device());
  auto k = key.contiguous(), s = score.contiguous(), a = ape.contiguous();
  if (n) {
    auto mask = at::empty({1}, key.options().dtype(at::kBool));
    TritonLaunchArgs args;
    args.pointer(buf.view(at::kFloat8_e4m3fn)).pointer(buf.view(at::kFloat))
        .pointer(k).pointer(s).pointer(tk).pointer(ts).pointer(p.req).pointer(p.n_from_tail)
        .pointer(p.chunk_src).pointer(p.tail_logical_base).pointer(a).pointer(p.write_loc).pointer(mask)
        .integer(k.stride(0)).integer(tk.stride(0)).integer(tk.stride(1)).integer(a.stride(0))
        .constexpr_int(buf.size(1)).constexpr_int(d.index_kpool).constexpr_int(tk.size(1))
        .constexpr_int(d.index_head_dim).constexpr_int(d.index_page_size() * d.index_head_dim)
        .constexpr_int(0).constexpr_bool(round_scale).constexpr_bool(false)
        .constexpr_int(128).constexpr_int(d.index_page_size());
    kernels.launch_triton(kModule + "_kpool_assemble_softmax_rotate_write_cache_kernel", args, kOptions,
        {static_cast<std::uint32_t>(n), 1, 1}, stream(key));
  }
  // Read old tails to assemble complete groups before scattering new tails.
  if (nt) {
    TritonLaunchArgs args = kpool_tail_updates_args(k, s, tk, ts, p.tail_req,
        p.tail_dst_logical_start, p.tail_chunk_src, p.tail_n_write, d.index_kpool, d.index_head_dim);
    kernels.launch_triton(kModule + "_scatter_kpool_tail_updates_kernel", args, kOptions,
        {static_cast<std::uint32_t>(nt), static_cast<std::uint32_t>(d.index_kpool), 1}, stream(key));
  }
}

void DSATokenToKVPool::compress_index_decode(const PackageKernels& kernels, std::int64_t id,
    const at::Tensor& key, const at::Tensor& score, const at::Tensor& ape,
    const at::Tensor& tables, const at::Tensor& req, const at::Tensor& pos,
    const at::Tensor& seq, const at::Tensor& loc, bool round_scale) {
  compression_inputs(*this, kernels, id, key, score, ape);
  const auto n = key.size(0);
  vector(req, key, n, at::kLong); vector(pos, key, n, at::kLong);
  vector(seq, key, n, at::kInt); vector(loc, key, n, at::kLong);
  if (tables.device() != key.device() || tables.scalar_type() != at::kInt || tables.dim() != 2 ||
      tables.size(0) != n || !tables.is_contiguous())
    throw std::invalid_argument("DSA compression decode requires contiguous physical int32 block tables");
  if (!n) return;
  const c10::cuda::CUDAGuard guard(key.device());
  const auto& d = descriptor(); const auto& buf = get_index_k_with_scale_buffer(id);
  const auto& tk = compress_tail_k(id); const auto& ts = compress_tail_score(id);
  auto k = key.contiguous(), s = score.contiguous(), a = ape.contiguous();
  TritonLaunchArgs args;
  args.pointer(buf.view(at::kFloat8_e4m3fn)).pointer(buf.view(at::kFloat)).pointer(tk).pointer(ts)
      .pointer(k).pointer(s).pointer(a).pointer(tables).pointer(req).pointer(pos).pointer(seq).pointer(loc)
      .integer(tk.stride(0)).integer(tk.stride(1)).integer(ts.stride(0)).integer(ts.stride(1))
      .integer(k.stride(0)).integer(s.stride(0)).integer(a.stride(0)).integer(tables.stride(0)).integer(tables.stride(1))
      .constexpr_int(tk.size(0)).constexpr_int(d.page_size).constexpr_int(buf.size(1))
      .constexpr_int(d.index_kpool).constexpr_int(tk.size(1)).constexpr_int(d.index_head_dim)
      .constexpr_int(tables.size(1)).constexpr_int(d.index_page_size() * d.index_head_dim).constexpr_int(0)
      .constexpr_bool(round_scale).constexpr_int(128).constexpr_int(d.index_page_size());
  kernels.launch_triton(kModule + "_kpool_decode_update_and_maybe_write_cache_kernel", args, kOptions,
      {static_cast<std::uint32_t>(n), 1, 1}, stream(key));
}
}  // namespace qvac_grid
