#include "qvac_grid/speculative/dflash_info_v2.h"
#include "qvac_grid/utils/confidential_compute.h"
#include "qvac_grid/mem_cache/hybrid_prefix_cache.h"
#include "qvac_grid/scheduler/scheduler.h"
#include <ATen/cuda/CUDAEvent.h>
#include <c10/cuda/CUDAGuard.h>
#include <algorithm>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace qvac_grid {

DFlashDraftInputV2 make_draft_input_v2(const at::Tensor& bonus, const at::Tensor& lengths) {
  const auto bs = lengths.numel();
  const auto options = bonus.options();
  DFlashDraftInputV2 result;
  result.topk_p = at::empty({bs, 0}, options.dtype(at::kFloat));
  result.topk_index = at::empty({bs, 0}, options.dtype(at::kLong));
  result.bonus_tokens = bonus.to(at::kLong);
  result.new_seq_lens = lengths.to(at::kLong);
  result.hidden_states = at::empty({bs, 0}, options.dtype(at::kHalf));
  return result;
}
namespace {
at::Tensor select(const at::Tensor& t, const at::Tensor& indices) {
  return t.index({indices});
}
std::int64_t grown_capacity(const at::Tensor& t, std::int64_t bs) {
  const auto current = t.defined() ? t.numel() : 0;
  if (current > std::numeric_limits<std::int64_t>::max() / 2)
    throw std::overflow_error("DFLASH prepare buffer capacity overflow");
  return std::max({bs, std::int64_t{32}, current * 2});
}
}  // namespace

DFlashDraftInputV2 DFlashDraftInputV2::create_idle_input(at::Device device) {
  DFlashDraftInputV2 out;
  const auto options = at::TensorOptions().device(device);
  out.topk_p = at::empty({0, 0}, options.dtype(at::kFloat));
  out.topk_index = at::empty({0, 0}, options.dtype(at::kLong));
  out.bonus_tokens = at::empty({0}, options.dtype(at::kLong));
  out.new_seq_lens = at::empty({0}, options.dtype(at::kLong));
  out.hidden_states = at::empty({0, 0}, options.dtype(at::kHalf));
  return out;
}

SpecDecodePreparedLengths DFlashDraftInputV2::prepare_for_decode(
    ScheduleBatch& batch, const SpecDecodePreparation& in) {
  // An idle batch returns early, leaving all metadata and services untouched.
  if (batch.reqs.empty()) return {};
  TORCH_CHECK(in.rows.size() == batch.reqs.size() && in.top_ks.size() == in.rows.size(),
      "DFLASH decode preparation row counts differ");
  TORCH_CHECK(in.publish_locations, "DFLASH decode preparation requires request-table publication");
  for (auto* row : in.rows) TORCH_CHECK(row, "DFLASH decode preparation has a null cache row");
  if (in.plan_stream)
    TORCH_CHECK(in.device.is_cuda() && in.plan_stream->device_index() == in.device.index(),
        "DFLASH plan stream must belong to the batch device");
  in.cache.maybe_evict_swa_for_decode(in.rows, in.swa_seqlens);
  std::vector<std::int64_t> allocated, committed;
  for (const auto* row : in.rows) {
    allocated.push_back(static_cast<std::int64_t>(row->kv.size()));
    committed.push_back(row->kv_committed_len);
  }
  SpecDecodePreparedLengths lengths;
  const auto previous_next = nxt_kv_lens_cpu;
  const auto previous_sum = nxt_kv_lens_sum;
  at::cuda::CUDAEvent caller_ready, plan_ready;
  std::optional<c10::cuda::CUDAStream> caller;
  if (in.plan_stream) {
    caller = c10::cuda::getCurrentCUDAStream(in.device.index());
    caller_ready.record(*caller);
    caller_ready.block(*in.plan_stream);
  }
  {
    std::optional<c10::cuda::CUDAStreamGuard> guard;
    if (in.plan_stream) guard.emplace(*in.plan_stream);
    lengths = prepare_allocation_lengths(allocated, committed, in.top_ks,
        in.block_size, in.cache.page_size(), in.row_capacity, in.headroom_pages,
        in.hisparse, in.tokens_fit, in.device);
    // The standalone staging API publishes next bounds. This method publishes
    // them only after allocation/table writes succeed.
    nxt_kv_lens_cpu = previous_next;
    nxt_kv_lens_sum = previous_sum;
    const auto* next = lengths.nxt_kv_lens_cpu.const_data_ptr<std::int32_t>();
    in.cache.alloc_for_spec_decode(in.rows, allocated,
        std::vector<std::int64_t>(next, next + in.rows.size()));
    in.publish_locations();
    if (in.plan_stream) plan_ready.record(*in.plan_stream);
  }
  if (caller) plan_ready.block(*caller);
  for (auto* row : in.rows) ++row->decode_batch_idx;
  batch.seq_lens = std::move(committed);
  batch.seq_lens_sum = lengths.committed_seq_lens_sum;
  nxt_kv_lens_cpu = lengths.nxt_kv_lens_cpu;
  nxt_kv_lens_sum = lengths.nxt_kv_lens_sum;
  return lengths;
}

void DFlashDraftInputV2::ensure_prepare_length_buffers(std::int64_t bs, at::Device device) {
  if (bs < 0) throw std::invalid_argument("DFLASH negative batch size");
  if (!prepare_batch_seq_lens_cpu_buf.defined() || prepare_batch_seq_lens_cpu_buf.numel() < bs) {
    const auto capacity = grown_capacity(prepare_batch_seq_lens_cpu_buf, bs);
    prepare_batch_seq_lens_cpu_buf = at::empty({capacity}, at::TensorOptions().dtype(at::kLong).device(at::kCPU));
    const auto options = at::TensorOptions().dtype(at::kInt).device(at::kCPU).pinned_memory(is_pin_memory_available(device));
    prepare_cur_kv_lens_cpu_buf = at::empty({capacity}, options);
    prepare_nxt_kv_lens_cpu_buf = at::empty({capacity}, options);
  }
  if (!prepare_cur_kv_lens_gpu_buf.defined() || prepare_cur_kv_lens_gpu_buf.numel() < bs ||
      prepare_cur_kv_lens_gpu_buf.device() != device) {
    const auto capacity = grown_capacity(prepare_cur_kv_lens_gpu_buf, bs);
    const auto options = at::TensorOptions().dtype(at::kInt).device(device);
    prepare_cur_kv_lens_gpu_buf = at::empty({capacity}, options);
    prepare_nxt_kv_lens_gpu_buf = at::empty({capacity}, options);
  }
}

SpecDecodePreparedLengths DFlashDraftInputV2::prepare_length_metadata(
    std::span<const std::int64_t> committed, std::span<const std::int64_t> cur,
    std::span<const std::int64_t> nxt, std::span<const std::int64_t> top_ks, at::Device device) {
  const auto bs = static_cast<std::int64_t>(committed.size());
  if (cur.size() != committed.size() || nxt.size() != committed.size() || top_ks.size() != committed.size())
    throw std::invalid_argument("DFLASH prepare metadata row counts differ");
  // Exit before touching state for an idle batch.
  if (!bs) return {};
  ensure_prepare_length_buffers(bs, device);
  SpecDecodePreparedLengths out;
  out.batch_seq_lens_cpu = prepare_batch_seq_lens_cpu_buf.narrow(0, 0, bs);
  out.cur_kv_lens_cpu = prepare_cur_kv_lens_cpu_buf.narrow(0, 0, bs);
  out.nxt_kv_lens_cpu = prepare_nxt_kv_lens_cpu_buf.narrow(0, 0, bs);
  for (std::int64_t i = 0; i < bs; ++i) {
    out.batch_seq_lens_cpu.data_ptr<std::int64_t>()[i] = committed[i];
    out.cur_kv_lens_cpu.data_ptr<std::int32_t>()[i] = static_cast<std::int32_t>(cur[i]);
    out.nxt_kv_lens_cpu.data_ptr<std::int32_t>()[i] = static_cast<std::int32_t>(nxt[i]);
  }
  out.committed_seq_lens_sum = std::accumulate(committed.begin(), committed.end(), std::int64_t{0});
  out.nxt_kv_lens_sum = std::accumulate(nxt.begin(), nxt.end(), std::int64_t{0});
  max_top_k = std::max(*std::max_element(top_ks.begin(), top_ks.end()), std::int64_t{1});
  uniform_top_k_value = std::all_of(top_ks.begin(), top_ks.end(), [&](auto k) {return k == top_ks.front();})
      ? std::optional(top_ks.front()) : std::nullopt;
  out.cur_kv_lens = prepare_cur_kv_lens_gpu_buf.narrow(0, 0, bs);
  out.nxt_kv_lens = prepare_nxt_kv_lens_gpu_buf.narrow(0, 0, bs);
  out.cur_kv_lens.copy_(out.cur_kv_lens_cpu, true);
  out.nxt_kv_lens.copy_(out.nxt_kv_lens_cpu, true);
  nxt_kv_lens_cpu = out.nxt_kv_lens_cpu;
  nxt_kv_lens_sum = out.nxt_kv_lens_sum;
  return out;
}

SpecDecodePreparedLengths DFlashDraftInputV2::prepare_allocation_lengths(
    std::span<const std::int64_t> allocated,
    std::span<const std::int64_t> committed,
    std::span<const std::int64_t> top_ks, std::int64_t block_size,
    std::int64_t page_size, std::int64_t row_capacity,
    std::int64_t configured_headroom_pages, bool hisparse,
    const std::function<bool(std::int64_t)>& tokens_fit, at::Device device) {
  // Do not inspect block configuration or mutate buffers for an idle row set.
  if (committed.empty()) return {};
  ensure_prepare_length_buffers(static_cast<std::int64_t>(committed.size()), device);
  if (block_size <= 0)
    throw std::invalid_argument("DFLASH invalid speculative_num_draft_tokens=" +
                                std::to_string(block_size) + ".");
  if (block_size > std::numeric_limits<std::int64_t>::max() / 2)
    throw std::overflow_error("DFLASH decode reservation overflow");
  const auto reserve = 2 * block_size;
  auto plan = page_aligned_decode_alloc_lens(allocated, committed, reserve, page_size);
  add_spec_decode_headroom_pages(plan, committed, reserve, page_size, row_capacity,
      spec_decode_headroom_pages(configured_headroom_pages, hisparse), tokens_fit);
  auto result = prepare_length_metadata(committed, plan.cur_kv_lens,
                                        plan.nxt_kv_lens, top_ks, device);
  result.num_needed_tokens = plan.num_needed_tokens;
  return result;
}

void DFlashDraftInputV2::filter_batch(std::span<const std::int64_t> indices) {
  const auto device = bonus_tokens.device();
  auto host = at::empty({static_cast<std::int64_t>(indices.size())},
      at::TensorOptions().dtype(at::kLong).pinned_memory(
          is_pin_memory_available(device)));
  std::copy(indices.begin(), indices.end(), host.data_ptr<std::int64_t>());
  filter_batch(host.to(device, at::kLong, true), indices);
}

void DFlashDraftInputV2::merge_batch(const SpecInput& other) {
  const auto* draft = dynamic_cast<const DFlashDraftInputV2*>(&other);
  TORCH_CHECK(draft, "DFLASH merge requires DFlashDraftInputV2 state");
  merge_batch(*draft);
}

void DFlashDraftInputV2::filter_batch(const at::Tensor& indices,
    std::optional<std::span<const std::int64_t>> indices_cpu) {
  if (nxt_kv_lens_cpu.defined()) {
    const auto cpu = indices_cpu
        ? at::tensor(std::vector<std::int64_t>(indices_cpu->begin(), indices_cpu->end()), at::kLong)
        : indices.cpu();
    nxt_kv_lens_cpu = select(nxt_kv_lens_cpu, cpu);
    nxt_kv_lens_sum = nxt_kv_lens_cpu.sum().item<std::int64_t>();
  }
  if (future_indices.defined()) {
    future_indices = select(future_indices, indices);
    return;
  }
  topk_p = select(topk_p, indices);
  topk_index = select(topk_index, indices);
  bonus_tokens = select(bonus_tokens, indices);
  new_seq_lens = select(new_seq_lens, indices);
  hidden_states = select(hidden_states, indices);
}

void DFlashDraftInputV2::merge_batch(const DFlashDraftInputV2& other) {
  if (nxt_kv_lens_cpu.defined()) {
    TORCH_CHECK(other.nxt_kv_lens_cpu.defined(), "DFLASH merge requires next KV lengths on both inputs");
    nxt_kv_lens_cpu = at::cat({nxt_kv_lens_cpu, other.nxt_kv_lens_cpu});
    nxt_kv_lens_sum = nxt_kv_lens_cpu.sum().item<std::int64_t>();
  } else if (other.nxt_kv_lens_cpu.defined()) {
    nxt_kv_lens_cpu = other.nxt_kv_lens_cpu;
    nxt_kv_lens_sum = other.nxt_kv_lens_sum;
  }
  if (future_indices.defined()) {
    TORCH_CHECK(other.future_indices.defined(), "DFLASH merge requires future indices on both inputs");
    future_indices = at::cat({future_indices, other.future_indices});
    return;
  }
  topk_p = at::cat({topk_p, other.topk_p}, 0);
  topk_index = at::cat({topk_index, other.topk_index}, 0);
  bonus_tokens = at::cat({bonus_tokens, other.bonus_tokens}, 0);
  new_seq_lens = at::cat({new_seq_lens, other.new_seq_lens}, 0);
  hidden_states = at::cat({hidden_states, other.hidden_states}, 0);
}
}  // namespace qvac_grid
