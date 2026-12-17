#include "qvac_grid/layers/attention/dsa_kpool_plan.h"
#include "qvac_grid/kernels/triton_specialization.h"

#include <algorithm>
#include <array>
#include <limits>
#include <set>
#include <stdexcept>

namespace qvac_grid {
std::vector<std::string> kpool_ragged_layout_warmup_signatures(
    std::int64_t max_requests, std::int64_t max_context_length,
    std::int64_t index_page_size, std::int64_t kpool) {
  if (max_requests <= 0 || max_context_length <= 0 ||
      max_context_length > std::numeric_limits<std::int32_t>::max() ||
      index_page_size != 64 || kpool <= 1 || index_page_size % kpool)
    throw std::invalid_argument("DSA layout warmup requires valid request/context limits and index pooling");
  // Triton specializes pointer alignment and integers at 16 bytes / multiples
  // of 16, plus the scalar value 1. These representatives describe ABI classes,
  // not request lengths or graph buckets. No prototype kernel is executed.
  constexpr std::int64_t alignment = 16;
  constexpr std::int64_t elements = alignment / sizeof(std::int32_t);
  alignas(alignment) std::array<std::int32_t, elements> storage{};
  auto buffer = at::from_blob(storage.data(), {elements}, at::TensorOptions().dtype(at::kInt));
  const auto max_pages = max_context_length / index_page_size +
      (max_context_length % index_page_size != 0);
  std::set<std::string> signatures;
  for (std::int64_t rows = 1; rows <= std::min<std::int64_t>(max_requests, elements); ++rows) {
    // The four ragged arrays follow two n_pool and two n_tail arrays in the
    // packed upload: their initial offset is always even.
    for (std::int64_t base = 0; base < elements; base += 2) {
      auto view = [&](std::int64_t offset) { return buffer.narrow(0, offset % elements, 1); };
      for (const auto pages : {std::int64_t{1}, std::int64_t{2}, alignment}) {
        if (pages > max_pages) continue;
        TritonLaunchArgs args;
        args.pointer(buffer).pointer(view(base + 2 * rows)).pointer(view(base))
            .pointer(view(base + 3 * rows)).pointer(view(base + rows))
            .pointer(buffer).pointer(buffer).pointer(buffer).pointer(buffer).integer(pages)
            .constexpr_int(index_page_size).constexpr_int(kpool).constexpr_int(128).constexpr_int(128);
        signatures.insert(args.signature_key());
      }
    }
  }
  return {signatures.begin(), signatures.end()};
}

KPoolCpuPlan make_kpool_cpu_plan(std::span<const std::int64_t> seq_lens,
    std::span<const std::int32_t> extend_lens, std::span<const std::int64_t> rows,
    std::int64_t kpool, std::int64_t index_page_size) {
  if (kpool <= 1 || index_page_size != 64 || index_page_size % kpool ||
      seq_lens.size() != extend_lens.size() || rows.size() != seq_lens.size())
    throw std::invalid_argument("pooled DSA plan requires equal batch vectors, factor dividing 64, physical page size 64");
  KPoolCpuPlan p;
  std::int64_t q_offset = 0;
  for (std::size_t i = 0; i < seq_lens.size(); ++i) {
    const std::int64_t q_len = extend_lens[i], seq_len = seq_lens[i];
    if (q_len <= 0 || seq_len < q_len || rows[i] < 0 ||
        q_offset > std::numeric_limits<std::int64_t>::max() - q_len)
      throw std::invalid_argument("pooled DSA plan requires positive query lengths within each sequence and valid request rows");
    const auto start = seq_len - q_len, first_slot = start % kpool, base = start / kpool;
    const auto n_pool = seq_len / kpool - base;
    const auto consumed = std::max<std::int64_t>(0, n_pool * kpool - first_slot);
    for (std::int64_t j = 0; j < n_pool; ++j) {
      p.pool_batch_idx.push_back(i); p.pool_req.push_back(rows[i]);
      p.pool_pool_id.push_back(base + j); p.pool_n_from_tail.push_back(j ? 0 : first_slot);
      p.pool_chunk_src.push_back(j ? q_offset + kpool - first_slot + (j - 1) * kpool : q_offset);
      p.pool_tail_logical_base.push_back((base + j) * kpool);
    }
    const auto tail = q_len - consumed;
    if (tail > 0) {
      p.tail_req.push_back(rows[i]); p.tail_dst_logical_start.push_back(start + consumed);
      p.tail_chunk_src.push_back(q_offset + consumed); p.tail_n_write.push_back(tail);
    }
    p.ragged_q_len.push_back(q_len);
    const auto pools = seq_len / kpool;
    const auto pages = pools / index_page_size + (pools % index_page_size != 0);
    p.ragged_pool_pages.push_back(pages); p.cu_pages_excl.push_back(p.total_pool_pages);
    p.cu_q_len_excl.push_back(q_offset);
    if (p.total_pool_pages > std::numeric_limits<std::int64_t>::max() - pages)
      throw std::overflow_error("DSA ragged page count exceeds int64");
    p.total_pool_pages += pages; q_offset += q_len;
  }
  return p;
}
}  // namespace qvac_grid
