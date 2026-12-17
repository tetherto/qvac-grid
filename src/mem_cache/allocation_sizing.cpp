#include "qvac_grid/mem_cache/allocation_sizing.h"

namespace qvac_grid {
namespace {
std::int64_t add(std::int64_t a, std::int64_t b) {
  if (a < 0 || b < 0)
    throw std::invalid_argument("decode allocation lengths must be nonnegative");
  if (a > std::numeric_limits<std::int64_t>::max() - b)
    throw std::overflow_error("decode allocation length overflow");
  return a + b;
}
std::int64_t multiply(std::int64_t a, std::int64_t b) {
  if (a < 0 || b < 0)
    throw std::invalid_argument("decode allocation lengths must be nonnegative");
  if (b && a > std::numeric_limits<std::int64_t>::max() / b)
    throw std::overflow_error("decode allocation length overflow");
  return a * b;
}
std::int64_t round_page(std::int64_t n, std::int64_t page) {
  if (page <= 0) throw std::invalid_argument("decode allocation page size must be positive");
  // Equivalent to (n + page - 1) // page * page, without an unnecessary
  // intermediate overflow when n is already page-aligned.
  return add(n, n % page ? page - n % page : 0);
}
}  // namespace

DecodeAllocLengths page_aligned_decode_alloc_lens(
    std::span<const std::int64_t> allocated,
    std::span<const std::int64_t> committed,
    std::int64_t reserve, std::int64_t page_size) {
  if (allocated.size() != committed.size() || reserve < 0 || page_size <= 0)
    throw std::invalid_argument("invalid decode allocation metadata");
  DecodeAllocLengths out;
  out.cur_kv_lens.assign(allocated.begin(), allocated.end());
  out.nxt_kv_lens.reserve(allocated.size());
  for (std::size_t i = 0; i < allocated.size(); ++i) {
    if (allocated[i] < 0) throw std::invalid_argument("negative allocated KV length");
    const auto next = std::max(allocated[i], round_page(add(committed[i], reserve), page_size));
    out.nxt_kv_lens.push_back(next);
    out.num_needed_tokens = add(out.num_needed_tokens, next - allocated[i]);
  }
  return out;
}

std::int64_t spec_decode_headroom_pages(std::int64_t pages, bool hisparse) {
  return pages <= 0 || hisparse ? 0 : std::min(pages, std::int64_t{8});
}

void add_spec_decode_headroom_pages(DecodeAllocLengths& plan,
    std::span<const std::int64_t> committed, std::int64_t reserve,
    std::int64_t page_size, std::int64_t row_capacity, std::int64_t pages,
    const std::function<bool(std::int64_t)>& tokens_fit) {
  if (!plan.num_needed_tokens || page_size == 1 || pages == 0) return;
  if (plan.nxt_kv_lens.size() != committed.size() || reserve < 0 ||
      page_size <= 0 || row_capacity < 0 || pages < 0)
    throw std::invalid_argument("invalid speculative headroom metadata");
  const auto row_cap = row_capacity / page_size * page_size;
  auto lengths = plan.nxt_kv_lens;
  std::int64_t extra = 0;
  for (std::size_t i = 0; i < committed.size(); ++i) {
    const auto target = std::min(row_cap,
        add(round_page(add(committed[i], reserve), page_size), multiply(pages, page_size)));
    if (target > lengths[i]) {
      extra = add(extra, target - lengths[i]);
      lengths[i] = target;
    }
  }
  if (!extra) return;
  const auto demand = add(add(plan.num_needed_tokens,
      multiply(static_cast<std::int64_t>(lengths.size()), page_size)), multiply(4, extra));
  if (!tokens_fit(demand)) return;
  plan.num_needed_tokens = add(plan.num_needed_tokens, extra);
  plan.nxt_kv_lens = std::move(lengths);
}
}  // namespace qvac_grid
