// CPU-only unit test for qvac_grid::SWATokenToKVPoolAllocator and its page-1
// sub-allocator qvac_grid::TokenToKVPoolAllocator. Randomized parity with
// SGLang is covered by tools/upstream_reference/swa_allocator_differential.py
// and qvac_grid_swa_token_to_kv_pool_allocator_replay; these cover what that
// trace does not: the device-mirror page accessor, the invariants native
// always checks, and rejected calls.

#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <vector>

#include "qvac_grid/mem_cache/base_token_to_kv_pool_allocator.h"
#include "qvac_grid/mem_cache/swa_token_to_kv_pool_allocator.h"
#include "qvac_grid/mem_cache/token_to_kv_pool_allocator.h"

namespace {

int g_failures = 0;

#define CHECK(cond)                                                        \
  do {                                                                     \
    if (!(cond)) {                                                         \
      std::cerr << __FILE__ << ':' << __LINE__ << ": CHECK failed: " #cond \
                << '\n';                                                   \
      ++g_failures;                                                        \
    }                                                                      \
  } while (0)

template <typename Exception, typename F>
bool throws(F&& f) {
  try {
    f();
  } catch (const Exception&) {
    return true;
  }
  return false;
}

using qvac_grid::BaseTokenToKVPoolAllocator;
using qvac_grid::SWATokenToKVPoolAllocator;
using qvac_grid::TokenToKVPoolAllocator;
using Ids = std::vector<std::int64_t>;

void test_token_allocator_order() {
  // Frees go to the tail in the order given; need_sort stages them and merges
  // sorted when an allocation runs short.
  TokenToKVPoolAllocator plain(6, false);
  CHECK(*plain.alloc(4) == (Ids{1, 2, 3, 4}));
  plain.free(Ids{3, 1});
  CHECK(Ids(plain.free_pages().begin(), plain.free_pages().end()) == (Ids{5, 6, 3, 1}));
  CHECK(!plain.alloc(5).has_value());

  TokenToKVPoolAllocator sorted(6, true);
  CHECK(*sorted.alloc(5) == (Ids{1, 2, 3, 4, 5}));
  sorted.free(Ids{4, 2});
  CHECK(sorted.release_pages() == (Ids{4, 2}));
  CHECK(sorted.available_size() == 3);
  CHECK(*sorted.alloc(2) == (Ids{2, 4}));
  CHECK(Ids(sorted.free_pages().begin(), sorted.free_pages().end()) == (Ids{6}));

  plain.free_group_begin();
  CHECK(throws<std::logic_error>([&] { plain.free_group_begin(); }));
  plain.free(Ids{2});
  CHECK(plain.available_size() == 4);
  plain.free_group_end();
  CHECK(plain.available_size() == 5);
}

void test_mapping_layout_and_mirror_pages() {
  SWATokenToKVPoolAllocator allocator(/*size=*/32, /*size_swa=*/16, /*page_size=*/4, false);
  const auto mapping = allocator.full_to_swa_index_mapping();
  CHECK(mapping.size() == 32 + 4 + 1);
  CHECK(mapping.back() == -1);
  CHECK(allocator.translate_loc_from_full_to_swa(Ids{-1}) == (Ids{-1}));
  CHECK(allocator.size() == 16);
  CHECK(allocator.size_full() == 32);
  CHECK(allocator.size_swa() == 16);
  const auto initial = allocator.take_mapping_update();
  CHECK(initial.reset && initial.pages.empty());
  CHECK(!allocator.take_mapping_update().reset);

  // Six tokens of one new row: full pages 1-2, SWA pages 1-2.
  const Ids prefix{0}, seq{6}, last{-1};
  const auto full = allocator.alloc_extend(prefix, seq, last, 6);
  CHECK(full.has_value() && *full == (Ids{4, 5, 6, 7, 8, 9}));
  CHECK(allocator.translate_loc_from_full_to_swa(*full) == (Ids{4, 5, 6, 7, 8, 9}));
  const auto extend = allocator.take_mapping_update();
  CHECK(!extend.reset && extend.pages == (Ids{1, 2}));

  // The next token continues on SWA page 2 from the translated last_loc.
  const auto decoded = allocator.alloc_decode(Ids{7}, Ids{9});
  CHECK(decoded.has_value() && *decoded == (Ids{10}));
  CHECK(allocator.translate_loc_from_full_to_swa(Ids{10}) == (Ids{10}));
  const auto decode = allocator.take_mapping_update();
  CHECK(!decode.reset && decode.pages == (Ids{2}));
  CHECK(allocator.full_available_size() == 24);
  CHECK(allocator.swa_available_size() == 8);
  CHECK(allocator.available_size() == 8);

  allocator.set_full_to_swa_mapping(Ids{32}, Ids{16});
  allocator.clear();
  CHECK(allocator.alloc_extend(prefix, seq, last, 6).has_value());
  const auto after_reset = allocator.take_mapping_update();
  CHECK(after_reset.reset && after_reset.pages == (Ids{1, 2}));
  CHECK(mapping[32] == 0 && mapping.back() == -1);
}

void test_invariants_and_rejections() {
  SWATokenToKVPoolAllocator paged(32, 32, 4, false);
  CHECK(throws<std::logic_error>([&] { (void)paged.alloc(4); }));
  const auto row = paged.alloc_extend(Ids{0}, Ids{8}, Ids{-1}, 8);
  CHECK(row.has_value());
  // swa.peer_released: the full side of a paired slot.
  CHECK(throws<std::logic_error>([&] { paged.free_full(*row); }));
  CHECK(throws<std::logic_error>([&] { paged.free_full_segment(*row, 0); }));
  CHECK(throws<std::invalid_argument>([&] { paged.free_swa_segment(*row, 2); }));
  // Window eviction of the first page, then the full side of that page.
  paged.free_swa_segment(Ids(row->begin(), row->begin() + 4), 0);
  CHECK(paged.translate_loc_from_full_to_swa(Ids{(*row)[0], (*row)[3]}) == (Ids{0, 0}));
  // swa.peer_mapped: the SWA side of a slot that has none.
  CHECK(throws<std::logic_error>(
      [&] { paged.free_swa_segment(Ids(row->begin(), row->begin() + 4), 0); }));
  // A floor that splits a page between the dead and the alive side.
  const std::vector<BaseTokenToKVPoolAllocator::FreeSegment> split{{*row, 0}};
  CHECK(throws<std::invalid_argument>([&] { qvac_grid::free_kv_row_segments(paged, split, 2); }));
  const std::vector<BaseTokenToKVPoolAllocator::FreeSegment> segments{{*row, 0}};
  qvac_grid::free_kv_row_segments(paged, segments, 4);
  CHECK(paged.full_available_size() == 32);
  CHECK(paged.swa_available_size() == 32);

  // Segments sharing a page: the first is freed before the second is
  // rejected.
  SWATokenToKVPoolAllocator overlap(32, 32, 4, false);
  const auto both = overlap.alloc_extend(Ids{0}, Ids{12}, Ids{-1}, 12);
  CHECK(both.has_value());
  const Ids first(both->begin(), both->begin() + 6);
  const Ids second(both->begin() + 6, both->end());
  const std::vector<BaseTokenToKVPoolAllocator::FreeSegment> overlapping{{first, 0},
                                                                         {second, 6}};
  CHECK(throws<std::invalid_argument>([&] { overlap.free_segments(overlapping); }));
  CHECK(overlap.full_available_size() == 32 - 4);
  CHECK(overlap.swa_available_size() == 32 - 4);

  SWATokenToKVPoolAllocator token(8, 8, 1, false);
  CHECK(throws<std::logic_error>([&] { (void)token.alloc_extend(Ids{0}, Ids{1}, Ids{-1}, 1); }));
  CHECK(throws<std::logic_error>([&] { (void)token.alloc_decode(Ids{1}, Ids{-1}); }));
  CHECK(!token.alloc(9).has_value());
  const auto slots = token.alloc(3);
  CHECK(slots.has_value() && *slots == (Ids{1, 2, 3}));
  token.free_group_begin();
  CHECK(throws<std::logic_error>([&] { token.free_group_begin(); }));
  token.free(*slots);
  CHECK(token.available_size() == 5);
  token.free_group_end();
  CHECK(token.available_size() == 8);
  CHECK(token.translate_loc_from_full_to_swa(*slots) == (Ids{0, 0, 0}));
  CHECK(throws<std::out_of_range>([&] { (void)token.translate_loc_from_full_to_swa(Ids{10}); }));
}

}  // namespace

int main() {
  test_token_allocator_order();
  test_mapping_layout_and_mirror_pages();
  test_invariants_and_rejections();
  if (g_failures != 0) {
    std::cerr << "swa_token_to_kv_pool_allocator_smoke: " << g_failures << " failure(s)\n";
    return EXIT_FAILURE;
  }
  std::cout << "swa_token_to_kv_pool_allocator_smoke: OK\n";
  return EXIT_SUCCESS;
}
