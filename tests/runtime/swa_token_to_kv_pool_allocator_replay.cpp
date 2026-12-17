// Replays an ops JSON written by
// tools/upstream_reference/swa_allocator_differential.py through
// qvac_grid::SWATokenToKVPoolAllocator and prints the same canonical trace
// (one JSON line per op: the result, both sub-allocators' free lists, the
// full and SWA available sizes, the non-zero mapping entries as runs, the
// trailing mapping entry) that the harness records for upstream. Diff the two:
//   qvac_grid_swa_token_to_kv_pool_allocator_replay ops_0.json > cpp_0.jsonl
//   cmp cpp_0.jsonl upstream_0.jsonl

#include <cstddef>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <optional>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "qvac_grid/mem_cache/base_token_to_kv_pool_allocator.h"
#include "qvac_grid/utils/json.h"
#include "qvac_grid/mem_cache/paged_token_to_kv_pool_allocator.h"
#include "qvac_grid/mem_cache/swa_token_to_kv_pool_allocator.h"
#include "qvac_grid/mem_cache/token_to_kv_pool_allocator.h"

namespace {

using qvac_grid::BaseTokenToKVPoolAllocator;
using qvac_grid::PagedTokenToKVPoolAllocator;
using qvac_grid::SWATokenToKVPoolAllocator;
using qvac_grid::TokenToKVPoolAllocator;

template <typename Container>
void write_list(std::ostream& out, const Container& values) {
  out << '[';
  bool first = true;
  for (const auto value : values) {
    if (!first) out << ',';
    out << value;
    first = false;
  }
  out << ']';
}

std::vector<std::int64_t> as_i64(const qvac_grid::json::Value& v) {
  std::vector<std::int64_t> out;
  for (const auto& e : v.array()) out.push_back(e.integer());
  return out;
}

// "free":[...],"staged":[...] of one sub-allocator, as the harness reads
// free_pages and staged_pages (paged) or release_pages (page size 1).
void write_free_lists(std::ostream& out, const char* side,
                      const BaseTokenToKVPoolAllocator& allocator) {
  out << ",\"" << side << "_free\":";
  if (const auto* paged = dynamic_cast<const PagedTokenToKVPoolAllocator*>(&allocator)) {
    write_list(out, paged->free_pages());
    const std::vector<std::int64_t> all = paged->get_all_free_pages();
    out << ",\"" << side << "_staged\":";
    write_list(out, std::vector<std::int64_t>(
                        all.begin() + static_cast<std::ptrdiff_t>(paged->free_pages().size()),
                        all.end()));
    return;
  }
  const auto& token = dynamic_cast<const TokenToKVPoolAllocator&>(allocator);
  write_list(out, token.free_pages());
  out << ",\"" << side << "_staged\":";
  write_list(out, token.release_pages());
}

void write_mapping_runs(std::ostream& out, std::span<const std::int64_t> mapping) {
  const std::size_t n = mapping.size() - 1;
  out << '[';
  bool first_run = true;
  std::size_t i = 0;
  while (i < n) {
    const std::int64_t value = mapping[i];
    if (value == 0) {
      ++i;
      continue;
    }
    std::size_t j = i + 1;
    while (j < n && mapping[j] != 0 &&
           mapping[j] == value + static_cast<std::int64_t>(j - i)) {
      ++j;
    }
    if (!first_run) out << ',';
    out << '[' << i << ',' << value << ',' << (j - i) << ']';
    first_run = false;
    i = j;
  }
  out << ']';
}

void write_line(const SWATokenToKVPoolAllocator& allocator,
                const std::optional<std::vector<std::int64_t>>& result) {
  std::ostringstream line;
  line << "{\"out\":";
  if (result.has_value()) {
    write_list(line, *result);
  } else {
    line << "null";
  }
  write_free_lists(line, "full", allocator.full_attn_allocator());
  write_free_lists(line, "swa", allocator.swa_attn_allocator());
  line << ",\"avail\":[" << allocator.full_available_size() << ','
       << allocator.swa_available_size() << "],\"map\":";
  const std::span<const std::int64_t> mapping = allocator.full_to_swa_index_mapping();
  write_mapping_runs(line, mapping);
  line << ",\"tail\":" << mapping.back() << "}\n";
  std::cout << line.str();
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::cerr << "usage: " << argv[0] << " ops.json\n";
    return 2;
  }
  std::ifstream file(argv[1]);
  std::stringstream buffer;
  buffer << file.rdbuf();
  const qvac_grid::json::Value doc = qvac_grid::json::Parser(buffer.str()).parse();
  SWATokenToKVPoolAllocator allocator(doc.at("size").integer(), doc.at("size_swa").integer(),
                                      doc.at("page_size").integer(),
                                      doc.at("need_sort").boolean());

  for (const auto& op : doc.at("ops").array()) {
    const std::string kind = op.at("op").string();
    std::optional<std::vector<std::int64_t>> result;
    if (kind == "alloc") {
      result = allocator.alloc(op.at("need").integer());
    } else if (kind == "extend") {
      result = allocator.alloc_extend(as_i64(op.at("prefix")), as_i64(op.at("seq")),
                                      as_i64(op.at("last")), op.at("n").integer());
    } else if (kind == "decode") {
      result = allocator.alloc_decode(as_i64(op.at("seq")), as_i64(op.at("last")));
    } else if (kind == "swa_tail") {
      result = allocator.alloc_extend_swa_tail(as_i64(op.at("prefix")), as_i64(op.at("seq")),
                                               as_i64(op.at("last")), op.at("n").integer(),
                                               op.at("tail").integer());
    } else if (kind == "free") {
      allocator.free(as_i64(op.at("idx")));
    } else if (kind == "free_swa") {
      allocator.free_swa(as_i64(op.at("idx")));
    } else if (kind == "free_swa_segment") {
      allocator.free_swa_segment(as_i64(op.at("idx")), op.at("start").integer());
    } else if (kind == "free_full") {
      allocator.free_full(as_i64(op.at("idx")));
    } else if (kind == "free_full_segment") {
      allocator.free_full_segment(as_i64(op.at("idx")), op.at("start").integer());
    } else if (kind == "free_segment") {
      allocator.free_segment(as_i64(op.at("idx")), op.at("start").integer());
    } else if (kind == "release") {
      std::vector<std::vector<std::int64_t>> indices;
      std::vector<std::int64_t> starts;
      for (const auto& segment : op.at("segments").array()) {
        indices.push_back(as_i64(segment.array().at(0)));
        starts.push_back(segment.array().at(1).integer());
      }
      std::vector<BaseTokenToKVPoolAllocator::FreeSegment> segments;
      for (std::size_t i = 0; i < indices.size(); ++i) segments.push_back({indices[i], starts[i]});
      qvac_grid::free_kv_row_segments(allocator, segments, op.at("floor").integer());
    } else if (kind == "recover") {
      // SWA component RecoverSWAWithLockedFull on the static pool.
      const std::vector<std::int64_t> kept = as_i64(op.at("kept"));
      const std::vector<std::int64_t> incoming = as_i64(op.at("incoming"));
      std::vector<std::int64_t> swa_value = allocator.translate_loc_from_full_to_swa(incoming);
      allocator.set_full_to_swa_mapping(kept, swa_value);
      allocator.clear_full_to_swa_mapping(incoming);
      allocator.free_full_segment(incoming, 0);
      result = std::move(swa_value);
    } else if (kind == "translate") {
      result = allocator.translate_loc_from_full_to_swa(as_i64(op.at("idx")));
    } else if (kind == "group_begin") {
      allocator.free_group_begin();
    } else if (kind == "group_end") {
      allocator.free_group_end();
    } else if (kind == "clear") {
      allocator.clear();
    } else {
      std::cerr << "unknown op " << kind << "\n";
      return 2;
    }
    write_line(allocator, result);
  }
  return 0;
}
