// Replays an ops JSON written by
// tools/upstream_reference/paged_allocator_differential.py through
// qvac_grid::PagedTokenToKVPoolAllocator and prints the same canonical trace
// (one JSON line per op: indices returned, free list, staged pages,
// available size) that the harness records for upstream. Diff the two:
//   qvac_grid_paged_token_to_kv_pool_allocator_replay ops_0.json > cpp_0.jsonl
//   cmp cpp_0.jsonl upstream_0.jsonl

#include <cstdint>
#include <fstream>
#include <iostream>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

#include "qvac_grid/utils/json.h"
#include "qvac_grid/mem_cache/paged_token_to_kv_pool_allocator.h"
#include "qvac_grid/mem_cache/token_to_kv_pool_allocator.h"

namespace {

using qvac_grid::PagedTokenToKVPoolAllocator;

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

template <typename Allocator>
void write_line(const Allocator& allocator,
                const std::optional<std::vector<std::int64_t>>& result) {
  std::ostringstream line;
  line << "{\"out\":";
  if (result.has_value()) {
    write_list(line, *result);
  } else {
    line << "null";
  }
  line << ",\"free\":";
  write_list(line, allocator.free_pages());
  const std::vector<std::int64_t> all = allocator.get_all_free_pages();
  line << ",\"staged\":";
  write_list(line, std::vector<std::int64_t>(all.begin() + static_cast<std::ptrdiff_t>(
                                                              allocator.free_pages().size()),
                                             all.end()));
  line << ",\"avail\":" << allocator.available_size() << "}\n";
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
  auto replay = [&](auto& allocator) {
  for (const auto& op : doc.at("ops").array()) {
    const std::string kind = op.at("op").string();
    std::optional<std::vector<std::int64_t>> result;
    if (kind == "extend") {
      result = allocator.alloc_extend(as_i64(op.at("prefix")), as_i64(op.at("seq")),
                                      as_i64(op.at("last")), op.at("n").integer());
    } else if (kind == "decode") {
      result = allocator.alloc_decode(as_i64(op.at("seq")), as_i64(op.at("last")));
    } else if (kind == "alloc") {
      result = allocator.alloc(op.at("need").integer());
    } else if (kind == "free") {
      allocator.free(as_i64(op.at("idx")));
    } else if (kind == "free_segment") {
      allocator.free_segment(as_i64(op.at("idx")), op.at("start").integer());
    } else if (kind == "free_page_ids") {
      allocator.free_page_ids(as_i64(op.at("pages")));
    } else if (kind == "group_begin") {
      allocator.free_group_begin();
    } else if (kind == "group_end") {
      allocator.free_group_end();
    } else if (kind == "merge") {
      allocator.merge_and_sort_free();
    } else if (kind == "clear") {
      allocator.clear();
    } else {
      std::cerr << "unknown op " << kind << "\n";
      return 2;
    }
    write_line(allocator, result);
  }
  return 0;
  };
  if (doc.at("page_size").integer() == 1) {
    qvac_grid::TokenToKVPoolAllocator allocator(doc.at("size").integer(), doc.at("need_sort").boolean());
    return replay(allocator);
  }
  PagedTokenToKVPoolAllocator allocator(doc.at("size").integer(), doc.at("page_size").integer(),
                                       doc.at("need_sort").boolean());
  return replay(allocator);
}
