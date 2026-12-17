// Replays an ops JSON written by tools/upstream_reference/swa_radix_differential.py
// through qvac_grid::UnifiedRadixCache with FULL + SWA over
// qvac_grid::SWATokenToKVPoolAllocator and prints the same canonical trace
// (one JSON line per op: its result, the tree, the access order, the SWA LRU,
// the evictable leaves, the sizes and the allocator) that the harness
// records from the SGLang run. Diff the two:
//   qvac_grid_swa_radix_cache_replay ops_0.json > cpp_0.jsonl
//   cmp cpp_0.jsonl upstream_0.jsonl

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <map>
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
#include "qvac_grid/mem_cache/unified_radix_cache.h"

namespace {

using qvac_grid::BaseTokenToKVPoolAllocator;
using qvac_grid::PagedTokenToKVPoolAllocator;
using qvac_grid::RadixNodeId;
using qvac_grid::SWATokenToKVPoolAllocator;
using qvac_grid::TokenToKVPoolAllocator;
using qvac_grid::UnifiedRadixCache;
using qvac_grid::unified_cache::ComponentType;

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

template <typename T>
void write_opt(std::ostream& out, const std::optional<T>& value) {
  if (value.has_value()) {
    out << *value;
  } else {
    out << "null";
  }
}

template <typename T>
void write_opt_list(std::ostream& out, const std::optional<std::vector<T>>& value) {
  if (value.has_value()) {
    write_list(out, *value);
  } else {
    out << "null";
  }
}

std::vector<std::int64_t> as_i64(const qvac_grid::json::Value& v) {
  std::vector<std::int64_t> out;
  for (const auto& e : v.array()) out.push_back(e.integer());
  return out;
}

std::vector<std::int32_t> as_i32(const qvac_grid::json::Value& v) {
  std::vector<std::int32_t> out;
  for (const auto& e : v.array()) out.push_back(static_cast<std::int32_t>(e.integer()));
  return out;
}

std::string extra_of(const qvac_grid::json::Value& op) {
  const auto& e = op.at("extra");
  return e.is_null() ? std::string() : e.string();
}

ComponentType component_named(const std::string& name) {
  for (const ComponentType ct :
       {ComponentType::FULL, ComponentType::SWA, ComponentType::MAMBA, ComponentType::C128}) {
    if (name == qvac_grid::unified_cache::to_string(ct)) return ct;
  }
  throw std::runtime_error("unknown component " + name);
}

// The harness's _free_lists: free_pages and staged_pages (paged) or
// release_pages (page size 1).
void write_free_lists(std::ostream& out, const char* side,
                      const BaseTokenToKVPoolAllocator& allocator) {
  out << '"' << side << "_free\":";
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

// The harness's _mapping_runs.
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
    while (j < n && mapping[j] != 0 && mapping[j] == value + static_cast<std::int64_t>(j - i)) {
      ++j;
    }
    if (!first_run) out << ',';
    out << '[' << i << ',' << value << ',' << (j - i) << ']';
    first_run = false;
    i = j;
  }
  out << ']';
}

struct Dump {
  std::map<RadixNodeId, int> index;
  std::string text;  // ,"tree":...,"alloc":{...}
};

Dump dump_state(const UnifiedRadixCache& cache, const SWATokenToKVPoolAllocator& alloc) {
  Dump dump;
  std::vector<qvac_grid::UnifiedRadixNodeView> order;
  std::vector<int> parents;
  std::vector<std::pair<RadixNodeId, int>> stack{{cache.root_id(), -1}};
  while (!stack.empty()) {
    const auto [id, parent] = stack.back();
    stack.pop_back();
    const int idx = static_cast<int>(order.size());
    dump.index[id] = idx;
    order.push_back(cache.node_view(id));
    parents.push_back(parent);
    const auto& children = order.back().children;
    for (auto it = children.rbegin(); it != children.rend(); ++it) stack.emplace_back(*it, idx);
  }
  std::ostringstream out;
  out << ",\"tree\":[";
  for (std::size_t i = 0; i < order.size(); ++i) {
    const auto& v = order[i];
    if (i) out << ',';
    out << '[' << parents[i] << ',';
    if (v.extra_key.has_value()) {
      out << '"' << *v.extra_key << '"';
    } else {
      out << "null";
    }
    out << ',';
    write_list(out, v.key);
    out << ',';
    write_opt_list(out, v.full_value);
    out << ',';
    write_opt_list(out, v.swa_value);
    out << ',' << v.full_lock_ref << ',' << v.swa_lock_ref << ',';
    write_opt(out, v.swa_uuid);
    out << ']';
  }
  out << ']';
  std::vector<int> times(order.size());
  for (std::size_t i = 0; i < order.size(); ++i) times[i] = static_cast<int>(i);
  std::stable_sort(times.begin(), times.end(), [&](int a, int b) {
    return order[a].last_access_time < order[b].last_access_time;
  });
  out << ",\"time\":";
  write_list(out, times);
  std::vector<int> lru;
  for (const RadixNodeId id : cache.lru_order(ComponentType::SWA)) lru.push_back(dump.index.at(id));
  out << ",\"lru\":";
  write_list(out, lru);
  std::vector<int> leaves;
  for (std::size_t i = 0; i < order.size(); ++i) {
    if (order[i].evictable_leaf) leaves.push_back(static_cast<int>(i));
  }
  out << ",\"leaves\":";
  write_list(out, leaves);
  out << ",\"sizes\":[" << cache.full_evictable_size() << ',' << cache.full_protected_size()
      << ',' << cache.swa_evictable_size() << ',' << cache.swa_protected_size() << ','
      << cache.total_size() << ',' << cache.total_aux_size() << ']';
  out << ",\"alloc\":{";
  write_free_lists(out, "full", alloc.full_attn_allocator());
  out << ',';
  write_free_lists(out, "swa", alloc.swa_attn_allocator());
  out << ",\"avail\":[" << alloc.full_available_size() << ',' << alloc.swa_available_size()
      << "],\"map\":";
  const std::span<const std::int64_t> mapping = alloc.full_to_swa_index_mapping();
  write_mapping_runs(out, mapping);
  out << ",\"tail\":" << mapping.back() << '}';
  dump.text = out.str();
  return dump;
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
  const std::int64_t page_size = doc.at("page_size").integer();
  SWATokenToKVPoolAllocator alloc(doc.at("size").integer(), doc.at("size_swa").integer(),
                                  page_size, /*need_sort=*/false);
  // A hybrid sliding-window model's tree is FULL + SWA.
  qvac_grid::CacheInitParams params;
  params.page_size = page_size;
  params.tree_components = {ComponentType::FULL, ComponentType::SWA};
  params.sliding_window_size = doc.at("window").integer();
  UnifiedRadixCache cache(UnifiedRadixCache::swa_allocator_port(alloc), params);

  std::map<std::int64_t, RadixNodeId> handles;
  std::map<std::int64_t, qvac_grid::IncLockRefResult> receipts;
  const auto& ops = doc.at("ops").array();
  for (std::size_t i = 0; i < ops.size(); ++i) {
    const auto& op = ops[i];
    const std::string kind = op.at("op").string();
    std::ostringstream res;
    std::optional<RadixNodeId> node;
    std::string res_tail;
    if (kind == "match") {
      const auto r = cache.match_prefix(as_i64(op.at("key")), extra_of(op));
      node = r.last_node;
      handles[static_cast<std::int64_t>(i)] = r.last_node;
      res << "{\"idx\":";
      write_list(res, r.device_indices);
      res << ",\"node\":";
      std::ostringstream tail;
      tail << ",\"hit\":" << r.full_kv_hit_length << ",\"branch\":";
      write_opt(tail, r.swa_branching_seqlen);
      tail << '}';
      res_tail = tail.str();
    } else if (kind == "path") {
      const auto handle = handles.at(op.at("ref").integer());
      handles[static_cast<std::int64_t>(i)] = handle;
      res << "{\"idx\":";
      write_list(res, cache.path_device_indices(handle));
      res << '}';
    } else if (kind == "insert") {
      const std::vector<std::int64_t> key = as_i64(op.at("key"));
      const std::vector<std::int32_t> value = as_i32(op.at("value"));
      const std::string extra = extra_of(op);
      qvac_grid::InsertParams insert;
      insert.key = key;
      insert.value = value;
      insert.extra_key = extra;
      insert.prev_prefix_len = op.at("prev").integer();
      insert.set_evicted_seqlen(qvac_grid::unified_cache::ComponentType::SWA, op.at("swa").integer());
      if (!op.at("branch").is_null()) insert.swa_branching_seqlen = op.at("branch").integer();
      const auto r = cache.insert(insert);
      node = r.last_node;
      handles[static_cast<std::int64_t>(i)] = r.last_node;
      res << "{\"prefix\":" << r.prefix_len << ",\"node\":";
      res_tail = std::string(",\"branch\":") + (r.swa_branch_inserted ? "true" : "false") + "}";
    } else if (kind == "lock") {
      std::vector<ComponentType> skip;
      for (const auto& name : op.at("skip").array()) skip.push_back(component_named(name.string()));
      const auto r = cache.inc_lock_ref(handles.at(op.at("ref").integer()), skip);
      receipts[static_cast<std::int64_t>(i)] = r;
      node = r.node_id;
      res << "{\"delta\":";
      write_opt(res, r.delta);
      res << ",\"node\":";
      std::ostringstream tail;
      tail << ",\"swa\":";
      write_opt(tail, r.swa_uuid_for_lock);
      tail << ",\"skip\":[";
      for (std::size_t k = 0; k < r.skipped_lock_components.size(); ++k) {
        tail << (k ? "," : "") << '"'
             << qvac_grid::unified_cache::to_string(r.skipped_lock_components[k]) << '"';
      }
      tail << "]}";
      res_tail = tail.str();
    } else if (kind == "unlock") {
      const std::int64_t lock = op.at("lock").integer();
      const auto r = cache.dec_lock_ref(handles.at(op.at("ref").integer()),
                                        receipts.at(lock).to_dec_params(),
                                        op.at("skip_swa").boolean());
      receipts.erase(lock);
      res << "{\"delta\":";
      write_opt(res, r.delta);
      res << '}';
    } else if (kind == "swa_release") {
      cache.dec_swa_lock_only(handles.at(op.at("ref").integer()),
                              receipts.at(op.at("lock").integer()).to_dec_params());
      res << "{}";
    } else if (kind == "evict") {
      // A plain evict takes per-component counts. evict_for_alloc takes the
      // allocation's demand (KVDemand) and evicts its shortfall; the op names
      // each pool's shortfall, so the demand is what that pool can serve now
      // plus the shortfall.
      qvac_grid::EvictParams evict;
      evict.num_tokens = op.at("full").integer();
      evict.swa_num_tokens = op.at("swa").integer();
      qvac_grid::KVDemand demand{
          .full_tokens = evict.num_tokens ? alloc.full_available_size() + evict.num_tokens : 0};
      if (evict.swa_num_tokens)
        demand.window_tokens.emplace("swa", alloc.swa_available_size() + evict.swa_num_tokens);
      const auto r = op.at("plain").boolean() ? cache.evict(evict) : cache.evict_for_alloc(demand);
      res << "{\"full\":" << r.num_tokens_evicted << ",\"swa\":" << r.swa_num_tokens_evicted
          << ",\"mamba\":" << r.mamba_num_evicted << '}';
    } else if (kind == "evict_tree") {
      qvac_grid::evict_from_tree_cache(&cache, op.at("n").integer());
      res << "{}";
    } else if (kind == "alloc" || kind == "extend") {
      const std::optional<std::vector<std::int64_t>> out =
          kind == "alloc" ? alloc.alloc(op.at("need").integer())
                          : alloc.alloc_extend(as_i64(op.at("prefix")), as_i64(op.at("seq")),
                                               as_i64(op.at("last")), op.at("n").integer());
      res << "{\"out\":";
      write_opt_list(res, out);
      res << '}';
    } else if (kind == "free_swa_segment") {
      alloc.free_swa_segment(as_i64(op.at("idx")), op.at("start").integer());
      res << "{}";
    } else if (kind == "free_row") {
      std::vector<std::vector<std::int64_t>> indices;
      std::vector<std::int64_t> starts;
      for (const auto& segment : op.at("segments").array()) {
        indices.push_back(as_i64(segment.array().at(0)));
        starts.push_back(segment.array().at(1).integer());
      }
      std::vector<BaseTokenToKVPoolAllocator::FreeSegment> segments;
      for (std::size_t k = 0; k < indices.size(); ++k) segments.push_back({indices[k], starts[k]});
      qvac_grid::free_kv_row_segments(alloc, segments, op.at("floor").integer());
      res << "{}";
    } else if (kind == "reset") {
      const bool ok = cache.reset();
      alloc.clear();
      handles.clear();
      res << "{\"ok\":" << (ok ? "true" : "false") << '}';
    } else {
      std::cerr << "unknown op " << kind << '\n';
      return 2;
    }
    const Dump dump = dump_state(cache, alloc);
    if (node.has_value()) res << dump.index.at(*node) << res_tail;
    std::cout << "{\"i\":" << i << ",\"op\":\"" << kind << "\",\"res\":" << res.str()
              << dump.text << "}\n";
  }
  return 0;
}
