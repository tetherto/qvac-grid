// Replays an ops JSON written by
// tools/upstream_reference/unified_radix_backends_reference.py through
// qvac_grid::UnifiedRadixCache and prints a canonical trace (one JSON line per
// op). tests/runtime/unified_radix_backends_differential.py compares it with
// the traces the harness records for upstream's backends:
//   qvac_grid_unified_radix_cache_replay page1-seed0.json > page1-seed0.native.jsonl

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <map>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#include "qvac_grid/utils/json.h"
#include "qvac_grid/mem_cache/unified_radix_cache.h"

namespace {

using qvac_grid::RadixNodeId;
using qvac_grid::UnifiedRadixCache;

template <typename T>
void write_list(std::ostream& out, const std::vector<T>& values) {
  out << '[';
  for (std::size_t i = 0; i < values.size(); ++i) {
    if (i) out << ',';
    out << values[i];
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

void write_str_or_null(std::ostream& out, const std::optional<std::string>& s) {
  if (s.has_value()) {
    out << '"' << *s << '"';
  } else {
    out << "null";
  }
}

struct Dump {
  std::map<RadixNodeId, int> index;
  std::string text;  // ,"sizes":...,"leaves":[...]
};

Dump dump_state(const UnifiedRadixCache& cache) {
  Dump dump;
  std::vector<qvac_grid::UnifiedRadixNodeView> order;
  std::vector<int> parents;
  std::vector<std::pair<RadixNodeId, int>> stack{{cache.root_id(), -1}};
  // Pre-order DFS with children in ChildKey order.
  while (!stack.empty()) {
    const auto [id, parent] = stack.back();
    stack.pop_back();
    const int idx = static_cast<int>(order.size());
    dump.index[id] = idx;
    order.push_back(cache.node_view(id));
    parents.push_back(parent);
    const auto& children = order.back().children;
    for (auto it = children.rbegin(); it != children.rend(); ++it) {
      stack.emplace_back(*it, idx);
    }
  }
  std::ostringstream out;
  out << ",\"sizes\":[" << cache.full_evictable_size() << ','
      << cache.full_protected_size() << ',' << cache.mamba_evictable_size()
      << ',' << cache.mamba_protected_size() << ',' << cache.total_size() << ','
      << cache.total_mamba_size() << ']';
  out << ",\"tree\":[";
  for (std::size_t i = 0; i < order.size(); ++i) {
    const auto& v = order[i];
    if (i) out << ',';
    out << '[' << parents[i] << ',';
    write_str_or_null(out, v.extra_key);
    out << ',';
    write_list(out, v.key);
    out << ',';
    if (v.full_value.has_value()) {
      write_list(out, *v.full_value);
    } else {
      out << "null";
    }
    out << ',';
    write_opt(out, v.mamba_value);
    out << ',' << v.full_lock_ref << ',' << v.mamba_lock_ref << ']';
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
  for (const RadixNodeId id : cache.mamba_lru_order()) {
    lru.push_back(dump.index.at(id));
  }
  out << ",\"lru\":";
  write_list(out, lru);
  std::vector<int> leaves;
  for (std::size_t i = 0; i < order.size(); ++i) {
    if (order[i].evictable_leaf) leaves.push_back(static_cast<int>(i));
  }
  out << ",\"leaves\":";
  write_list(out, leaves);
  dump.text = out.str();
  return dump;
}

std::vector<std::int64_t> as_i64(const qvac_grid::json::Value& v) {
  std::vector<std::int64_t> out;
  for (const auto& e : v.array()) out.push_back(e.integer());
  return out;
}

std::vector<std::int32_t> as_i32(const qvac_grid::json::Value& v) {
  std::vector<std::int32_t> out;
  for (const auto& e : v.array()) {
    out.push_back(static_cast<std::int32_t>(e.integer()));
  }
  return out;
}

std::string extra_of(const qvac_grid::json::Value& op) {
  const auto& e = op.at("extra");
  return e.is_null() ? std::string() : e.string();
}

// An optional op field (ops files from before the driver API omit them).
const qvac_grid::json::Value* field(const qvac_grid::json::Value& op, std::string_view key) {
  const auto& fields = op.object();
  const auto it = fields.find(key);
  return it == fields.end() ? nullptr : &it->second;
}

std::int64_t int_field(const qvac_grid::json::Value& op, std::string_view key) {
  const auto* value = field(op, key);
  return value == nullptr ? 0 : value->integer();
}

bool bool_field(const qvac_grid::json::Value& op, std::string_view key) {
  const auto* value = field(op, key);
  return value != nullptr && value->boolean();
}

qvac_grid::unified_cache::ComponentType component_named(const std::string& name) {
  using qvac_grid::unified_cache::ComponentType;
  for (const ComponentType ct : {ComponentType::FULL, ComponentType::SWA, ComponentType::MAMBA,
                                 ComponentType::C128}) {
    if (name == qvac_grid::unified_cache::to_string(ct)) return ct;
  }
  throw std::runtime_error("unknown component " + name);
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

  // The harness's fake allocators: every free is logged; available sizes
  // count the slots freed so far (times the op's scale, a shared pool),
  // less the KV frees an open free group holds; the SWA size is a constant
  // 0 (no SWA pool behind it).
  std::ostringstream frees;
  bool first_free = true;
  std::int64_t kv_freed = 0;
  std::int64_t kv_held = 0;
  bool kv_free_group = false;
  std::int64_t mamba_freed = 0;
  std::int64_t scale = 1;
  UnifiedRadixCache::AllocatorPort allocator;
  allocator.free_kv = [&](const std::vector<std::int32_t>& slots) {
    if (slots.empty()) return;
    frees << (first_free ? "" : ",") << "[\"kv\",";
    write_list(frees, slots);
    frees << ']';
    first_free = false;
    kv_freed += static_cast<std::int64_t>(slots.size());
    if (kv_free_group) kv_held += static_cast<std::int64_t>(slots.size());
  };
  allocator.free_mamba = [&](std::int32_t slot) {
    frees << (first_free ? "" : ",") << "[\"m\"," << slot << ']';
    first_free = false;
    ++mamba_freed;
  };
  const auto kv_available = [&] { return (kv_freed - kv_held) * scale; };
  const auto mamba_available = [&] { return mamba_freed * scale; };
  allocator.available_size = kv_available;
  allocator.swa_available_size = [] { return std::int64_t{0}; };
  allocator.mamba_available_size = mamba_available;
  // Ops files from before --page-size carry no page_size (page 1).
  const auto& fields = doc.object();
  const auto page_field = fields.find("page_size");
  const std::int64_t page_size =
      page_field == fields.end() ? 1 : page_field->second.integer();
  qvac_grid::CacheInitParams params;
  params.disable = bool_field(doc, "disable");
  params.page_size = page_size;
  params.tree_components = {qvac_grid::unified_cache::ComponentType::FULL,
                            qvac_grid::unified_cache::ComponentType::MAMBA};
  if (bool_field(doc, "full_only"))
    params.tree_components = {qvac_grid::unified_cache::ComponentType::FULL};
  params.mamba_cache_chunk_size = doc.at("mamba_cache_chunk_size").integer();
  // The per-path state cap, as HybridPrefixCache derives it: one state per
  // path below checkpoint level 3, uncapped at level 3 (also for documents
  // without a level).
  const auto* level = field(doc, "checkpoints_level");
  params.mamba_max_states_per_path = level != nullptr && level->integer() < 3 ? 1 : -1;
  UnifiedRadixCache cache(std::move(allocator), params);

  std::map<std::int64_t, RadixNodeId> handles;
  std::map<std::int64_t, qvac_grid::IncLockRefResult> receipts;  // lock op -> receipt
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
      tail << ",\"hit\":" << r.full_kv_hit_length << ",\"mamba\":";
      write_opt(tail, r.mamba_value);
      tail << ",\"branch\":";
      write_opt(tail, r.mamba_branching_seqlen);
      tail << '}';
      res_tail = tail.str();
    } else if (kind == "insert") {
      const auto r = cache.insert(
          as_i64(op.at("key")), as_i32(op.at("value")),
          op.at("mamba").is_null() ? std::nullopt :
              std::optional<std::int32_t>(op.at("mamba").integer()),
          op.at("prev").integer(), extra_of(op));
      node = r.last_node;
      handles[static_cast<std::int64_t>(i)] = r.last_node;
      res << "{\"prefix\":" << r.prefix_len
          << ",\"exist\":" << (r.mamba_exist ? "true" : "false")
          << ",\"node\":";
      res_tail = "}";
    } else if (kind == "lock") {
      std::vector<qvac_grid::unified_cache::ComponentType> skip;
      if (const auto* names = field(op, "skip")) {
        for (const auto& name : names->array()) skip.push_back(component_named(name.string()));
      }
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
      const RadixNodeId handle = handles.at(op.at("ref").integer());
      qvac_grid::DecLockRefParams receipt;
      if (const auto* lock = field(op, "lock")) {
        receipt = receipts.at(lock->integer()).to_dec_params();
        receipts.erase(lock->integer());
      } else {
        receipt.node_id = handle;
      }
      const auto r = cache.dec_lock_ref(handle, receipt);
      res << "{\"delta\":";
      write_opt(res, r.delta);
      res << '}';
    } else if (kind == "evict") {
      // A plain evict takes per-component counts. evict_for_alloc takes the
      // allocation's demand (KVDemand) and evicts its shortfall; the op names
      // each pool's shortfall, so the demand is what that pool can serve now
      // plus the shortfall.
      qvac_grid::EvictParams params;
      params.num_tokens = op.at("full").integer();
      params.swa_num_tokens = int_field(op, "swa");
      params.mamba_num = op.at("mamba").integer();
      // An allocator inside a free group holds its frees back until the end.
      kv_free_group = bool_field(op, "group");
      const auto* scale_field = field(op, "scale");
      scale = scale_field == nullptr ? 1 : scale_field->integer();
      qvac_grid::KVDemand demand{
          .full_tokens = params.num_tokens ? kv_available() + params.num_tokens : 0,
          .state_slots = params.mamba_num ? mamba_available() + params.mamba_num : 0};
      // No SWA pool behind this cache: a window demand is rejected.
      if (params.swa_num_tokens) demand.window_tokens.emplace("swa", params.swa_num_tokens);
      const auto r = bool_field(op, "plain") ? cache.evict(params) : cache.evict_for_alloc(demand);
      kv_free_group = false;
      kv_held = 0;
      scale = 1;
      res << "{\"full\":" << r.num_tokens_evicted << ",\"swa\":" << r.swa_num_tokens_evicted
          << ",\"mamba\":" << r.mamba_num_evicted << '}';
    } else if (kind == "reset") {
      const bool ok = cache.reset();
      handles.clear();
      res << "{\"ok\":" << (ok ? "true" : "false") << '}';
    } else {
      std::cerr << "unknown op " << kind << '\n';
      return 2;
    }
    const Dump dump = dump_state(cache);
    if (node.has_value()) {
      res << dump.index.at(*node) << res_tail;
    } else if (!res_tail.empty()) {
      res << "null" << res_tail;
    }
    std::cout << "{\"i\":" << i << ",\"op\":\"" << kind << "\",\"res\":"
              << res.str() << ",\"frees\":[" << frees.str() << ']' << dump.text
              << "}\n";
    frees.str(std::string());
    frees.clear();
    first_free = true;
  }
  return 0;
}
