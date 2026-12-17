// Replays an ops JSON written by tools/upstream_reference/swa_cache_lifecycle.py
// through qvac_grid::HybridPrefixCache with FULL + SWA and prints the same
// canonical trace (one JSON line per op: what the call returned, the requests
// it touched, the tree, the access order, the SWA LRU, the evictable leaves,
// the sizes and the SWA allocator) that the harness records from the SGLang
// run. An op that throws prints {"error":true} and ends the replay, as a
// reference call that raises ends the harness. The harness's --spec (DSPARK
// verify steps) and --chunk-cache (SWAChunkCache, no tree) modes replay
// through the same cache, configured from the ops file. Diff the two:
//   qvac_grid_swa_prefix_cache_replay ops_0.json > cpp_0.jsonl
//   cmp cpp_0.jsonl upstream_0.jsonl

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <fstream>
#include <iostream>
#include <cstdio>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <span>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "qvac_grid/mem_cache/base_token_to_kv_pool_allocator.h"
#include "qvac_grid/mem_cache/hybrid_prefix_cache.h"
#include "qvac_grid/utils/json.h"
#include "qvac_grid/mem_cache/paged_token_to_kv_pool_allocator.h"
#include "qvac_grid/scheduler/scheduler.h"
#include "qvac_grid/mem_cache/swa_token_to_kv_pool_allocator.h"
#include "qvac_grid/mem_cache/token_to_kv_pool_allocator.h"
#include "qvac_grid/mem_cache/unified_radix_cache.h"

namespace {

using qvac_grid::BaseTokenToKVPoolAllocator;
using qvac_grid::HybridCacheRequest;
using qvac_grid::HybridDecodePlan;
using qvac_grid::HybridPrefixCache;
using qvac_grid::HybridVerifyPlan;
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

// The harness's runs(): [first, count] runs of consecutive slots.
template <typename Container>
void write_runs(std::ostream& out, const Container& values) {
  out << '[';
  bool open = false;
  std::int64_t first = 0;
  std::int64_t count = 0;
  bool any = false;
  for (const auto raw : values) {
    const auto v = static_cast<std::int64_t>(raw);
    if (open && first + count == v) {
      ++count;
      continue;
    }
    if (open) {
      out << (any ? "," : "") << '[' << first << ',' << count << ']';
      any = true;
    }
    open = true;
    first = v;
    count = 1;
  }
  if (open) out << (any ? "," : "") << '[' << first << ',' << count << ']';
  out << ']';
}

template <typename T>
void write_opt_runs(std::ostream& out, const std::optional<std::vector<T>>& value) {
  if (value.has_value()) {
    write_runs(out, *value);
  } else {
    out << "null";
  }
}

std::int64_t key_checksum(const std::vector<std::int64_t>& tokens) {
  std::int64_t total = 0;
  for (std::size_t i = 0; i < tokens.size(); ++i)
    total = (total + static_cast<std::int64_t>(i + 1) * tokens[i]) % 1000003;
  return total;
}

std::vector<std::int64_t> as_i64(const qvac_grid::json::Value& v) {
  std::vector<std::int64_t> out;
  for (const auto& e : v.array()) out.push_back(e.integer());
  return out;
}

// The scheduler's Req for one row of an update_running_batch op: the
// fields the retraction order and the next decode step's tokens read. The
// scheduler keeps the KV a request owns past its cache-owned prefix in
// whole pages; with no prefix that is the page-rounded allocation.
qvac_grid::ReqPtr scheduler_req(const qvac_grid::json::Value& row, std::int64_t page) {
  auto req = std::make_shared<qvac_grid::Req>(
      std::to_string(row.at("rid").integer()),
      std::vector<qvac_grid::SchedulerTokenId>(
          static_cast<std::size_t>(row.at("origin").integer()), 1),
      row.at("max_new").integer());
  req->output_ids.assign(static_cast<std::size_t>(row.at("output").integer()), 1);
  req->kv.kv_committed_len = row.at("committed").integer();
  req->kv.kv_allocated_len = (row.at("allocated").integer() + page - 1) / page * page;
  return req;
}

// The harness's free_lists: free_pages and staged_pages (paged) or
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

// The harness's mapping_runs.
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

struct Replay {
  explicit Replay(const qvac_grid::json::Value& config)
      : cache(make_config(config),
              qvac_grid::HybridStateOps{[](std::int32_t, std::int32_t) {}, [](std::int32_t) {}}) {}

  static qvac_grid::HybridPrefixCacheConfig make_config(const qvac_grid::json::Value& config) {
    qvac_grid::HybridPrefixCacheConfig out;
    out.kv_slots = config.at("kv_slots").integer();
    out.page_size = config.at("page_size").integer();
    out.mamba_slots = 0;
    out.sliding_window_size = config.at("window").integer();
    out.swa_kv_slots = config.at("swa_kv_slots").integer();
    out.enable_radix = !config.at("chunk_cache").boolean();
    out.decode_alloc_reserve = config.at("decode_alloc_reserve").integer();
    out.spec_decode_headroom_pages = config.at("spec_decode_headroom_pages").integer();
    out.req_to_token_row_capacity = config.at("row_capacity").integer();
    out.enable_overlap = config.at("overlap").boolean();
    out.chunked_prefill_size = config.at("chunked_prefill_size").integer();
    return out;
  }

  // The tree in the harness's DFS order (children in (namespace, first
  // page) order), and its node index.
  std::string dump_tree(std::map<RadixNodeId, int>& index) const {
    // Disabled UnifiedRadixCache never publishes a prefix.
    if (!cache.supports_prefix_sharing()) return ",\"tree\":[],\"time\":[],\"lru\":[],\"leaves\":[],\"sizes\":[]";
    const UnifiedRadixCache& tree = *cache.tree();
    std::vector<qvac_grid::UnifiedRadixNodeView> order;
    std::vector<int> parents;
    std::vector<std::pair<RadixNodeId, int>> stack{{tree.root_id(), -1}};
    while (!stack.empty()) {
      const auto [id, parent] = stack.back();
      stack.pop_back();
      const int idx = static_cast<int>(order.size());
      index[id] = idx;
      order.push_back(tree.node_view(id));
      parents.push_back(parent);
      const auto& children = order.back().children;
      for (auto it = children.rbegin(); it != children.rend(); ++it) stack.emplace_back(*it, idx);
    }
    std::ostringstream out;
    out << ",\"tree\":[";
    for (std::size_t i = 0; i < order.size(); ++i) {
      const auto& v = order[i];
      if (i) out << ',';
      out << '[' << parents[i] << ',' << v.key.size() << ',' << key_checksum(v.key) << ',';
      write_opt_runs(out, v.full_value);
      out << ',';
      write_opt_runs(out, v.swa_value);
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
    for (const RadixNodeId id : tree.lru_order(ComponentType::SWA)) lru.push_back(index.at(id));
    out << ",\"lru\":";
    write_list(out, lru);
    std::vector<int> leaves;
    for (std::size_t i = 0; i < order.size(); ++i) {
      if (order[i].evictable_leaf) leaves.push_back(static_cast<int>(i));
    }
    out << ",\"leaves\":";
    write_list(out, leaves);
    out << ",\"sizes\":[" << tree.full_evictable_size() << ',' << tree.full_protected_size()
        << ',' << tree.swa_evictable_size() << ',' << tree.swa_protected_size() << ','
        << tree.total_size() << ',' << tree.total_aux_size() << ']';
    return out.str();
  }

  void write_request(std::ostream& out, std::int64_t rid,
                     const std::map<RadixNodeId, int>& index) {
    if (released.contains(rid)) {
      out << "{\"rid\":" << rid << ",\"released\":true}";
      return;
    }
    const HybridCacheRequest& r = requests[rid];
    const auto node_index = [&](const std::optional<RadixNodeId>& node) {
      std::ostringstream s;
      if (!node) {
        s << "null";
      } else {
        const auto found = index.find(*node);
        s << (found == index.end() ? -2 : found->second);
      }
      return s.str();
    };
    out << "{\"rid\":" << rid << ",\"kv\":";
    write_runs(out, r.kv);
    out << ",\"committed\":" << (r.holds_kv ? r.kv_committed_len : -1)
        << ",\"protected\":" << r.cache_protected_len << ",\"floor\":" << r.swa_evicted_seqlen
        << ",\"branch\":";
    write_opt(out, r.swa_branching_seqlen);
    out << ",\"lock\":[" << node_index(r.lock ? r.lock->receipt.node_id : std::nullopt) << ',';
    write_opt(out, r.lock ? r.lock->receipt.swa_uuid_for_lock : std::nullopt);
    out << "],\"node\":" << node_index(r.last_node) << '}';
  }

  void write_line(const std::string& result, const std::vector<std::int64_t>& rids) {
    std::map<RadixNodeId, int> index;
    const std::string tree = dump_tree(index);
    std::ostringstream line;
    line << "{\"result\":" << result << ",\"reqs\":[";
    for (std::size_t i = 0; i < rids.size(); ++i) {
      if (i) line << ',';
      write_request(line, rids[i], index);
    }
    line << ']' << tree << ",\"alloc\":{";
    const SWATokenToKVPoolAllocator& alloc = *cache.swa_allocator();
    write_free_lists(line, "full", alloc.full_attn_allocator());
    line << ',';
    write_free_lists(line, "swa", alloc.swa_attn_allocator());
    line << ",\"avail\":[" << alloc.full_available_size() << ',' << alloc.swa_available_size()
         << "],\"map\":";
    const std::span<const std::int64_t> mapping = alloc.full_to_swa_index_mapping();
    write_mapping_runs(line, mapping);
    line << ",\"tail\":" << mapping.back() << "}}\n";
    std::cout << line.str();
  }

  // The regression check of the out-of-window fix: no request owns, above
  // its cache_protected_len, KV slots the tree holds. Returns the first
  // request that does.
  std::optional<std::int64_t> shared_ownership() const {
    if (cache.tree() == nullptr) return std::nullopt;
    const UnifiedRadixCache& tree = *cache.tree();
    std::set<std::int32_t> held;
    std::vector<RadixNodeId> stack{tree.root_id()};
    while (!stack.empty()) {
      const qvac_grid::UnifiedRadixNodeView view = tree.node_view(stack.back());
      stack.pop_back();
      if (view.full_value) held.insert(view.full_value->begin(), view.full_value->end());
      stack.insert(stack.end(), view.children.begin(), view.children.end());
    }
    for (const auto& [rid, r] : requests) {
      if (released.contains(rid) || !r.holds_kv) continue;
      for (std::size_t i = static_cast<std::size_t>(r.cache_protected_len); i < r.kv.size(); ++i) {
        if (held.contains(r.kv[i])) return rid;
      }
    }
    return std::nullopt;
  }

  HybridPrefixCache cache;
  std::map<std::int64_t, HybridCacheRequest> requests;
  std::set<std::int64_t> released;
  // Each decode step's plan, for its per-row results (under overlap the
  // next step is prepared before they arrive).
  std::map<std::int64_t, HybridDecodePlan> decode_plans;
  std::map<std::int64_t, HybridVerifyPlan> verify_plans;

  // The harness's --prefill-adder: one admission round's PrefillAdder over
  // this cache, with the scheduler's admission hooks bound to it.
  qvac_grid::ResourceObservation observe(std::int64_t max_prefill_tokens) const {
    return qvac_grid::ResourceObservation{
        .available_kv_tokens = cache.available_kv(),
        .evictable_kv_tokens = cache.evictable_kv(),
        .available_swa_tokens = cache.available_swa(),
        .evictable_swa_tokens = cache.evictable_swa(),
        .available_request_slots = std::int64_t{1} << 30,
        .available_recurrent_slots = std::int64_t{1} << 30,
        .available_prefill_workspace_tokens = max_prefill_tokens,
    };
  }
  std::string adder_budgets() const {
    char total[64];
    std::snprintf(total, sizeof(total), "%.6f", adder->rem_total_tokens_exact());
    std::ostringstream out;
    out << "\"rem_total\":\"" << total << "\",\"cur_rem\":" << adder->cur_rem_tokens()
        << ",\"rem_swa\":" << adder->rem_swa_tokens()
        << ",\"rem_input\":" << adder->rem_input_tokens() << ",\"rem_chunk\":";
    if (const auto chunk = adder->rem_chunk_tokens()) {
      out << *chunk;
    } else {
      out << "null";
    }
    return out.str();
  }
  std::unique_ptr<qvac_grid::PrefillAdder> adder;
  // The harness's self.chunked: the unfinished chunked request add_one_req
  // is told about (has_chunked_req).
  bool has_chunked = false;
  qvac_grid::AdmissionHooks adder_hooks;
};

const char* add_result_name(qvac_grid::AddReqResult result) {
  switch (result) {
    case qvac_grid::AddReqResult::kContinue: return "CONTINUE";
    case qvac_grid::AddReqResult::kNoToken: return "NO_TOKEN";
    case qvac_grid::AddReqResult::kOther: return "OTHER";
  }
  return "?";
}

qvac_grid::ReqPtr adder_req(std::int64_t rid, std::int64_t origin, std::int64_t output,
                            std::int64_t max_new, bool ignore_eos) {
  auto req = std::make_shared<qvac_grid::Req>(
      std::to_string(rid),
      std::vector<qvac_grid::SchedulerTokenId>(static_cast<std::size_t>(origin), 1), max_new);
  req->output_ids.assign(static_cast<std::size_t>(output), 1);
  req->ignore_eos = ignore_eos;
  return req;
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
  Replay replay(doc.at("config"));
  auto& cache = replay.cache;

  for (const auto& op : doc.at("ops").array()) {
    const std::string kind = op.at("op").string();
    std::ostringstream result;
    result << "{}";
    std::vector<std::int64_t> rids;
    try {
      if (kind == "match") {
        const std::int64_t rid = op.at("rid").integer();
        HybridCacheRequest& request = replay.requests[rid];
        const std::int64_t prefix =
            cache.match(request, as_i64(op.at("key")), op.at("limit").integer());
        result.str("");
        result << "{\"prefix\":" << prefix << ",\"branch\":";
        write_opt(result, request.swa_branching_seqlen);
        result << '}';
        rids.push_back(rid);
      } else if (kind == "admit") {
        const std::int64_t rid = op.at("rid").integer();
        cache.admit(replay.requests[rid]);
        rids.push_back(rid);
      } else if (kind == "not_admitted") {
        cache.not_admitted(replay.requests[op.at("rid").integer()]);
      } else if (kind == "extend") {
        std::vector<qvac_grid::HybridExtendRow> rows;
        for (const auto& row : op.at("rows").array()) {
          const std::int64_t rid = row.at("rid").integer();
          rids.push_back(rid);
          rows.push_back(
              {&replay.requests[rid], row.at("prefix").integer(), row.at("extend").integer()});
        }
        const qvac_grid::HybridExtendPlan plan = cache.prepare_extend(rows);
        result.str("");
        result << "{\"out\":[";
        for (std::size_t i = 0; i < plan.out_cache_loc.size(); ++i) {
          if (i) result << ',';
          write_runs(result, plan.out_cache_loc[i]);
        }
        result << "]}";
      } else if (kind == "free_group_begin") {
        cache.free_group_begin();
      } else if (kind == "free_group_end") {
        cache.free_group_end();
      } else if (kind == "cache_unfinished") {
        const std::int64_t rid = op.at("rid").integer();
        cache.cache_unfinished(replay.requests[rid], as_i64(op.at("key")));
        rids.push_back(rid);
      } else if (kind == "release") {
        const std::int64_t rid = op.at("rid").integer();
        cache.release(replay.requests[rid], as_i64(op.at("key")), op.at("insert").boolean());
        replay.released.insert(rid);
        rids.push_back(rid);
      } else if (kind == "update_running_batch") {
        // The decode memory check as SchedulerLoop runs it:
        // check_decode_mem_or_retract with the prefix cache's hooks.
        const auto& config = doc.at("config");
        qvac_grid::SchedulerConfig scheduler_config;
        scheduler_config.prefill_decode_interval = 0;  // Replay never defers prefill.
        scheduler_config.prefill.page_size = config.at("page_size").integer();
        scheduler_config.decode_reserve_tokens =
            std::max<std::int64_t>(config.at("decode_alloc_reserve").integer(), 1);
        scheduler_config.retract_decode_steps = config.at("retract_decode_steps").integer();
        std::vector<qvac_grid::ReqPtr> reqs;
        for (const auto& row : op.at("rows").array()) {
          reqs.push_back(scheduler_req(row, scheduler_config.prefill.page_size));
          rids.push_back(row.at("rid").integer());
        }
        qvac_grid::RetractionHooks hooks;
        hooks.check_decode_capacity = [&](std::int64_t num_tokens) {
          return cache.check_decode_capacity(num_tokens);
        };
        hooks.release_req = [&](const qvac_grid::ReqPtr& req, std::size_t remaining) {
          cache.release(replay.requests[std::stoll(req->rid)], {}, false);
          cache.evict_from_tree_cache(static_cast<std::int64_t>(remaining) *
                                      scheduler_config.retract_decode_steps);
        };
        const std::optional<qvac_grid::RetractDecodeResult> retraction =
            qvac_grid::check_decode_mem_or_retract(reqs, scheduler_config, hooks,
                                                   op.at("forced").boolean());
        const auto write_rids = [&](const std::vector<qvac_grid::ReqPtr>& list) {
          result << '[';
          for (std::size_t i = 0; i < list.size(); ++i) result << (i ? "," : "") << list[i]->rid;
          result << ']';
        };
        result.str("");
        result << "{\"fits\":" << (!retraction || retraction->fitted ? "true" : "false")
               << ",\"retracted\":";
        write_rids(retraction ? retraction->retracted : std::vector<qvac_grid::ReqPtr>{});
        result << ",\"aborted\":";
        write_rids(retraction && retraction->aborted
                       ? std::vector<qvac_grid::ReqPtr>{retraction->aborted}
                       : std::vector<qvac_grid::ReqPtr>{});
        result << ",\"kept\":";
        write_rids(retraction ? retraction->kept : reqs);
        result << '}';
        if (retraction && retraction->aborted)
          replay.released.insert(std::stoll(retraction->aborted->rid));
      } else if (kind == "decode") {
        std::vector<HybridCacheRequest*> rows;
        for (const auto& rid_value : op.at("rids").array()) {
          rids.push_back(rid_value.integer());
          rows.push_back(&replay.requests[rids.back()]);
        }
        const std::vector<std::int64_t> seqlens = as_i64(op.at("seqlens"));
        const HybridDecodePlan& plan = replay.decode_plans[op.at("batch").integer()] =
            cache.prepare_decode(rows, seqlens);
        result.str("");
        result << "{\"out\":";
        write_list(result, plan.out_cache_loc);
        result << '}';
      } else if (kind == "admission_begin") {
        const auto& config = doc.at("config");
        qvac_grid::PrefillConfig prefill;
        prefill.page_size = config.at("page_size").integer();
        prefill.max_prefill_tokens = config.at("max_prefill_tokens").integer();
        prefill.chunked_prefill_size = config.at("chunk_tokens").integer();
        prefill.new_token_ratio = op.at("ratio").number();
        prefill.sliding_window_size = config.at("window").integer();
        prefill.swa_pool_tokens = config.at("swa_kv_slots").integer();
        qvac_grid::ScheduleBatch running;
        for (const auto& row : op.at("running").array())
          running.reqs.push_back(adder_req(row.at("rid").integer(), row.at("origin").integer(),
                                           row.at("output").integer(),
                                           row.at("max_new").integer(), row.at("ignore_eos").boolean()));
        const std::int64_t max_prefill = prefill.max_prefill_tokens;
        replay.adder_hooks = {};
        replay.adder_hooks.observe_resources = [&replay, max_prefill] {
          return replay.observe(max_prefill);
        };
        replay.adder_hooks.lock_prefix = [&replay](qvac_grid::Req& req) -> std::function<void()> {
          HybridCacheRequest* row = &replay.requests[std::stoll(req.rid)];
          const qvac_grid::DecLockRefParams receipt = replay.cache.lock_matched(*row);
          return [&replay, row, receipt] { replay.cache.unlock_matched(*row, receipt); };
        };
        replay.adder_hooks.admit = [&replay](qvac_grid::Req& req) {
          replay.cache.admit(replay.requests[std::stoll(req.rid)]);
        };
        replay.has_chunked = false;
        replay.adder = std::make_unique<qvac_grid::PrefillAdder>(
            prefill, replay.observe(max_prefill), running, &replay.adder_hooks);
        result.str("");
        result << '{' << replay.adder_budgets() << '}';
      } else if (kind == "add_chunked_req") {
        const std::int64_t rid = op.at("rid").integer();
        auto req = adder_req(rid, op.at("fill").integer(), 0, op.at("max_new").integer(), op.at("ignore_eos").boolean());
        req->num_matched_prefix_tokens = op.at("prefix").integer();
        const std::size_t before = replay.adder->can_run_list().size();
        const qvac_grid::ReqPtr chunked = replay.adder->add_chunked_req(req);
        replay.has_chunked = chunked != nullptr;
        const bool admitted = replay.adder->can_run_list().size() != before;
        result.str("");
        result << "{\"admitted\":" << (admitted ? "true" : "false") << ",\"range\":";
        if (admitted) {
          result << '[' << req->extend_range->begin << ',' << req->extend_range->end << ']';
        } else {
          result << "null";
        }
        result << ",\"chunked\":" << (chunked ? "true" : "false") << ','
               << replay.adder_budgets() << '}';
        rids.push_back(rid);
      } else if (kind == "add_one_req") {
        const std::int64_t rid = op.at("rid").integer();
        auto req = adder_req(rid, op.at("origin").integer(), op.at("output").integer(),
                             op.at("max_new").integer(), op.at("ignore_eos").boolean());
        req->num_matched_prefix_tokens = replay.requests[rid].cache_protected_len;
        const std::size_t before = replay.adder->can_run_list().size();
        const qvac_grid::AddReqResult added =
            replay.adder->add_one_req(req, replay.has_chunked);
        const bool admitted = replay.adder->can_run_list().size() != before;
        result.str("");
        result << "{\"result\":\"" << add_result_name(added) << "\",\"admitted\":"
               << (admitted ? "true" : "false") << ",\"range\":";
        if (admitted) {
          result << '[' << req->extend_range->begin << ',' << req->extend_range->end << ']';
        } else {
          result << "null";
        }
        result << ',' << replay.adder_budgets() << '}';
        if (admitted) rids.push_back(rid);
        if (admitted && replay.adder->new_chunked_req() == req) replay.has_chunked = true;
      } else if (kind == "verify") {
        // A DSPARK batch's decode preparation: the verify allocation.
        std::vector<HybridCacheRequest*> rows;
        for (const auto& rid_value : op.at("rids").array()) {
          rids.push_back(rid_value.integer());
          rows.push_back(&replay.requests[rids.back()]);
        }
        const std::vector<std::int64_t> seqlens = as_i64(op.at("seqlens"));
        const HybridVerifyPlan& plan = replay.verify_plans[op.at("batch").integer()] =
            cache.prepare_verify(rows, op.at("draft_tokens").integer(), seqlens);
        result.str("");
        if (doc.at("config").at("overlap").boolean()) {
          result << "{}";
        } else {
          result << "{\"out\":[";
          for (std::size_t i = 0; i < plan.out_cache_loc.size(); ++i) {
            if (i) result << ',';
            write_list(result, plan.out_cache_loc[i]);
          }
          result << "]}";
        }
      } else if (kind == "verify_result") {
        // The commit of one row's accepted run, then the release when the
        // request finished.
        const std::int64_t rid = op.at("rid").integer();
        const auto index = static_cast<std::size_t>(op.at("index").integer());
        const HybridVerifyPlan& plan = replay.verify_plans.at(op.at("batch").integer());
        HybridVerifyPlan row_plan;
        row_plan.out_cache_loc = {plan.out_cache_loc[index]};
        row_plan.seq_lens = {plan.seq_lens[index]};
        row_plan.track_slots = {plan.track_slots[index]};
        HybridCacheRequest& request = replay.requests[rid];
        cache.complete_verify({&request}, row_plan, {op.at("accept").integer()});
        if (op.at("finished").boolean()) {
          cache.release(request, as_i64(op.at("key")), true);
          replay.released.insert(rid);
        }
        rids.push_back(rid);
      } else if (kind == "decode_result") {
        // One row's decode result, then the release when the request
        // finished.
        const std::int64_t rid = op.at("rid").integer();
        const auto index = static_cast<std::size_t>(op.at("index").integer());
        const HybridDecodePlan& plan = replay.decode_plans.at(op.at("batch").integer());
        HybridDecodePlan row_plan;
        row_plan.out_cache_loc = {plan.out_cache_loc[index]};
        row_plan.seq_lens = {plan.seq_lens[index]};
        row_plan.track_mask = {plan.track_mask[index]};
        row_plan.track_mask_next = {plan.track_mask_next[index]};
        row_plan.track_slots = {plan.track_slots[index]};
        row_plan.track_buffer_indices = {plan.track_buffer_indices[index]};
        row_plan.decode_batch_idx = {plan.decode_batch_idx[index]};
        HybridCacheRequest& request = replay.requests[rid];
        cache.complete_decode({&request}, row_plan);
        if (op.at("finished").boolean()) {
          cache.release(request, as_i64(op.at("key")), true);
          replay.released.insert(rid);
        }
        rids.push_back(rid);
      } else {
        std::cerr << "unknown op " << kind << "\n";
        return 2;
      }
    } catch (const std::exception& e) {
      std::cerr << "op " << kind << " threw: " << e.what() << "\n";
      std::cout << "{\"error\":true}\n";
      return 0;
    }
    replay.write_line(result.str(), rids);
    if (const std::optional<std::int64_t> rid = replay.shared_ownership()) {
      std::cerr << "op " << kind << " left request " << *rid
                << " owning KV the tree holds\n";
      return 3;
    }
  }
  return 0;
}
