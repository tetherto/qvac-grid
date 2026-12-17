// Replays an ops JSON written by tools/upstream_reference/hybrid_cache_lifecycle.py
// through qvac_grid::HybridPrefixCache and prints the same canonical trace
// (one JSON line per op: what the call returned, the requests it touched,
// the KV and recurrent free lists and the tree sizes) that the harness
// records from the SGLang run. Diff the two:
//   qvac_grid_hybrid_prefix_cache_replay ops_0.json > cpp_0.jsonl
//   cmp cpp_0.jsonl upstream_0.jsonl

#include <cstdint>
#include <fstream>
#include <iostream>
#include <map>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "qvac_grid/mem_cache/hybrid_prefix_cache.h"
#include "qvac_grid/utils/json.h"
#include "qvac_grid/scheduler/scheduler.h"

namespace {

using qvac_grid::HybridCacheRequest;
using qvac_grid::HybridDecodePlan;
using qvac_grid::HybridPrefixCache;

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

struct Replay {
  explicit Replay(const qvac_grid::json::Value& config)
      : cache(make_config(config), qvac_grid::HybridStateOps{
                                       [this](std::int32_t src, std::int32_t dst) {
                                         cow.emplace_back(src, dst);
                                       },
                                       [this](std::int32_t slot) { clear.push_back(slot); }}) {}

  static qvac_grid::HybridPrefixCacheConfig make_config(const qvac_grid::json::Value& config) {
    qvac_grid::HybridPrefixCacheConfig out;
    out.kv_slots = config.at("kv_slots").integer();
    out.page_size = config.at("page_size").integer();
    out.mamba_slots = config.at("mamba_slots").integer();
    out.checkpoint_grid = config.at("checkpoint_grid").integer();
    out.track_interval = config.at("track_interval").integer();
    out.decode_alloc_reserve = config.at("decode_alloc_reserve").integer();
    out.hybrid_cache_checkpoints_level =
        static_cast<int>(config.at("checkpoints_level").integer());
    return out;
  }

  void write_request(std::ostream& out, std::int64_t rid) {
    if (released.contains(rid)) {
      out << "{\"rid\":" << rid << ",\"released\":true}";
      return;
    }
    const HybridCacheRequest& r = requests[rid];
    // The request has a req_to_token row once its first extend allocated
    // the working and ping-pong slots.
    const bool allocated = r.ping_pong[0] >= 0;
    out << "{\"rid\":" << rid << ",\"kv\":";
    write_list(out, r.kv);
    out << ",\"committed\":" << (allocated ? r.kv_committed_len : -1)
        << ",\"protected\":" << r.cache_protected_len << ",\"mamba\":" << r.mamba
        << ",\"pp\":[" << r.ping_pong[0] << ',' << r.ping_pong[1] << ']'
        << ",\"next\":" << (allocated ? r.next_track : -1)
        << ",\"last\":" << (allocated ? r.last_track : -1) << ",\"track\":";
    write_opt(out, r.last_track_seqlen);
    out << '}';
  }

  void write_line(const std::string& result, const std::vector<std::int64_t>& rids) {
    std::ostringstream line;
    line << "{\"result\":" << result << ",\"reqs\":[";
    for (std::size_t i = 0; i < rids.size(); ++i) {
      if (i) line << ',';
      write_request(line, rids[i]);
    }
    line << "],\"kv_free\":";
    write_list(line, cache.free_kv_list());
    line << ",\"mamba_free\":";
    write_list(line, cache.free_mamba_list());
    const qvac_grid::UnifiedRadixCache* tree = cache.tree();
    line << ",\"tree\":[" << tree->full_evictable_size() << ',' << tree->full_protected_size()
         << ',' << tree->mamba_evictable_size() << ',' << tree->mamba_protected_size()
         << "]}\n";
    std::cout << line.str();
  }

  std::vector<std::pair<std::int32_t, std::int32_t>> cow;
  std::vector<std::int32_t> clear;
  HybridPrefixCache cache;
  std::map<std::int64_t, HybridCacheRequest> requests;
  std::set<std::int64_t> released;
  // Each decode / verify step's plan, for its per-row results (under
  // overlap the next step is prepared before they arrive).
  std::map<std::int64_t, HybridDecodePlan> decode_plans;
  std::map<std::int64_t, qvac_grid::HybridVerifyPlan> verify_plans;
};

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
    const auto rid_of = [&](const qvac_grid::json::Value& value) { return value.integer(); };
    if (kind == "admit_begin") {
      cache.mamba_alloc_group_begin(op.at("waiting").integer());
    } else if (kind == "admit_end") {
      cache.mamba_alloc_group_end();
    } else if (kind == "match") {
      const std::int64_t rid = rid_of(op.at("rid"));
      HybridCacheRequest& request = replay.requests[rid];
      const std::int64_t prefix = cache.match(request, as_i64(op.at("key")), op.at("limit").integer());
      result.str("");
      result << "{\"prefix\":" << prefix << ",\"branch\":";
      write_opt(result, request.branching_seqlen);
      result << ",\"cow\":" << request.cow_src.value_or(-1) << '}';
      rids.push_back(rid);
    } else if (kind == "admit") {
      const std::int64_t rid = rid_of(op.at("rid"));
      cache.admit(replay.requests[rid]);
      rids.push_back(rid);
    } else if (kind == "not_admitted") {
      cache.not_admitted(replay.requests[rid_of(op.at("rid"))]);
    } else if (kind == "extend") {
      std::vector<qvac_grid::HybridExtendRow> rows;
      for (const auto& row : op.at("rows").array()) {
        const std::int64_t rid = rid_of(row.at("rid"));
        rids.push_back(rid);
        rows.push_back({&replay.requests[rid], row.at("prefix").integer(), row.at("extend").integer()});
      }
      replay.cow.clear();
      replay.clear.clear();
      const qvac_grid::HybridExtendPlan plan = cache.prepare_extend(rows);
      result.str("");
      result << "{\"out\":[";
      for (std::size_t i = 0; i < plan.out_cache_loc.size(); ++i) {
        if (i) result << ',';
        write_list(result, plan.out_cache_loc[i]);
      }
      result << "],\"track_seqlens\":";
      write_list(result, plan.track_seqlens);
      result << ",\"track_slots\":";
      write_list(result, plan.track_slots);
      result << ",\"cow\":[";
      for (std::size_t i = 0; i < replay.cow.size(); ++i) {
        if (i) result << ',';
        result << '[' << replay.cow[i].first << ',' << replay.cow[i].second << ']';
      }
      result << "],\"clear\":";
      write_list(result, replay.clear);
      result << '}';
    } else if (kind == "free_group_begin") {
      cache.free_group_begin();
    } else if (kind == "free_group_end") {
      cache.free_group_end();
    } else if (kind == "cache_unfinished") {
      const std::int64_t rid = rid_of(op.at("rid"));
      cache.cache_unfinished(replay.requests[rid], as_i64(op.at("key")));
      rids.push_back(rid);
    } else if (kind == "release") {
      const std::int64_t rid = rid_of(op.at("rid"));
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
      result << "{\"fits\":" << (!retraction || retraction->fitted ? "true" : "false");
      result << ",\"retracted\":";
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
        rids.push_back(rid_of(rid_value));
        rows.push_back(&replay.requests[rids.back()]);
      }
      const HybridDecodePlan& plan = replay.decode_plans[op.at("batch").integer()] =
          cache.prepare_decode(rows);
      result.str("");
      result << "{\"out\":";
      write_list(result, plan.out_cache_loc);
      result << ",\"track_mask\":[";
      for (std::size_t i = 0; i < plan.track_mask.size(); ++i)
        result << (i ? "," : "") << (plan.track_mask[i] ? "true" : "false");
      result << "],\"track_slots\":";
      write_list(result, plan.track_slots);
      result << '}';
    } else if (kind == "decode_result") {
      // One row's decode result: the track update, then the release when the
      // request finished.
      const std::int64_t rid = rid_of(op.at("rid"));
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
    } else if (kind == "verify") {
      std::vector<HybridCacheRequest*> rows;
      for (const auto& rid_value : op.at("rids").array()) {
        rids.push_back(rid_of(rid_value));
        rows.push_back(&replay.requests[rids.back()]);
      }
      const qvac_grid::HybridVerifyPlan& plan = replay.verify_plans[op.at("batch").integer()] =
          cache.prepare_verify(rows, op.at("draft_tokens").integer());
      if (!doc.at("config").at("overlap").boolean()) {
        result.str("");
        result << "{\"out\":[";
        for (std::size_t i = 0; i < plan.out_cache_loc.size(); ++i) {
          if (i) result << ',';
          write_list(result, plan.out_cache_loc[i]);
        }
        result << "]}";
      }
    } else if (kind == "verify_result") {
      // The accepted run is committed, then the row's track update and
      // release_kv_cache when the request finished.
      const std::int64_t rid = rid_of(op.at("rid"));
      const auto index = static_cast<std::size_t>(op.at("index").integer());
      const qvac_grid::HybridVerifyPlan& plan = replay.verify_plans.at(op.at("batch").integer());
      qvac_grid::HybridVerifyPlan row_plan;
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
    } else {
      std::cerr << "unknown op " << kind << "\n";
      return 2;
    }
    replay.write_line(result.str(), rids);
  }
  return 0;
}
