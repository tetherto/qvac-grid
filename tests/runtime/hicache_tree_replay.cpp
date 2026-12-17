// Drives the existing tree/components, without host allocation or CUDA.
#include "qvac_grid/utils/json.h"
#include "qvac_grid/mem_cache/unified_cache/full_component.h"
#include "qvac_grid/mem_cache/unified_cache/mamba_component.h"
#include "qvac_grid/mem_cache/unified_cache/swa_component.h"
#include "qvac_grid/mem_cache/unified_cache/unified_tree_core.h"
#include "qvac_grid/mem_cache/unified_radix_cache.h"
#include <algorithm>
#include <iostream>
#include <map>
#include <numeric>
#include <sstream>

using namespace qvac_grid;
using namespace qvac_grid::unified_cache;
using I = std::int64_t;

template<class T> void array(std::ostream& out, const std::vector<T>& v) {
  out << '[';
  for (std::size_t i = 0; i < v.size(); ++i) out << (i ? "," : "") << v[i];
  out << ']';
}
template<class T> void optional(std::ostream& out, const std::optional<T>& v) {
  if (v) out << *v; else out << "null";
}
template<class T> void slots(std::ostream& out, const std::optional<std::vector<T>>& v) {
  if (v) array(out, *v); else out << "null";
}
struct Fixture {
  CacheInitParams params;
  std::unique_ptr<UnifiedRadixCache> context;
  std::vector<std::unique_ptr<TreeComponent>> owned;
  std::unique_ptr<UnifiedTreeCore> core;
  std::map<I, DecLockRefParams> receipts;
  std::optional<UnifiedMatchResult> match;
  std::string plan_json;
  bool insert_test = false;
  std::string insertion_json = "null";
  HostIndices backup_indices;
  PoolTransfer load_transfer;
  ComponentTransfers saved_transfers;
  bool backup_plan = false;
  bool commit_test = false;
  bool eviction_test = false;
  bool backup_test = false;
  bool prefetch_test = false;
  std::string host_insert_json = "null";
  std::string prefetch_commit_json = "null";
  std::optional<UnifiedInsertResult> last_insert;
  InsertWalkState backup_state;
  std::optional<bool> backup_decision;
  std::vector<RadixNodeId> backup_chain;
  std::vector<CacheAction> split_actions;
  std::string walk_json;
  std::string eviction_json = "[[],[],[]]";
  std::vector<RadixNodeId> marked;
  std::vector<CacheAction> actions;
  std::vector<std::pair<IndexTensor, IndexTensor>> mappings;
  explicit Fixture(const json::Value& op) {
    insert_test = op.object().contains("insert_test") && op.at("insert_test").boolean();
    backup_test = op.object().contains("backup_test") && op.at("backup_test").boolean();
    eviction_test = op.object().contains("eviction_test") && op.at("eviction_test").boolean();
    commit_test = op.object().contains("commit_test") && op.at("commit_test").boolean();
    prefetch_test = op.object().contains("prefetch_test") && op.at("prefetch_test").boolean();
    params.page_size = op.at("page").integer();
    params.sliding_window_size = op.at("window").integer();
    params.mamba_cache_chunk_size = params.page_size;
    if (op.object().contains("pool_name")) params.swa_host_pool_name = op.at("pool_name").string();
    if (op.object().contains("host_only")) params.host_only_mamba_checkpoint = op.at("host_only").boolean();
    for (const auto& ct : op.at("types").array())
      params.tree_components.push_back(static_cast<ComponentType>(ct.integer()));
    UnifiedRadixCache::AllocatorPort port;
    port.translate_full_to_swa = [](const auto& x) { return x; };
    port.set_full_to_swa_mapping = [this](const auto& f, const auto& w) { mappings.emplace_back(f, w); };
    port.clear_full_to_swa_mapping = [](const auto&) {};
    port.free_kv = port.free_swa_kv = port.free_full_kv = port.free_full_attn_kv = [](const auto&) {};
    context = std::make_unique<UnifiedRadixCache>(port, params);
    std::vector<TreeComponent*> components;
    for (auto ct : params.tree_components) {
      if (ct == ComponentType::FULL) owned.push_back(std::make_unique<FullComponent>(*context, params));
      else if (ct == ComponentType::SWA) owned.push_back(std::make_unique<SWAComponent>(*context, params));
      else owned.push_back(std::make_unique<MambaComponent>(*context, params));
      components.push_back(owned.back().get());
    }
    core = std::make_unique<UnifiedTreeCore>(params, components);
    core->is_write_back = op.at("write_back").boolean();
    core->has_swa_host_pool = !op.object().contains("swa_pool") || op.at("swa_pool").boolean();
    core->is_host_memory_buffer_only = op.object().contains("buffer") && op.at("buffer").boolean();
    if (op.object().contains("hicache")) core->enable_hicache = op.at("hicache").boolean();
    // Construct a real three-edge tree through the existing insertion driver.
    for (int edge = 1; edge <= 3; ++edge) {
      std::vector<I> key(4 * params.page_size * edge);
      std::iota(key.begin(), key.end(), 1);
      IndexTensor value(key.begin(), key.end());
      InsertParams ins;
      ins.key = key; ins.value = value; ins.mamba_value = edge;
      auto step = core->begin_insert(ins);
      while (true) {
        for (const auto& action : step.actions)
          if (auto* x = std::get_if<SWARebuild>(&action))
            core->set_component_device_value(x->node_id, ComponentType::SWA, x->source_value);
        if (step.result) break;
        step = core->resume_insert();
      }
      core->end_insert();
    }
    // Finished transfer state is an input, not a simulated allocator/DMA.
    for (int n = 0; n < 3; ++n) {
      auto* node = core->node_by_id(n + 2);
      node->hit_count = 0;
      for (auto ct : params.tree_components) {
        auto& cd = node->component(ct);
        auto& dl = core->lru_list(ct);
        if (dl.in_list(node)) dl.remove_node(node);
        cd.value.reset(); cd.host_value.reset();
        const auto& mask = op.at("data").array().at(n).array().at(index_of(ct)).array();
        const auto size = ct == ComponentType::MAMBA ? 1 : node->key.size();
        if (mask.at(0).boolean()) {
          cd.value.emplace(size);
          std::iota(cd.value->begin(), cd.value->end(), 100 * (n + 2) + 10 * index_of(ct));
          if (ct != ComponentType::FULL) dl.insert_mru(node);
        }
        if (mask.at(1).boolean()) {
          cd.host_value.emplace(size);
          std::iota(cd.host_value->begin(), cd.host_value->end(),
                    (I{1} << 34) + 100 * (n + 2) + 10 * index_of(ct));
          if (!cd.value && ct != ComponentType::FULL) core->host_lru_list(ct).insert_mru(node);
        }
      }
    }
    core->component_evictable_size_.fill(0);
    core->for_each_node([&](const auto& n) {
      if (&n != core->root_node) {
        for (auto ct : params.tree_components)
          if (n.component(ct).value) core->component_evictable_size_[index_of(ct)] += n.component(ct).value->size();
        core->update_evictable_leaf_sets(core->node_by_id(n.id));
      }
    });
  }
  void apply(const json::Value& op) {
    const auto kind = op.at("op").string();
    if (kind == "insert") {
      match.reset();
      std::vector<I> key;
      IndexTensor value;
      for (const auto& x : op.at("key").array()) key.push_back(x.integer());
      for (const auto& x : op.at("value").array()) value.push_back(x.integer());
      InsertParams p;
      p.key = key; p.value = value; p.mamba_value = op.at("mamba").integer();
      p.prev_prefix_len = op.at("prev").integer(); p.inserted_len = op.at("inserted").integer();
      p.set_evicted_seqlen(ComponentType::SWA, op.at("floor").integer());
      p.track_adopted_ranges = op.at("track").boolean();
      core->write_through_threshold = op.at("threshold").integer();
      auto step = core->begin_insert(p);
      std::ostringstream steps;
      steps << '[';
      bool first_step = true;
      while (true) {
        if (!first_step) steps << ',';
        first_step = false;
        steps << '[' << (step.result ? "true" : "false") << ",[";
        bool first_action = true;
        for (const auto& a : step.actions) {
          if (!first_action) steps << ',';
          first_action = false;
          const auto free_action = [&](const char* name, const auto& chunks) {
            steps << "[\"" << name << "\",[";
            for (std::size_t i = 0; i < chunks.size(); ++i) {
              if (i) steps << ',';
              array(steps, chunks[i]);
            }
            steps << "]]";
          };
          if (auto* x = std::get_if<FreeDeviceKV>(&a)) free_action("FreeDeviceKV", x->indices);
          else if (auto* x = std::get_if<FreeDeviceKVFullOnly>(&a)) free_action("FreeDeviceKVFullOnly", x->indices);
          else if (auto* x = std::get_if<SWARebuild>(&a)) {
            steps << "[\"SWARebuild\"," << x->node_id << ','; array(steps, x->source_value); steps << ']';
            core->set_component_device_value(x->node_id, ComponentType::SWA, x->source_value);
          } else if (auto* x = std::get_if<RecoverSWAWithLockedFull>(&a)) {
            steps << "[\"RecoverSWAWithLockedFull\"," << x->node_id << ',';
            array(steps, x->kept_full); steps << ','; array(steps, x->incoming_full); steps << ']';
            core->set_component_device_value(x->node_id, ComponentType::SWA, x->incoming_full);
          } else if (auto* x = std::get_if<BackupKV>(&a)) {
            steps << "[\"BackupKV\","; array(steps, x->node_ids); steps << ']';
          } else if (auto* x = std::get_if<UpdatePendingBackupOnNodeSplit>(&a)) {
            steps << "[\"UpdatePendingBackupOnNodeSplit\","; optional(steps, x->ack_id);
            steps << ',' << x->old_node_id << ',' << x->new_node_id << ',' << x->new_child_node_id << ']';
          } else throw std::runtime_error("unexpected insert action");
        }
        steps << "]]";
        if (step.result) break;
        step = core->resume_insert();
      }
      if (!core->end_insert().empty()) throw std::runtime_error("undrained insertion");
      steps << ']';
      const auto& r = *step.result;
      std::ostringstream out;
      out << '[' << r.prefix_len << ',' << (r.mamba_exist ? "true" : "false") << ','
          << r.last_node << ',' << (r.swa_branch_inserted ? "true" : "false") << ',';
      if (!r.adopted_ranges) out << "null";
      else {
        out << '['; bool first = true;
        for (const auto& [ct, ranges] : *r.adopted_ranges) {
          if (!first) out << ',';
          first = false; out << '[' << index_of(ct) << ",[";
          for (std::size_t i = 0; i < ranges.size(); ++i) {
            if (i) out << ',';
            out << '[' << ranges[i].first << ',' << ranges[i].second << ']';
          }
          out << "]]";
        }
        out << ']';
      }
      out << ',' << steps.str() << ']'; insertion_json = out.str();
    } else if (kind == "backup_policy") {
      auto* node = core->node_by_id(op.at("node").integer());
      core->write_through_threshold = op.at("threshold").integer();
      core->enable_hicache = op.at("hicache").boolean();
      core->is_write_back = op.at("write_back").boolean();
      core->is_host_memory_buffer_only = op.at("buffer").boolean();
      backup_state.target_node = node;
      backup_state.is_new_leaf = op.at("new_leaf").boolean();
      backup_state.total_prefix_length = op.at("offset").integer();
      backup_state.params.inserted_len = op.at("inserted").integer();
      const auto method = op.at("method").string();
      backup_decision.reset(); backup_chain.clear();
      if (method == "hit") backup_decision = core->inc_hit_count_and_check(*node);
      else if (method == "should") backup_decision = core->should_backup_after_insert(backup_state);
      else if (method == "walk") backup_chain = core->insert_backup_action(backup_state, *node).node_ids;
      else {
        std::optional<RadixNodeId> stop;
        if (!op.at("stop").is_null()) stop = op.at("stop").integer();
        backup_chain = core->build_backup_kv_action(node->id, op.at("write_back").boolean(), stop).node_ids;
      }
    } else if (kind == "walk_start") {
      walk_json = "[]";
      core->evict_device_start(static_cast<ComponentType>(op.at("ct").integer()), op.at("count").integer());
    } else if (kind == "walk_end") {
      core->evict_device_end(static_cast<ComponentType>(op.at("ct").integer()));
    } else if (kind == "queue") {
      std::vector<RadixNodeId> copied;
      for (const auto& id : op.at("copied").array()) copied.push_back(id.integer());
      walk_json = "[" + std::to_string(core->mark_write_back_queued(op.at("node").integer(), copied)) + "]";
    } else if (kind == "demote" || kind == "host_evict" || kind == "walk_next" ||
               kind == "leaf" || kind == "finish_internal" || kind == "drop") {
      BaseEvictionResult result;
      if (kind == "walk_next" || kind == "finish_internal") {
        const auto ct = static_cast<ComponentType>(op.at("ct").integer());
        Tracker tracker{};
        if (kind == "walk_next") for (std::size_t i = 0; i < op.at("tracker").array().size(); ++i)
          tracker[i] = op.at("tracker").array()[i].integer();
        auto next = kind == "walk_next" ? core->evict_device_next_node(ct, tracker) :
            core->finish_internal_component_eviction(ct, op.at("node").integer());
        std::ostringstream out;
        out << '['; optional(out, next.node_id); out << ',' << next.made_progress << ',';
        optional(out, next.mamba_backup_node_id); out << ','; optional(out, next.swa_backup_node_id);
        out << ',' << next.swa_backup_num_tokens << ']'; walk_json = out.str();
        result = std::move(next);
      } else if (kind == "leaf") {
        auto leaf = core->evict_device_leaf(op.at("node").integer(), op.at("write_back").boolean());
        std::ostringstream out;
        if (leaf.backup_kv) array(out, leaf.backup_kv->node_ids); else out << "null";
        walk_json = out.str(); result = std::move(leaf);
      } else if (kind == "drop") {
        auto drop = core->drop_subtree_no_host(op.at("node").integer());
        walk_json = drop.is_dropped ? "true" : "false"; result = std::move(drop);
      } else if (kind == "demote") result = core->demote(op.at("node").integer());
      else result = core->drive_host_eviction(static_cast<ComponentType>(op.at("ct").integer()), op.at("count").integer());
      std::ostringstream out;
      const auto frees = [&](const auto& values) {
        out << '[';
        for (std::size_t i = 0; i < values.size(); ++i) {
          if (i) out << ',';
          const auto& [ct, chunks] = values.entry(i);
          out << '[' << index_of(ct) << ",[";
          for (std::size_t j = 0; j < chunks.size(); ++j) { if (j) out << ','; array(out, chunks[j]); }
          out << "]]";
        }
        out << ']';
      };
      out << '['; frees(result.device_frees); out << ','; frees(result.host_frees);
      out << ",[";
      for (std::size_t i = 0; i < params.tree_components.size(); ++i) {
        if (i) out << ',';
        out << result.tracker[index_of(params.tree_components[i])];
      }
      out << "]]";
      eviction_json = out.str();
    } else if (kind == "touch") {
      core->node_by_id(op.at("node").integer())->last_access_time = op.at("time").integer();
    } else if (kind == "plan") {
      std::ostringstream out;
      const auto id = op.at("node").integer();
      const auto indices = [&](const HostIndices& v) { if (v) array(out, *v); else out << "null"; };
      const auto transfer = [&](const PoolTransfer& t) {
        out << '[' << json::quote_string(t.name) << ','; indices(t.host_indices);
        out << ','; indices(t.device_indices); out << ','; slots(out, t.nodes_to_load); out << ']';
      };
      ComponentTransfers extras;
      out << '[';
      if (op.at("backup").boolean()) {
        auto spec = core->build_backup_spec(id); indices(spec.first); backup_indices = spec.first; extras = std::move(spec.second); backup_plan = true;
      } else {
        std::optional<std::int32_t> request;
        if (!op.at("request").is_null()) request = op.at("request").integer();
        auto spec = core->build_load_back_spec(id, request); transfer(spec.first); load_transfer = spec.first; extras = std::move(spec.second); backup_plan = false;
      }
      saved_transfers = extras;
      out << ", [";
      bool first = true;
      for (const auto& [ct, plans] : extras) {
        if (!first) out << ',';
        first = false;
        out << '[' << index_of(ct) << ", [";
        for (std::size_t i = 0; i < plans.size(); ++i) { if (i) out << ','; transfer(plans[i]); }
        out << "]]";
      }
      out << "]]"; plan_json = out.str();
    } else if (kind == "commit") {
      const auto id = op.at("node").integer();
      I next = op.at("start").integer();
      const auto allocate = [&](std::size_t size) {
        auto v = std::make_shared<std::vector<I>>(size);
        std::iota(v->begin(), v->end(), next); next += size;
        return v;
      };
      auto primary = allocate(backup_plan ? backup_indices->size() : load_transfer.host_indices->size());
      for (auto& [_, transfers] : saved_transfers) for (auto& t : transfers) {
        if (backup_plan) { if (!t.host_indices) t.host_indices = allocate(t.device_indices->size()); }
        else if (!t.device_indices) t.device_indices = allocate(t.host_indices->size());
      }
      actions.clear();
      if (backup_plan) core->commit_backup(id, primary, saved_transfers);
      else actions = core->commit_load_back(id, primary, load_transfer, saved_transfers);
    } else if (kind == "apply_actions") {
      for (const auto& action : actions) core->component(*component_action_type(action))->apply_component_action(action);
    } else if (kind == "mark_write") {
      std::vector<RadixNodeId> nodes;
      for (const auto& n : op.at("nodes").array()) nodes.push_back(n.integer());
      marked = core->mark_write_through_pending(nodes, op.at("ack").integer());
    } else if (kind == "finish_write") {
      std::vector<RadixNodeId> nodes;
      for (const auto& n : op.at("nodes").array()) nodes.push_back(n.integer());
      core->finish_write_through(nodes, op.at("ack").integer());
    } else if (kind == "finish_load") {
      core->finish_load_back(op.at("node").integer());
    } else if (kind == "track") {
      core->update_duplicate_tracking(core->node_by_id(op.at("node").integer()));
    } else if (kind == "pending") {
      auto* n = core->node_by_id(op.at("node").integer());
      auto& pending = op.at("write").boolean() ? n->write_through_pending_id : n->load_back_pending_id;
      if (op.at("anchor").is_null()) pending.reset(); else pending = op.at("anchor").integer();
      n->write_back_queued = op.at("queued").boolean();
    } else if (kind == "match") {
      std::vector<I> key;
      for (const auto& v : op.at("key").array()) key.push_back(v.integer());
      const auto extra = op.at("extra").string();
      match = core->match_prefix({key, extra});
      if (backup_test) split_actions = match->cache_actions;
    } else if (kind == "acquire") {
      const auto id = op.at("node").integer();
      receipts[op.at("receipt").integer()] =
          (op.at("host").boolean() ? core->inc_host_lock_ref(id) : core->inc_lock_ref(id)).to_dec_params();
    } else if (kind == "release") {
      const auto& r = receipts.at(op.at("receipt").integer());
      const auto id = op.at("node").integer();
      if (op.at("host").boolean()) core->dec_host_lock_ref(id, r);
      else core->dec_lock_ref(id, r);
    } else if (kind == "insert_host") {
      core->is_write_back = op.at("write_back").boolean();
      const auto node = static_cast<RadixNodeId>(op.at("node").integer());
      const auto anchor = core->prefetch_anchor_extra_key(node);
      std::vector<std::int64_t> key, host;
      std::vector<std::string> hashes;
      for (const auto& v : op.at("key").array()) key.push_back(v.integer());
      for (const auto& v : op.at("host").array()) host.push_back(v.integer());
      for (const auto& v : op.at("hashes").array()) hashes.push_back(v.string());
      const auto extra = op.at("extra").string();
      const auto r = core->insert_host(node, key, !extra.empty(), extra, host, hashes);
      last_insert = r;
      const auto quoted = [](std::ostream& o, const std::string& v) { o << '"' << v << '"'; };
      std::ostringstream out;
      out << '[' << r.prefix_len << ',' << r.total_len << ',';
      optional(out, r.inserted_host_node);
      out << ',' << (r.host_insert_dropped ? "true" : "false") << ','
          << (r.mamba_exist ? "true" : "false") << ",[";
      for (std::size_t i = 0; i < r.cache_actions.size(); ++i) {
        const auto& a = std::get<UpdatePendingBackupOnNodeSplit>(r.cache_actions[i]);
        out << (i ? ",[" : "["); optional(out, a.ack_id);
        out << ',' << a.old_node_id << ',' << a.new_node_id << ',' << a.new_child_node_id << ']';
      }
      out << "],";
      if (anchor) quoted(out, *anchor); else out << "null";
      out << ",[";
      std::vector<RadixNodeId> ids;
      core->for_each_node([&](const auto& n) { ids.push_back(n.id); });
      std::sort(ids.begin(), ids.end());
      for (std::size_t i = 0; i < ids.size(); ++i) {
        const auto* n = core->node_by_id(ids[i]);
        out << (i ? ",[" : "[") << ids[i] << ',';
        if (!n->hash_value) out << "null";
        else {
          out << '[';
          for (std::size_t j = 0; j < n->hash_value->size(); ++j) {
            if (j) out << ',';
            quoted(out, (*n->hash_value)[j]);
          }
          out << ']';
        }
        out << ']';
      }
      out << "]]";
      host_insert_json = out.str();
    } else if (kind == "prefetch_commit") {
      // Mamba/SWA component PREFETCH commit after insert_host.
      const auto ct = op.object().contains("ct") ? static_cast<ComponentType>(op.at("ct").integer())
                                                : ComponentType::MAMBA;
      const std::string pool = ct == ComponentType::MAMBA ? "mamba" : params.swa_host_pool_name;
      PoolTransfer transfer;
      transfer.name = pool;
      transfer.hit_policy = PoolHitPolicy::TrailingPages;
      std::size_t pages = 1;
      if (!op.at("host").is_null()) {
        std::vector<std::int64_t> host;
        for (const auto& v : op.at("host").array()) host.push_back(v.integer());
        if (ct != ComponentType::MAMBA)
          pages = std::max<std::size_t>(1, host.size() / static_cast<std::size_t>(params.page_size));
        transfer.host_indices = std::make_shared<const std::vector<std::int64_t>>(std::move(host));
      }
      transfer.keys = std::vector<std::string>(pages, "__placeholder__");
      PoolTransferResult result;
      const bool has_result = !op.at("hit").is_null();
      if (has_result) result.extra_pool_hit_pages[pool] = op.at("hit").integer();
      ComponentTransfers transfers{{ct, {transfer}}};
      std::vector<CacheAction> acts;
      core->commit_hicache_transfers(static_cast<RadixNodeId>(op.at("node").integer()),
          CacheTransferPhase::PREFETCH, transfers, acts,
          PrefetchCommitArgs{&*last_insert, has_result ? &result : nullptr});
      std::ostringstream out;
      out << "[[";
      for (std::size_t i = 0; i < acts.size(); ++i) {
        out << (i ? ",[" : "[");
        if (const auto* split = std::get_if<UpdatePendingBackupOnNodeSplit>(&acts[i])) {
          out << "\"split\",";
          optional(out, split->ack_id);
          out << ',' << split->old_node_id << ',' << split->new_node_id << ',' << split->new_child_node_id;
        } else {
          const auto& slot = std::get<FreeComponentHostSlot>(acts[i]);
          for (std::size_t j = 0; j < slot.host_indices.size(); ++j) {
            if (j) out << ',';
            // An empty slot list prints as null (no staging was allocated).
            if (slot.host_indices[j].empty()) out << "null"; else array(out, slot.host_indices[j]);
          }
        }
        out << ']';
      }
      out << "]," << (last_insert->mamba_exist ? "true" : "false") << ']';
      prefetch_commit_json = out.str();
    } else if (kind == "split") {
      split_actions.clear();
      core->split_node(core->node_by_id(op.at("node").integer()), op.at("length").integer(), &split_actions);
    } else if (kind == "materialize") {
      const auto ct = static_cast<ComponentType>(op.at("ct").integer());
      auto* n = core->node_by_id(op.at("node").integer());
      IndexTensor value(ct == ComponentType::MAMBA ? 1 : n->key.size(), 999);
      core->set_component_device_value(n->id, ct, std::move(value));
    } else throw std::runtime_error("unknown operation");
  }
  void dump(std::ostream& out, bool error) const {
    out << "{\"error\":" << (error ? "true" : "false") << ",\"nodes\":[";
    std::vector<RadixNodeId> ids;
    core->for_each_node([&](const auto& n) { ids.push_back(n.id); });
    std::sort(ids.begin(), ids.end());
    bool first = true;
    for (auto id : ids) {
      if (!first) out << ',';
      first = false;
      const auto* n = core->node_by_id(id);
      out << '[' << id << ',' << (n->parent ? n->parent->id : 0) << ',';
      array(out, n->key);
      out << ',' << core->is_device_leaf(n) << ',' << core->is_host_leaf(n) << ", [";
      for (std::size_t i = 0; i < params.tree_components.size(); ++i) {
        if (i) out << ',';
        const auto& cd = n->component(params.tree_components[i]);
        out << '['; slots(out, cd.value); out << ','; slots(out, cd.host_value);
        out << ',' << cd.lock_ref << ',' << cd.host_lock_ref << ',';
        optional(out, cd.uuid); out << ','; optional(out, cd.host_uuid); out << ']';
      }
      out << "]]";
    }
    out << "],\"lru\":[";
    for (std::size_t i = 0; i < params.tree_components.size(); ++i) {
      if (i) out << ',';
      const auto ct = params.tree_components[i];
      const auto& dl = core->lru_list(ct); const auto& hl = core->host_lru_list(ct);
      out << '['; array(out, dl.mru_order()); out << ','; array(out, hl.mru_order());
      out << ',' << (dl.get_lru_no_lock() ? dl.get_lru_no_lock()->id : 0)
          << ',' << (hl.get_lru_no_host_lock() ? hl.get_lru_no_host_lock()->id : 0) << ']';
    }
    out << "],\"sizes\":[";
    for (std::size_t i = 0; i < params.tree_components.size(); ++i) {
      if (i) out << ',';
      const auto ct = params.tree_components[i];
      out << '[' << core->component_evictable_size(ct) << ',' << core->component_protected_size(ct) << ']';
    }
    out << "],\"receipts\":["; first = true;
    for (const auto& [id, r] : receipts) {
      if (!first) out << ',';
      first = false;
      out << '[' << id << ',' << *r.node_id << ','; optional(out, r.swa_uuid_for_lock);
      out << ", [";
      for (std::size_t i = 0; i < params.tree_components.size(); ++i) {
        if (i) out << ',';
        auto& u = r.component_host_lock_uuids[index_of(params.tree_components[i])];
        if (!u) out << "[]";
        else { out << '['; optional(out, *u); out << ']'; }
      }
      out << "]]";
    }
    out << ']';
    if (match) {
      const auto& r = *match;
      out << ",\"match\":["; array(out, r.device_indices);
      out << ',' << r.last_node << ',' << r.last_host_node << ',' << r.best_match_node << ',';
      optional(out, r.last_visited_node_id);
      out << ',' << r.full_kv_hit_length << ',' << r.host_hit_length << ',' << r.mamba_host_hit_length << ',';
      array(out, std::vector<I>(r.window_host_hit_lengths.begin(), r.window_host_hit_lengths.end()));
      out << ','; optional(out, r.mamba_branching_seqlen);
      out << ','; optional(out, r.swa_branching_seqlen); out << ']';
    }
    if (commit_test) {
      out << ",\"pending\":[";
      for (std::size_t i = 0; i < ids.size(); ++i) {
        if (i) out << ',';
        const auto* n = core->node_by_id(ids[i]);
        out << '[' << n->id << ','; optional(out, n->load_back_pending_id);
        out << ','; optional(out, n->write_through_pending_id);
        out << ',' << n->write_back_queued << ']';
      }
      out << "],\"duplicates\":[";
      bool first = true;
      for (auto id : core->full_host_duplicates()) { if (!first) out << ','; first = false; out << id; }
      out << "],\"marked\":"; array(out, marked);
      out << ",\"mappings\":[";
      for (std::size_t i = 0; i < mappings.size(); ++i) {
        if (i) out << ',';
        out << '['; array(out, mappings[i].first); out << ','; array(out, mappings[i].second); out << ']';
      }
      out << "],\"actions\":[";
      for (std::size_t i = 0; i < actions.size(); ++i) {
        if (i) out << ',';
        const auto& m = std::get<RebuildFullToSWAMapping>(actions[i]);
        out << '[' << index_of(m.component_type) << ",[";
        for (std::size_t j = 0; j < m.full_indices.size(); ++j) { if (j) out << ','; array(out, m.full_indices[j]); }
        out << "],[";
        for (std::size_t j = 0; j < m.swa_indices.size(); ++j) { if (j) out << ','; array(out, m.swa_indices[j]); }
        out << "]]";
      }
      out << ']';
    }
    if (insert_test) out << ",\"insertion\":" << insertion_json;
    if (prefetch_test) out << ",\"host_insert\":" << host_insert_json;
    if (prefetch_test) out << ",\"prefetch_commit\":" << prefetch_commit_json;
    if (backup_test) {
      out << ",\"backup_policy\":[";
      optional(out, backup_decision); out << ','; array(out, backup_chain);
      out << ','; optional(out, backup_state.backup_chain_tail); out << "],\"hits\":[";
      for (std::size_t i = 0; i < ids.size(); ++i) {
        if (i) out << ',';
        out << '[' << ids[i] << ',' << core->node_by_id(ids[i])->hit_count << ']';
      }
      out << "],\"split_actions\":[";
      for (std::size_t i = 0; i < split_actions.size(); ++i) {
        if (i) out << ',';
        const auto& a = std::get<UpdatePendingBackupOnNodeSplit>(split_actions[i]);
        out << '['; optional(out, a.ack_id);
        out << ',' << a.old_node_id << ',' << a.new_node_id << ',' << a.new_child_node_id << ']';
      }
      out << ']';
    }
    if (eviction_test) {
      out << ",\"eviction\":" << eviction_json;
      out << ",\"digest\":" << core->write_back_duplicate_reclaim_digest;
    }
    if (!walk_json.empty()) out << ",\"walk\":" << walk_json;
    if (!plan_json.empty()) out << ",\"plan\":" << plan_json;
    out << '}';
  }
};
// Exercise real insert barriers and split publication with finished host slot
// reservations. No DMA completion is simulated or treated as qualification.
void insert_backup_smoke() {
  const auto require = [](bool ok) {
    if (!ok) throw std::runtime_error("insert backup barrier mismatch");
  };
  for (I page : {1, 2, 4}) for (I threshold : {1, 2, 256}) {
    CacheInitParams params;
    params.page_size = page; params.tree_components = {ComponentType::FULL};
    UnifiedRadixCache cache({}, params);
    FullComponent full(cache, params);
    UnifiedTreeCore core(params, {&full});
    core.enable_hicache = true; core.write_through_threshold = threshold;
    std::vector<std::pair<std::vector<RadixNodeId>, bool>> backups;
    std::vector<CacheAction> splits;
    const auto insert = [&](I length, I inserted) {
      std::vector<I> key(length); std::iota(key.begin(), key.end(), 1);
      IndexTensor value(key.begin(), key.end());
      InsertParams p; p.key = key; p.value = value; p.inserted_len = inserted;
      auto step = core.begin_insert(p);
      for (;;) {
        for (const auto& a : step.actions) {
          if (const auto* b = std::get_if<BackupKV>(&a)) {
            backups.emplace_back(b->node_ids, step.result.has_value());
            for (auto id : b->node_ids) {
              auto [device, extras] = core.build_backup_spec(id);
              if (!device->empty()) {
                core.commit_backup(id, device, extras);
                const std::vector<RadixNodeId> published{id};
                (void)core.mark_write_through_pending(published, id);
              }
            }
          } else if (std::holds_alternative<UpdatePendingBackupOnNodeSplit>(a)) {
            splits.push_back(a);
          }
        }
        if (step.result) break;
        step = core.resume_insert();
      }
      require(core.end_insert().empty());
    };
    insert(4*page, 0);
    require(backups.size() == (threshold == 1 ? 1u : 0u));
    if (threshold == 1) require(backups[0].second);
    backups.clear();
    insert(8*page, 0);
    if (threshold == 1) {
      require(backups.size() == 1 && backups[0].first == std::vector<RadixNodeId>{3});
      require(backups[0].second);
    } else if (threshold == 2) {
      require(backups.size() == 1 && backups[0].first == std::vector<RadixNodeId>{2});
      require(!backups[0].second);  // walk barrier, before creating the new tail
    } else require(backups.empty());
    backups.clear();
    const auto head_hits = core.node_by_id(2)->hit_count;
    const auto tail_hits = core.node_by_id(3)->hit_count;
    insert(8*page, 8*page);
    require(backups.empty() && core.node_by_id(2)->hit_count == head_hits &&
            core.node_by_id(3)->hit_count == tail_hits);
    insert(8*page, 0);
    if (threshold == 2) {
      require(backups.size() == 1 && backups[0].first == std::vector<RadixNodeId>{3});
      require(!backups[0].second);
    } else require(backups.empty());
    // A pending write split by insertion precedes the deferred duplicate free.
    insert(6*page, 8*page);
    require(splits.size() == (threshold < 256 ? 1u : 0u));
    if (!splits.empty()) {
      const auto& a = std::get<UpdatePendingBackupOnNodeSplit>(splits[0]);
      require(a.ack_id == 3 && a.old_node_id == 3 && a.new_node_id == 4 && a.new_child_node_id == 3);
    }
    // A second split from matching travels through the match's cache_actions.
    std::vector<I> key(5*page); std::iota(key.begin(), key.end(), 1);
    auto match = core.match_prefix({key, {}});
    require(match.cache_actions.size() == (threshold < 256 ? 1u : 0u));
  }
}
int main(int argc, char** argv) {
  try {
    if (argc == 2 && std::string(argv[1]) == "--insert-smoke") {
      insert_backup_smoke();
      std::cout << "insert backup barriers pass\n";
      return 0;
    }
    std::unique_ptr<Fixture> fixture;
    std::string line;
    while (std::getline(std::cin, line)) {
      auto op = json::parse(line);
      bool error = false;
      if (op.at("op").string() == "init") fixture = std::make_unique<Fixture>(op);
      else try { fixture->apply(op); } catch (const std::logic_error&) { error = true; }
      fixture->dump(std::cout, error); std::cout << '\n';
    }
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
