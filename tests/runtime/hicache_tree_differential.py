"""Host lock/split/LRU contracts on finished tree payload descriptors.

Runs SGLang's tree methods, unchanged and hash-checked, including host-aware
matching with --match, L2 plans with --transfer, commits/acks with --commit, host
eviction with --evict, insertion backup policy with --backup and fresh insertion
with --insert.
Allocated slots are fixture inputs; DMA, eviction policy, scheduler and model
execution are not simulated or qualified.
"""
from __future__ import annotations
import ast
from collections import defaultdict
import heapq
import dataclasses
import hashlib
from array import array
from enum import Enum, IntFlag, auto
from typing import NamedTuple
from types import MappingProxyType
import itertools
import json
import os
from pathlib import Path
import random
import subprocess
import sys

SOURCES = {
    "unified_cache/unified_tree_core_interface.py": "fd76cdf88a37821ce5d99cf4b2f0decf870a857b4f9b41f0c2bd1736081e84a7",
    "unified_cache/cache_action.py": "383fee2f7d2d6dc3d3d0e9b0b5185060492c2d085ce512f77b007b3803bd6fe2",
    "hicache_storage.py": "ad8d92aa8bd6a8352293b77b4bce63b79d0d06889cb90024677c32e644b7a8ad",
    "unified_cache/components/base.py": "487132870ec7784f28b486c8da05e720f8c7f5f9933709a4a37832245f516dc0",
    "radix_cache.py": "221c4fec25357dc351acd9c73f1f26229432110c4f8eaaf82b6c69a99973997b",
    "utils.py": "5139f6708ef2c34e40ee467682fbea86d0f84effed9854551dc30f52172fe8e8",

    "unified_cache/unified_tree_core.py": "9083c5918731b00644cff73eabb656b46cf9acf2c0b237f997220b53d481c583",
    "unified_cache/components/full.py": "8610595d621f6cb9bef86a2cbf0a41aeb4948d8de5708ed70896a11f7696bbf0",
    "unified_cache/components/swa.py": "4800aba7726ee9bdecf63d92331d47209439d2d3a8e7b4db4f870ab66a41aa48",
    "unified_cache/components/mamba.py": "b51f7c83cd18c2a5585563867e3d5b7914b6e9fb6ac425710e5b27bd110fef91",
}


def main():
    venv = os.environ.get("QVAC_GRID_TEST_UPSTREAM_VENV")
    python = str(Path(venv, "bin/python")) if venv else None
    if python and not Path(python).is_file():
        print("QVAC_GRID_TEST_SKIPPED: T Python missing")
        return 77
    if venv and Path(sys.prefix).resolve() != Path(venv).resolve():
        os.execv(python, [python, *sys.argv])
    root = os.environ.get("QVAC_GRID_TEST_UPSTREAM_SOURCE")
    if not root or not all((Path(root) / "python/sglang/srt/mem_cache" / f).is_file() for f in SOURCES):
        print("QVAC_GRID_TEST_SKIPPED: T sources missing")
        return 77
    try:
        import torch
        import msgspec
    except ImportError:
        print("QVAC_GRID_TEST_SKIPPED: CPU torch/msgspec missing")
        return 77
    from types import SimpleNamespace as NS
    insert_mode = "--insert" in sys.argv
    backup_mode = "--backup" in sys.argv
    writeback_mode = "--writeback" in sys.argv
    eviction_mode = "--evict" in sys.argv or writeback_mode
    prefetch_mode = "--prefetch" in sys.argv
    commit_mode = "--commit" in sys.argv or eviction_mode or insert_mode or prefetch_mode
    plan_mode = "--transfer" in sys.argv
    match_mode = "--match" in sys.argv or plan_mode or commit_mode or backup_mode

    class Node:
        def __init__(self, types, nid=0):
            self.id, self.parent, self.key, self.children = nid, None, [], {}
            self.component_data = [NS(value=None, host_value=None, lock_ref=0,
                                      host_lock_ref=0, metadata={}, session_ref=0,
                                      session_ids=None) for _ in range(4)]
            self.lru_prev, self.lru_next = [None]*8, [None]*8
            self.priority = self.hit_count = 0
            self.external_cache_stored = False
            self.last_access_time = self.creation_time = 0
            self.rotation_base = self.load_back_pending_id = None
            self.write_through_pending_id = None
            self.hash_value = self.event_hash_value = None
            self.write_back_queued = False

        @property
        def evicted(self):
            return self.parent is not None and self.component_data[0].value is None

        @property
        def backuped(self):
            return self.component_data[0].host_value is not None

    # Receipt data objects use the hash-checked source methods too.
    base = Path(root) / "python/sglang/srt/mem_cache/base_prefix_cache.py"
    raw = base.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == BASE_HASH
    ns = dict(dataclasses=dataclasses, dataclass=dataclasses.dataclass, UnifiedTreeNode=Node, BASE_COMPONENT_TYPE=0,
              Enum=Enum, IntFlag=IntFlag, auto=auto, NamedTuple=NamedTuple, MappingProxyType=MappingProxyType,
              array=array, torch=torch, msgspec=msgspec, ComponentType=NS(FULL=0, SWA=1, MAMBA=2),
              _LAST_ACCESS_TIME_COUNTER_FLOAT=0.0,
              lru_pointer_slot=lambda ct, types, host: ct + (4 if host else 0))
    nodes = ast.parse("from __future__ import annotations").body
    nodes += [n for n in ast.parse(raw).body if getattr(n, "name", None) in
              {"IncLockRefResult", "DecLockRefParams", "DecLockRefResult", "MatchResult", "InsertParams", "InsertResult"}]
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(base), "exec"), ns)
    uuid = 1

    def next_uuid(ct):
        nonlocal uuid
        uuid += 1
        return uuid

    ns["defaultdict"], ns["heapq"] = defaultdict, heapq
    ns["_RECLAIM_DIGEST_MASK"] = (1 << 42) - 1
    ns["envs"] = NS(SGLANG_HICACHE_SKIP_HOST_DUPLICATE_RECLAIM=NS(get=lambda: False))
    ns["next_component_uuid"] = next_uuid
    ns["UpdatePendingBackupOnNodeSplit"] = lambda **kw: NS(**kw)
    ns.update(TREE_STATE="state", TREE_WINDOW="window")
    ns["StorageMedium"] = NS(CPU="cpu", GPU="gpu")
    ns["logger"] = NS(info=lambda *a, **kw: None, warning=lambda *a, **kw: None)
    methods = {"acquire_component_lock", "release_component_lock", "redistribute_on_node_split",
               "create_match_validator", "finalize_match_result_in_tree_core", "refresh_lru",
               "_mamba_host_only_checkpoint", "build_hicache_transfers", "needs_incremental_backup",
               "evict_component", "drive_host_eviction", "eviction_priority",
               "_evict_device_start", "_evict_device_next_node", "_evict_device_end",
               "commit_hicache_transfer", "apply_component_action", "_collect_unbacked_swa_nodes", "_collect_unbacked_swa_nodes_in_window"}
    insert_methods = {"update_component_on_insert_overlap", "recover_after_unevict",
                      "commit_insert_component_data", "_segments", "_clip_to_window",
                      "_publish_window", "_recover_from_incoming", "_populate_range",
                      "_maybe_split_leaf_for_swa_lock", "_emit_excess_path_states_eviction"}
    if insert_mode: methods |= insert_methods
    action_classes = {"ComponentAction", "FreeComponentDeviceSlot", "FreeComponentHostSlot", "RebuildFullToSWAMapping", "BackupKV"}
    if insert_mode:
        action_classes |= {"FreeDeviceKV", "FreeDeviceKVFullOnly", "SWARebuild",
                           "RecoverSWAWithLockedFull", "UpdatePendingBackupOnNodeSplit"}
    result_classes = {"BaseEvictionResult", "DemoteResult", "DriveHostEvictionResult", "EvictDeviceNextNodeResult", "EvictDeviceLeafResult", "DropSubtreeNoHostResult"}
    selection = {**{name: None for name in result_classes},**{name: None for name in action_classes},
        "UnifiedTreeCore": {"slot_id", "inc_host_lock_ref", "dec_host_lock_ref", "_release_components",
                            "_assert_receipt_anchor", "_update_evictable_leaf_sets",
                            "_is_device_leaf", "_is_host_leaf", "set_component_device_value",
                            "match_prefix", "_match_prefix_helper", "_create_match_validators",
                            "_match_post_processor", "_device_prefix_covered_by_match",
                            "_split_node", "_for_each_component_lru", "_update_duplicate_tracking",
                            "_is_settled_full_host_duplicate", "_is_full_host_value_settled",
                            "build_backup_spec", "_build_backup_spec", "build_load_back_spec",
                            "_is_round_write_pending", "commit_hicache_transfers", "commit_backup",
                            "commit_load_back", "finish_load_back", "mark_write_through_pending",
                            "finish_write_through", "_depth_from_root", "demote", "_demote",
                            "drive_host_eviction", "_reclaim_full_host_duplicates",
                            "_can_reclaim_full_host_duplicate", "_release_full_host_duplicate",
                            "_evict_host_leaf", "_cascade_evict", "_is_cascade_evict_leaf",
                            "_should_cascade_evict_component", "_remove_leaf_from_parent",
                            "_evict_component_and_detach_lru", "_iteratively_delete_tombstone_leaf",
                            "_iteratively_delete_tombstone_ancestors", "_is_device_walk_candidate",
                            "_is_evictable_after_queued_children", "_inc_hit_count_and_check",
                            "_should_backup_after_insert", "_needs_incremental_component_backup",
                            "_insert_backup_action", "_build_backup_kv_action",
                            "evict_device_start", "evict_device_next_node", "evict_device_end",
                            "finish_mamba_state_eviction", "finish_swa_state_eviction",
                            "_finish_internal_component_eviction", "mark_write_back_queued",
                            "evict_device_leaf", "drop_subtree_no_host", "_delete_unbacked_device_leaf",
                            "_release_all_component_layers", "_begin_tracking_unbacked_tokens", "_finish_tracking_unbacked_tokens"},
        "UnifiedLRUList": None,
        "InternalStateBackup": None,
        "TreeComponent": {"node_has_component_data", "has_host_value_only", "needs_incremental_backup", "eviction_priority", "evict_device_start", "evict_device_next_node", "evict_device_end"},
        "LRURefreshPhase": None, "EvictLayer": None, "RadixKey": None,
        "CacheTransferPhase": None, "PoolTransfer": None, "PoolName": None, "PoolHitPolicy": None,
        "FullComponent": methods,
        "SWAComponent": methods,
        "MambaComponent": methods,
    }
    if insert_mode:
        selection.update({name: None for name in ("_InsertPhase", "_InsertWalkState", "InsertStepResult")})
        selection["TreeComponent"] |= insert_methods | {"refresh_lru"}
        selection["UnifiedTreeCore"] |= {
            "begin_insert", "resume_insert", "end_insert", "_advance_insert", "_touch_node",
            "_is_deferrable_action", "_insert_walk_step", "_insert_overlap_step",
            "_finish_insert_walk_node", "_insert_commit_step", "_insert_tail_step",
            "_unevict_node_on_insert", "_add_new_node"}
    if prefetch_mode:
        # insert_host: a storage-fetched host-only path below an anchor.
        selection["UnifiedTreeCore"] |= {"insert_host", "_touch_node", "prefetch_anchor_info"}
        selection["TreeComponent"] |= {"refresh_lru"}
        # The SWA PREFETCH commit (split at the buffer edge, fill, release).
        selection["SWAComponent"] = methods | {"_commit_prefetch", "_attach_swa_host_value",
                                               "_release_swa_host"}
    for source, digest in SOURCES.items():
        raw = (Path(root) / "python/sglang/srt/mem_cache" / source).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == digest, source
        for cls in ast.parse(raw).body:
            if isinstance(cls, ast.FunctionDef) and cls.name in {
                "branching_checkpoint_depth", "split_node_hash_value", "get_and_increase_time_counter", "host_pool_name"}:
                pass
            elif isinstance(cls, ast.ClassDef) and cls.name in selection:
                if cls.name not in action_classes | result_classes and cls.name not in {"EvictLayer", "LRURefreshPhase", "CacheTransferPhase", "PoolTransfer", "PoolName", "PoolHitPolicy", "InternalStateBackup", "_InsertPhase", "_InsertWalkState", "InsertStepResult"}:
                    cls.bases, cls.decorator_list = [], []
                if selection[cls.name] is not None:
                    cls.body = [m for m in cls.body if getattr(m, "name", None) in selection[cls.name]]
            else:
                continue
            body = ast.parse("from __future__ import annotations").body + [cls]
            exec(compile(ast.fix_missing_locations(ast.Module(body=body, type_ignores=[])),
                         source, "exec"), ns)
    if insert_mode:
        for name in ("FullComponent", "SWAComponent", "MambaComponent"):
            for method in insert_methods | {"refresh_lru"}:
                if not hasattr(ns[name], method) and hasattr(ns["TreeComponent"], method):
                    setattr(ns[name], method, getattr(ns["TreeComponent"], method))
    for name in ("FullComponent", "SWAComponent", "MambaComponent"):
        for method in ("node_has_component_data", "has_host_value_only", "needs_incremental_backup", "eviction_priority", "evict_device_start", "evict_device_next_node", "evict_device_end"):
            if not hasattr(ns[name], method):
                setattr(ns[name], method, getattr(ns["TreeComponent"], method))
    ops, expected = [], []
    core, types, receipts, match, plan = None, None, None, None, None
    saved, actions, marked, mappings = None, [], [], []
    backup_state, backup_decision, backup_chain, split_actions = None, None, [], []
    eviction = [[], [], []]
    walk = None
    has_walk = False
    insertion = None
    host_insert, host_insert_test = None, False
    prefetch_commit, last_insert = None, None

    def snapshot(error):
        def data(v):
            return v.tolist() if isinstance(v, torch.Tensor) else v

        def order(lru):
            r, n = [], lru.head.lru_next[lru._pt]
            while n is not lru.tail:
                r.append(n.id)
                n = n.lru_next[lru._pt]
            return r

        state = dict(error=error, nodes=[
            [n.id, n.parent.id if n.parent else 0, list(n.key),
             int(core._is_device_leaf(n)), int(core._is_host_leaf(n)),
             [[data(n.component_data[c].value), data(n.component_data[c].host_value),
               n.component_data[c].lock_ref, n.component_data[c].host_lock_ref,
               n.component_data[c].metadata.get("uuid"), n.component_data[c].metadata.get("host_uuid")]
              for c in types]] for _, n in sorted(core._node_arena.items())],
            lru=[[order(core.lru_lists[c]), order(core.host_lru_lists[c]),
                  (core.lru_lists[c].get_lru_no_lock() or NS(id=0)).id,
                  (core.host_lru_lists[c].get_lru_no_host_lock() or NS(id=0)).id] for c in types],
            sizes=[[core.component_evictable_size_[c], core.component_protected_size_[c]] for c in types],
            receipts=[[i, r.node_id, r.component_lock_uuids.get(1),
                       [[r.component_host_lock_uuids[c]] if c in r.component_host_lock_uuids else []
                        for c in types]] for i, r in sorted(receipts.items())])
        if insert_mode: state["insertion"] = insertion
        if host_insert_test: state["host_insert"] = host_insert
        if host_insert_test: state["prefetch_commit"] = prefetch_commit
        if match is not None:
            # The match gives a length/anchor; the native result also carries the
            # device indices, so materialize them.
            chunks, node = [], core.node_by_id(match.last_device_node)
            while node is not core.root_node:
                assert node.component_data[0].value is not None
                chunks.append(node.component_data[0].value.tolist())
                node = node.parent
            indices = [i for chunk in reversed(chunks) for i in chunk]
            assert len(indices) == match.device_prefix_len
            state["match"] = [indices, match.last_device_node, match.last_host_node,
                match.best_match_node, match.last_visited_node_id, match.full_kv_hit_length,
                match.host_hit_length, match.mamba_host_hit_length,
                [match.window_host_hit_lengths.get(c, 0) for c in range(4)],
                match.mamba_branching_seqlen, match.swa_branching_seqlen]
        if commit_mode:
            state["pending"] = [[n.id, n.load_back_pending_id, n.write_through_pending_id,
                                  int(n.write_back_queued)] for _, n in sorted(core._node_arena.items())]
            state["duplicates"] = list(core.full_host_duplicates)
            state["marked"] = marked
            state["mappings"] = [[list(f), list(w)] for f, w in mappings]
            state["actions"] = [[a.component_type, [data(x) for x in a.full_indices],
                                 [data(x) for x in a.swa_indices]] for a in actions]
        if backup_mode:
            state["backup_policy"] = [backup_decision, backup_chain, backup_state.backup_chain_tail]
            state["hits"] = [[n.id, n.hit_count] for _, n in sorted(core._node_arena.items())]
            state["split_actions"] = [[a.ack_id, a.old_node_id, a.new_node_id, a.new_child_node_id] for a in split_actions]
        if eviction_mode:
            state["eviction"] = eviction
            state["digest"] = core.write_back_duplicate_reclaim_digest
        if has_walk: state["walk"] = walk
        if plan is not None: state["plan"] = plan
        return state

    def run(op):
        nonlocal core, types, receipts, uuid, match, plan, saved, actions, marked, mappings, eviction
        nonlocal backup_state, backup_decision, backup_chain, split_actions, walk, has_walk, insertion
        nonlocal host_insert, host_insert_test, prefetch_commit, last_insert
        ops.append(op)
        error = False
        try:
            if op["op"] == "init":
                types, receipts, uuid, match, plan = op["types"], {}, 1, None, None
                saved, actions, marked, mappings = None, [], [], []
                insertion = host_insert = prefetch_commit = last_insert = None
                host_insert_test = op.get("prefetch_test", False)
                backup_state = NS(backup_chain_tail=None)
                backup_decision, backup_chain, split_actions = None, [], []
                core = ns["UnifiedTreeCore"]()
                core.enable_external_cache_linker = False
                core.enable_storage = False
                core._ongoing_insert_walk_state = None
                core._independent_windows = False
                core.write_through_threshold = 2
                core._family_slot_ids = {k: c for k, c in (("window", 1), ("state", 2)) if c in types}
                eviction = [[], [], []]
                core.kv_events = NS(record_store=lambda *a, **kw: None, record_remove=lambda *a, **kw: None)
                core._is_tracking_unbacked_tokens = False
                core._tracked_unbacked_tokens = 0
                core.enable_session_radix_cache = False
                core._write_back_queued_count = 0
                core._pending_internal_evictions = {}
                walk, has_walk = None, False
                core.write_back_duplicate_reclaim_digest = 0
                core._unregister_node = lambda n: core._node_arena.pop(n.id)
                core.root_node = Node(types, 1)
                core.root_node.component_data[0].value = []
                core.root_node.hash_value = []
                for c in types:
                    core.root_node.component_data[c].lock_ref = 1
                core._node_arena = {1: core.root_node}
                core.node_by_id = lambda nid: core._node_arena[nid]
                core.is_write_back = op["write_back"]
                core.joint_lru = None
                core.component_types = types
                core.page_size = op["page"]
                core.enable_hicache = op.get("hicache", False)
                core.has_swa_host_pool = op.get("swa_pool", True)
                core.is_eagle = core.tlru_bookkeeping = False
                core.is_host_memory_buffer_only = op.get("buffer", False)
                core.full_host_duplicates = {}
                core._empty_match_result = ns["MatchResult"](0, 1, 1, 1)
                def new_node(priority=0):
                    n = Node(types, max(core._node_arena)+1)
                    n.priority = priority
                    core._node_arena[n.id] = n
                    return n
                core._new_node = new_node
                core.component_evictable_size_ = {c: 0 for c in types}
                core.component_protected_size_ = {c: 0 for c in types}
                core.evictable_device_leaves, core.evictable_host_leaves = set(), set()
                core.lru_lists = {c: ns["UnifiedLRUList"](c, types) for c in types}
                core.host_lru_lists = {c: ns["UnifiedLRUList"](c, types, True) for c in types}
                core.components = []
                core.components_by_type = {}
                for c in types:
                    comp = ns[["FullComponent", "SWAComponent", "MambaComponent"][c]]()
                    comp.component_type, comp.tree_core = c, core
                    comp.sliding_window_size = op["window"]
                    comp.gates_prefix_match = True
                    comp.pool_name = op.get("pool_name", "swa")
                    comp._unified_allocator = lambda: None
                    comp.storage_and_sub_pool = lambda: (NS(bind_window=lambda sub, f, w:
                        mappings.append([f.tolist(), w.tolist()])), "window")
                    comp.host_only_checkpoint = op.get("host_only", False)
                    comp.mamba_checkpoint_grid = op["page"]
                    comp.mamba_max_states_per_path = -1
                    comp.collapses_leaves = lambda: True
                    comp._evict_device_collapse_leaves = True
                    comp._independent = False
                    comp.is_evict_device_ongoing = False
                    comp.discard_deleted_session_leaf = lambda n: None
                    comp._ensure_eviction_strategy = lambda: None
                    comp.session_ref_eviction_strategy = lambda n: (False, 0, n.last_access_time)
                    comp.reclaimable_value_len = lambda n, c=c: len(n.component_data[c].value)
                    core.components.append(comp)
                    core.components_by_type[c] = comp
                edge = op["page"] * 4
                for nid in (2, 3, 4):
                    n = Node(types, nid)
                    n.parent = core._node_arena[nid-1]
                    n.key = list(range(1+(nid-2)*edge, 1+(nid-1)*edge))
                    n.parent.children[n.key[0]] = n
                    core._node_arena[nid] = n
                    for c in types:
                        cd = n.component_data[c]
                        size = 1 if c == 2 else edge
                        d, h = op["data"][nid-2][c]
                        if d:
                            cd.value = torch.arange(100*nid+10*c, 100*nid+10*c+size)
                            core.component_evictable_size_[c] += size
                            if c:
                                core.lru_lists[c].insert_mru(n)
                        if h:
                            cd.host_value = torch.arange(2**34+100*nid+10*c, 2**34+100*nid+10*c+size)
                            if c and not d:
                                core.host_lru_lists[c].insert_mru(n)
                if match_mode:
                    for n in core._node_arena.values():
                        n.key = ns["RadixKey"](array("q", n.key))
                    # Re-key only after every payload has its actual RadixKey.
                    for n in core._node_arena.values():
                        n.children = {child.key.child_key(core.page_size): child for child in n.children.values()}
                for n in core._node_arena.values():
                    core._update_evictable_leaf_sets(n)
            elif op["op"] == "insert":
                match = None
                core.write_through_threshold = op["threshold"]
                params = ns["InsertParams"](
                    key=ns["RadixKey"](array("q", op["key"])),
                    value=torch.tensor(op["value"], dtype=torch.int32),
                    mamba_value=torch.tensor([op["mamba"]], dtype=torch.int32),
                    prev_prefix_len=op["prev"], inserted_len=op["inserted"],
                    track_adopted_ranges=op["track"], component_evicted_seqlens={1: op["floor"]})
                step = core.begin_insert(params)
                steps = []
                while True:
                    trace = []
                    for a in step.actions:
                        name = type(a).__name__
                        if name in ("FreeDeviceKV", "FreeDeviceKVFullOnly"):
                            trace.append([name, [x.tolist() for x in a.indices]])
                        elif name == "SWARebuild":
                            trace.append([name, a.node_id, a.source_value.tolist()])
                            core.set_component_device_value(a.node_id, 1, a.source_value.clone())
                        elif name == "RecoverSWAWithLockedFull":
                            trace.append([name, a.node_id, a.kept_full.tolist(), a.incoming_full.tolist()])
                            core.set_component_device_value(a.node_id, 1, a.incoming_full.clone())
                        elif name == "BackupKV": trace.append([name, a.node_ids])
                        elif name == "UpdatePendingBackupOnNodeSplit":
                            trace.append([name, a.ack_id, a.old_node_id, a.new_node_id, a.new_child_node_id])
                        else: raise RuntimeError(name)
                    steps.append([step.result is not None, trace])
                    if step.result is not None: break
                    step = core.resume_insert()
                assert not core.end_insert()
                r = step.result
                ranges = None if r.adopted_ranges is None else [[c, [list(x) for x in v]] for c, v in sorted(r.adopted_ranges.items())]
                insertion = [r.prefix_len, r.mamba_exist, r.last_device_node, r.swa_branch_inserted, ranges, steps]
            elif op["op"] == "insert_host":
                core.is_write_back = op["write_back"]
                anchor = core.prefetch_anchor_info(op["node"])
                r = last_insert = core.insert_host(op["node"], ns["RadixKey"](array("q", op["key"]), op["extra"] or None),
                                     torch.tensor(op["host"], dtype=torch.int64), list(op["hashes"]))
                host_insert = [r.prefix_len, r.total_len, r.inserted_host_node, r.host_insert_dropped,
                               r.mamba_exist, [[a.ack_id, a.old_node_id, a.new_node_id, a.new_child_node_id]
                                               for a in r.cache_actions], anchor[0],
                               [[n.id, n.hash_value] for _, n in sorted(core._node_arena.items())]]
            elif op["op"] == "prefetch_commit":
                # Mamba/SWA PREFETCH commit after insert_host.
                ct = op.get("ct", 2)
                pool = "mamba" if ct == 2 else op.get("pool_name", "swa")
                pages = 1 if ct == 2 or op["host"] is None else max(1, len(op["host"]) // core.page_size)
                xfer = ns["PoolTransfer"](name=pool, keys=["__placeholder__"] * pages,
                                          hit_policy=ns["PoolHitPolicy"].TRAILING_PAGES,
                                          host_indices=None if op["host"] is None else torch.tensor(op["host"], dtype=torch.int64))
                result = None if op["hit"] is None else NS(extra_pool_hit_pages={pool: op["hit"]})
                acts = []
                core.commit_hicache_transfers(op["node"], ns["CacheTransferPhase"].PREFETCH, {ct: [xfer]},
                                              cache_actions=acts, insert_result=last_insert, pool_storage_result=result)
                prefetch_commit = [[[None if h is None else h.tolist() for h in a.host_indices]
                                    if hasattr(a, "host_indices") else
                                    ["split", a.ack_id, a.old_node_id, a.new_node_id, a.new_child_node_id]
                                    for a in acts], last_insert.mamba_exist]
            elif op["op"] == "backup_policy":
                node = core.node_by_id(op["node"])
                core.write_through_threshold, core.enable_hicache = op["threshold"], op["hicache"]
                core.is_write_back, core.is_host_memory_buffer_only = op["write_back"], op["buffer"]
                backup_state.target_node, backup_state.is_new_leaf = node, op["new_leaf"]
                backup_state.total_prefix_length = op["offset"]
                backup_state.params = NS(inserted_len=op["inserted"])
                backup_decision, backup_chain = None, []
                if op["method"] == "hit": backup_decision = core._inc_hit_count_and_check(node)
                elif op["method"] == "should": backup_decision = core._should_backup_after_insert(backup_state)
                elif op["method"] == "walk": backup_chain = core._insert_backup_action(backup_state, node).node_ids
                else: backup_chain = core._build_backup_kv_action(node, op["write_back"], op["stop"]).node_ids
            elif op["op"] == "walk_start":
                has_walk, walk = True, []
                core.evict_device_start(op["ct"], op["count"])
            elif op["op"] == "walk_end":
                core.evict_device_end(op["ct"])
            elif op["op"] == "queue":
                walk = [core.mark_write_back_queued(op["node"], op["copied"])]
                has_walk = True
            elif op["op"] in ("demote", "host_evict", "walk_next", "finish_internal", "leaf", "drop"):
                if op["op"] in ("walk_next", "finish_internal"):
                    r = core.evict_device_next_node(op["ct"], defaultdict(int, enumerate(op["tracker"]))) if op["op"] == "walk_next" else core._finish_internal_component_eviction(op["ct"], op["node"])
                    walk = [r.node_id, int(r.made_progress), r.mamba_backup_node_id, r.swa_backup_node_id, r.swa_backup_num_tokens]
                    has_walk = True
                elif op["op"] == "leaf":
                    r = core.evict_device_leaf(op["node"], op["write_back"])
                    walk = r.backup_kv.node_ids if r.backup_kv is not None else None
                    has_walk = True
                elif op["op"] == "drop":
                    r = core.drop_subtree_no_host(op["node"])
                    walk, has_walk = r.is_dropped, True
                else:
                    r = core.demote(op["node"]) if op["op"] == "demote" else core.drive_host_eviction(op["ct"], op["count"])
                eviction = [[[c, [x.tolist() for x in xs]] for c, xs in r.device_frees.items()],
                            [[c, [x.tolist() for x in xs]] for c, xs in r.host_frees.items()],
                            [r.tracker[c] for c in types]]
                assert not r.cache_actions
                r.device_frees.clear(); r.host_frees.clear()
            elif op["op"] == "touch":
                core.node_by_id(op["node"]).last_access_time = op["time"]
            elif op["op"] == "plan":
                def tensor(x): return None if x is None else x.tolist()
                def transfer(x): return [x.name, tensor(x.host_indices), tensor(x.device_indices), x.nodes_to_load]
                if op["backup"]:
                    kv, extra = core.build_backup_spec(op["node"])
                    first = tensor(kv)
                else:
                    req = NS(kv=NS(mamba_pool_idx=torch.tensor(op["request"]))) if op["request"] is not None else None
                    kv, extra = core.build_load_back_spec(op["node"], req)
                    first = transfer(kv)
                saved = (kv, extra, op["backup"])
                plan = [first, [[c, [transfer(x) for x in xs]] for c, xs in extra.items()]]
            elif op["op"] == "commit":
                kv, extra, backup = saved
                next_slot = op["start"]
                def allocate(size):
                    nonlocal next_slot
                    result = torch.arange(next_slot, next_slot+size)
                    next_slot += size
                    return result
                primary = allocate(len(kv if backup else kv.host_indices))
                for xs in extra.values():
                    for x in xs:
                        if backup:
                            if x.host_indices is None: x.host_indices = allocate(len(x.device_indices))
                        elif x.device_indices is None:
                            x.device_indices = allocate(len(x.host_indices))
                actions = []
                if backup: core.commit_backup(op["node"], primary, extra)
                else: actions = core.commit_load_back(op["node"], primary, kv, extra)
            elif op["op"] == "apply_actions":
                for a in actions: core.components_by_type[a.component_type].apply_component_action(a)
            elif op["op"] == "mark_write":
                marked = core.mark_write_through_pending(op["nodes"], op["ack"])
            elif op["op"] == "finish_write":
                core.finish_write_through(op["nodes"], op["ack"])
            elif op["op"] == "finish_load":
                core.finish_load_back(op["node"])
            elif op["op"] == "track":
                core._update_duplicate_tracking(core.node_by_id(op["node"]))
            elif op["op"] == "pending":
                n = core.node_by_id(op["node"])
                setattr(n, "write_through_pending_id" if op["write"] else "load_back_pending_id", op["anchor"])
                n.write_back_queued = op["queued"]
            elif op["op"] == "match":
                match = core.match_prefix(NS(key=ns["RadixKey"](array("q", op["key"]), op["extra"] or None)))
                if backup_mode: split_actions = match.cache_actions
            elif op["op"] == "acquire":
                n = core.node_by_id(op["node"])
                if op["host"]:
                    r = core.inc_host_lock_ref(n.id)
                else:
                    r = ns["IncLockRefResult"](node_id=n.id)
                    for comp in core.components:
                        comp.acquire_component_lock(n, r)
                    core._update_evictable_leaf_sets(n)
                receipts[op["receipt"]] = r.to_dec_params()
            elif op["op"] == "release":
                r = receipts[op["receipt"]]
                if op["host"]:
                    core.dec_host_lock_ref(op["node"], r)
                else:
                    n = core.node_by_id(op["node"])
                    core._assert_receipt_anchor(n, r)
                    core._release_components(n, r)
                    core._update_evictable_leaf_sets(n)
            elif op["op"] == "split":
                child = core.node_by_id(op["node"])
                if commit_mode or backup_mode:
                    _, a = core._split_node(child.key, child, op["length"])
                    split_actions = [a] if a else []
                    expected.append(snapshot(error))
                    return
                n = Node(types, max(core._node_arena)+1)
                n.parent = child.parent
                n.key, child.key = child.key[:op["length"]], child.key[op["length"]:]
                n.parent.children[n.key[0]] = n
                child.parent = n
                n.children[child.key[0]] = child
                core._node_arena[n.id] = n
                for comp in core.components:
                    comp.redistribute_on_node_split(n, child)
                for c in types:
                    if c and n.component_data[c].value is not None:
                        core.lru_lists[c].insert_after(child, n)
                core._update_evictable_leaf_sets(n)
                core._update_evictable_leaf_sets(child)
            elif op["op"] == "materialize":
                n, c = core.node_by_id(op["node"]), op["ct"]
                core.set_component_device_value(n.id, c,
                    torch.full((1 if c == 2 else len(n.key),), 999, dtype=torch.int32))
            else:
                raise RuntimeError(op)
        except AssertionError:
            if op["op"] in ("match", "plan"):
                raise
            error = True
        expected.append(snapshot(error))

    rng = random.Random(231118)
    scenarios = 0
    if insert_mode:
        for types, page, window, pattern, tracked, floor, split in itertools.product(
                ([0], [0,1], [0,2]), (1,2,4), (4,8,20), range(4), (False, True), (0,5,14), (False,True)):
            data = [[[False,False] for _ in range(3)] for _ in range(3)]
            for i in range(3):
                for c in types:
                    # Host-only FULL; mixed FULL; or an auxiliary tombstone under live FULL.
                    data[i][c] = [pattern == 3 and c == 0 or pattern == 1 and i == 0,
                                  pattern != 2 or i != 1]
            run(dict(op="init", types=types, page=page, window=window*page, write_back=False,
                     data=data, hicache=True, commit_test=True, insert_test=True))
            scenarios += 1
            if pattern in (0,3): run(dict(op="acquire", node=4, host=pattern == 0, receipt=1))
            if split: run(dict(op="split", node=4, length=page))
            for iteration, length in enumerate((10*page, 14*page, 14*page)):
                key = list(range(1,length+1))
                run(dict(op="insert", key=key, value=list(range(1000*(iteration+1),1000*(iteration+1)+length)), mamba=800,
                         prev=0, inserted=0, floor=floor*page if 1 in types else 0, threshold=2, track=tracked))
                if iteration == 0 and pattern in (0,3):
                    run(dict(op="release", node=4, host=pattern == 0, receipt=1))
            # A protected prefix must not be adopted or freed as fresh slots.
            run(dict(op="acquire", node=2, host=False, receipt=0))
            key = list(range(1,14*page+1))
            run(dict(op="insert", key=key, value=list(range(2000,2000+len(key))), mamba=801,
                     prev=4*page, inserted=14*page, floor=0, threshold=2, track=tracked))
            run(dict(op="release", node=2, host=False, receipt=0))
            run(dict(op="insert", key=list(range(page-1)), value=list(range(page-1)), mamba=802,
                     prev=0, inserted=0, floor=0, threshold=2, track=tracked))
    elif writeback_mode:
        # Run the real device walk, pausing at transfer/ack boundaries.
        # Finished reservations are fixture inputs; this test does not emulate
        # DMA.
        for types, page, window, backed, drop in itertools.product(
                ([0], [0, 1], [0, 2]), (1, 2, 4), (4, 6, 20), (False, True), (False, True)):
            for ct in types:
                data = [[[True, backed] for _ in range(3)] for _ in range(3)]
                run(dict(op="init", types=types, page=page, window=window*page,
                         write_back=True, data=data, hicache=True, commit_test=True, eviction_test=True))
                scenarios += 1
                for n in (2,3,4): run(dict(op="touch", node=n, time=n*10))
                tracker = [0,0,0,0]
                queued = []
                pending_tokens = 0
                def backup(n):
                    run(dict(op="plan", node=n, backup=True, request=None))
                    assert not expected[-1]["error"]
                    run(dict(op="commit", node=n, start=20000+n*1000))
                    assert not expected[-1]["error"]
                    copied = [n]
                    for transfers in saved[1].values():
                        for transfer in transfers:
                            for other in transfer.nodes_to_load or []:
                                if other not in copied: copied.append(other)
                    run(dict(op="mark_write", nodes=copied, ack=n))
                    return copied
                run(dict(op="walk_start", ct=ct, count=1000))
                for iteration in range(16):
                    current = tracker.copy(); current[ct] += pending_tokens
                    run(dict(op="walk_next", ct=ct, tracker=current))
                    assert not expected[-1]["error"], ops[-1]
                    node, progress, mamba, swa, needed = walk
                    for c, delta in zip(types, eviction[2]): tracker[c] += delta
                    if mamba is not None or swa is not None:
                        n = mamba if mamba is not None else swa
                        if not drop:
                            copied = backup(n)
                            run(dict(op="finish_write", nodes=copied, ack=n))
                        run(dict(op="finish_internal", ct=ct, node=n))
                        assert not expected[-1]["error"]
                        for c, delta in zip(types, eviction[2]): tracker[c] += delta
                    elif node is not None:
                        if queued and core.node_by_id(node).backuped:
                            copied = []
                        else:
                            run(dict(op="leaf", node=node, write_back=True))
                            assert not expected[-1]["error"]
                            for c, delta in zip(types, eviction[2]): tracker[c] += delta
                            if walk is None: continue
                            if drop:
                                run(dict(op="drop", node=node))
                                assert not expected[-1]["error"]
                                for c, delta in zip(types, eviction[2]): tracker[c] += delta
                                continue
                            assert walk == [node]
                            copied = backup(node)
                        run(dict(op="queue", node=node, copied=copied))
                        assert not expected[-1]["error"]
                        pending_tokens += walk[0]
                        queued.append((node, copied))
                        if copied:
                            run(dict(op="walk_end", ct=ct))
                            assert expected[-1]["error"], "queued victims must prohibit ending the walk"
                            run(dict(op="demote", node=node))
                            assert expected[-1]["error"], "pending DMA must prohibit demotion"
                        if ct != 0:
                            for n, copied in queued:
                                if copied: run(dict(op="finish_write", nodes=copied, ack=n))
                            for n, _ in queued: run(dict(op="demote", node=n))
                            queued.clear(); pending_tokens = 0
                    elif not progress: break
                else: raise AssertionError("device walk failed to terminate")
                for n, copied in queued:
                    if copied: run(dict(op="finish_write", nodes=copied, ack=n))
                for n, _ in queued:
                    run(dict(op="demote", node=n)); assert not expected[-1]["error"]
                run(dict(op="walk_end", ct=ct)); assert not expected[-1]["error"]
                run(dict(op="host_evict", ct=0, count=1000))
        # A host-pressure drop cannot discard a locked host-only descendant.
        for types, page, locked in itertools.product(([0], [0,1], [0,2]), (1,2,4), (False, True)):
            data = [[[i == 0, i != 0] for _ in range(3)] for i in range(3)]
            run(dict(op="init", types=types, page=page, window=20*page, write_back=True,
                     data=data, hicache=True, commit_test=True, eviction_test=True))
            scenarios += 1
            if locked: run(dict(op="acquire", node=4, host=True, receipt=1))
            run(dict(op="drop", node=2))
            assert not expected[-1]["error"] and walk is not locked
            if locked:
                run(dict(op="release", node=4, host=True, receipt=1))
                run(dict(op="drop", node=2))
                assert not expected[-1]["error"] and walk
    elif backup_mode:
        for types, page, window_pages, layout, buffer in itertools.product(
                ([0], [0, 1], [0, 2]), (1, 2, 4), (4, 6, 20), range(6), (False, True)):
            data = [[[layout != 5 or i < 2, layout in (1, 3) or (layout == 2 and i == 0)],
                     [True, layout == 3], [True, layout == 3]] for i in range(3)]
            run(dict(op="init", types=types, page=page, window=window_pages*page,
                     write_back=False, data=data, hicache=True, backup_test=True, buffer=buffer))
            scenarios += 1
            def policy(node, method, **kw):
                run(dict(op="backup_policy", node=node, method=method, threshold=kw.get("threshold", 2),
                         hicache=kw.get("hicache", True), write_back=kw.get("write_back", False),
                         buffer=buffer, new_leaf=kw.get("new_leaf", False),
                         offset=kw.get("offset", 8*page), inserted=kw.get("inserted", 0),
                         stop=kw.get("stop")))
            for enabled, wb in itertools.product((False, True), repeat=2):
                for n in (2, 3, 4):
                    for threshold in (0, 2, 256):
                        policy(n, "hit", hicache=enabled, write_back=wb, threshold=threshold)
                    for new_leaf, inserted in itertools.product((False, True), (0, 12*page, 13*page)):
                        policy(n, "should", hicache=enabled, write_back=wb, new_leaf=new_leaf, inserted=inserted)
            for n in (2, 3, 4, 3, 4):
                policy(n, "walk")
            for wb, stop in itertools.product((False, True), (None, 2, 3, 4)):
                policy(4, "chain", write_back=wb, stop=stop)
            run(dict(op="pending", node=4, anchor=4, write=True, queued=False))
            policy(4, "should")
            run(dict(op="split", node=4, length=page))
            run(dict(op="match", key=list(range(1, 10*page+1)), extra=""))
            policy(4, "chain")
            run(dict(op="pending", node=3, anchor=None, write=True, queued=False))
            run(dict(op="split", node=3, length=page))
    elif eviction_mode:
        for types, page, window_pages, write_back, pressure, pinned in itertools.product(
                ([0], [0, 1], [0, 2]), (1, 2, 4), (4, 6, 20),
                (False, True), (0, 1, 1000), (False, True)):
            data = [[[True, True] for _ in range(3)] for _ in range(3)]
            run(dict(op="init", types=types, page=page, window=window_pages*page,
                     write_back=write_back, data=data, hicache=True, commit_test=True, eviction_test=True))
            scenarios += 1
            for n in (2, 3, 4):
                run(dict(op="touch", node=n, time=n*10))
                run(dict(op="track", node=n))
            # Demote after acknowledgement; pending writes may not release device slots.
            run(dict(op="pending", node=4, anchor=4, write=True, queued=False))
            run(dict(op="demote", node=4))
            run(dict(op="finish_write", nodes=[4], ack=4))
            run(dict(op="demote", node=4))
            if pinned: run(dict(op="acquire", node=4, host=True, receipt=1))
            for ct in types: run(dict(op="host_evict", ct=ct, count=pressure))
            if pinned: run(dict(op="release", node=4, host=True, receipt=1))
            for ct in types: run(dict(op="host_evict", ct=ct, count=1000))
        # A host-only chain promotes ancestors to H-leaves; tombstones without
        # FULL on either tier are deleted, but a live/locked FULL layer survives.
        for types, page, prefix, tombstones, ct in itertools.product(
                ([0], [0, 1], [0, 2]), (1, 2, 4), (0, 1, 2), (False, True), (0, 1, 2, 3)):
            data = [[[i < prefix, not tombstones or i == 2],
                     [i < prefix, True], [i < prefix, True]] for i in range(3)]
            run(dict(op="init", types=types, page=page, window=20*page, write_back=True,
                     data=data, hicache=True, commit_test=True, eviction_test=True))
            scenarios += 1
            for n in (2, 3, 4): run(dict(op="touch", node=n, time=n*10))
            run(dict(op="host_evict", ct=ct, count=1))
            run(dict(op="host_evict", ct=ct, count=1000))
            run(dict(op="host_evict", ct=0, count=1000))
        # Complete spill and reload through the existing component plans and
        # commits. Fixture slot reservations deliberately differ after each load.
        for types, page, write_back in itertools.product(([0], [0, 1], [0, 2]), (1, 2, 4), (False, True)):
            run(dict(op="init", types=types, page=page, window=20*page, write_back=write_back,
                     data=[[[True, True] for _ in range(3)] for _ in range(3)],
                     hicache=True, commit_test=True, eviction_test=True))
            scenarios += 1
            for cycle in range(3):
                for n in (4, 3, 2): run(dict(op="demote", node=n))
                run(dict(op="acquire", node=4, host=True, receipt=cycle))
                run(dict(op="plan", node=4, backup=False, request=None))
                run(dict(op="commit", node=4, start=1000+cycle*1000))
                run(dict(op="apply_actions"))
                run(dict(op="finish_load", node=4))
                run(dict(op="release", node=4, host=True, receipt=cycle))
        # Duplicate selection honours insertion order, host/load/write pins and
        # two passes (interior before imminent demotes), even across splits.
        for types, page, pin, split in itertools.product(([0], [0, 1], [0, 2]), (1, 4),
                ("none", "host", "load", "write", "queued"), (False, True)):
            run(dict(op="init", types=types, page=page, window=20*page, write_back=True,
                     data=[[[True, True] for _ in range(3)] for _ in range(3)],
                     hicache=True, commit_test=True, eviction_test=True))
            scenarios += 1
            for n in (4, 2, 3): run(dict(op="track", node=n))
            if pin == "host": run(dict(op="acquire", node=3, host=True, receipt=1))
            if pin in ("load", "write", "queued"):
                run(dict(op="pending", node=3, anchor=3, write=pin != "load", queued=pin == "queued"))
            if split: run(dict(op="split", node=3, length=page))
            run(dict(op="host_evict", ct=0, count=page))
            run(dict(op="host_evict", ct=0, count=1000))
            if pin == "host": run(dict(op="release", node=3, host=True, receipt=1))
            if pin == "load": run(dict(op="finish_load", node=3))
            if pin == "write": run(dict(op="finish_write", nodes=[3], ack=3))
            run(dict(op="host_evict", ct=0, count=1000))
    elif commit_mode:
        for types, page, window_pages, write_back, locked, prefix, host_only in itertools.product(
                ([0], [0, 1], [0, 2]), (1, 2, 4), (4, 6, 20),
                (False, True), (False, True), (0, 1, 2, 3), (False, True)):
            if host_only and 2 not in types: continue
            # Finished host copies + independently evicted GPU payloads. Allocation
            # results below are fixture inputs; the unchanged commit methods own
            # the state.
            data = [[[i < prefix, True], [i < prefix, True],
                     [i < prefix and not host_only, True]] for i in range(3)]
            run(dict(op="init", types=types, page=page, window=window_pages*page,
                     write_back=write_back, data=data, hicache=True, host_only=host_only,
                     commit_test=True))
            scenarios += 1
            run(dict(op="acquire", node=4, host=True, receipt=0))
            if locked: run(dict(op="acquire", node=4, host=False, receipt=1))
            run(dict(op="plan", node=4, backup=False, request=777))
            run(dict(op="commit", node=4, start=1000))
            run(dict(op="apply_actions"))
            # Repeated splits between commit and acknowledgement must keep pins;
            # independent nested anchors are not cleared by the wrong ack.
            run(dict(op="split", node=4, length=page))
            run(dict(op="split", node=4, length=page))
            run(dict(op="finish_load", node=3))
            run(dict(op="finish_load", node=4))
            run(dict(op="finish_load", node=4))
            if locked: run(dict(op="release", node=4, host=False, receipt=1))
            run(dict(op="release", node=4, host=True, receipt=0))
            for id in (2, 3, 4, 5, 6): run(dict(op="track", node=id))
            # Backup into int64 host slots, including a window wider than its
            # anchor, then overlapping/queued write acks and split fragments.
            data = [[[True, False], [True, False], [True, False]] for _ in range(3)]
            run(dict(op="init", types=types, page=page, window=window_pages*page,
                     write_back=write_back, data=data, hicache=True, host_only=host_only,
                     commit_test=True))
            scenarios += 1
            for id in (2, 3, 4):
                run(dict(op="plan", node=id, backup=True, request=None))
                run(dict(op="commit", node=id, start=2**35+id*1000))
            run(dict(op="mark_write", nodes=[4, 2, 3], ack=4))
            run(dict(op="split", node=4, length=page))
            run(dict(op="mark_write", nodes=[5, 4, 3, 2], ack=4))
            run(dict(op="mark_write", nodes=[4], ack=3))  # wrong pending ack
            run(dict(op="finish_write", nodes=[2, 3, 4, 5], ack=999))
            run(dict(op="finish_write", nodes=[2, 3, 4, 5], ack=4))
            run(dict(op="finish_write", nodes=[2, 3, 4, 5], ack=4))
            run(dict(op="pending", node=4, anchor=4, write=True, queued=True))
            run(dict(op="track", node=4))
            run(dict(op="mark_write", nodes=[4], ack=3))  # queued predecessor permitted
            run(dict(op="finish_write", nodes=[4], ack=4))
            run(dict(op="pending", node=4, anchor=None, write=True, queued=False))
            run(dict(op="track", node=4))
    elif match_mode:
        for types, page, window_pages, hicache in itertools.product(
                ([0], [0, 1], [0, 2]), (1, 2, 4), (4, 6, 20), (False, True)):
            for sample in range(32):
                prefix = sample % 4 if hicache else 3
                data = []
                for i in range(3):
                    row = [[i < prefix, hicache and bool(rng.getrandbits(1))]]
                    row += [[bool(rng.getrandbits(1)), hicache and bool(rng.getrandbits(1))] for _ in range(2)]
                    data.append(row)
                # Include covered GPU ancestors without their own recurrent checkpoint.
                host_only = hicache and 2 in types and sample % 2 == 0
                if host_only:
                    for row in data: row[2] = [False, False]
                    data[2][2] = [False, True]
                run(dict(op="init", types=types, page=page, window=window_pages*page,
                         write_back=False, data=data, hicache=hicache, host_only=host_only,
                         pool_name="window0" if sample % 3 == 0 else "swa"))
                scenarios += 1
                run(dict(op="acquire", node=4, host=True, receipt=0))
                run(dict(op="acquire", node=3, host=True, receipt=1))
                for length in (12*page, 0, page-1, 4*page, 10*page, 6*page,
                               3*page, 12*page, 15*page):
                    key = list(range(1, length+1))
                    run(dict(op="match", key=key, extra=""))
                    if plan_mode:
                        anchor = match.best_match_node
                        for request in (None, 0, 777):
                            run(dict(op="plan", node=anchor, backup=False, request=request))
                        # A conflicting in-flight anchor makes the whole plan back off.
                        source_nodes = list(plan[0][3] or [])
                        for _, transfers in plan[1]:
                            for xfer in transfers: source_nodes.extend(xfer[3] or [])
                        for source in sorted(set(source_nodes)):
                            run(dict(op="pending", node=source, anchor=999, write=False, queued=False))
                            run(dict(op="plan", node=anchor, backup=False, request=777))
                            run(dict(op="pending", node=source, anchor=anchor, write=False, queued=False))
                            run(dict(op="plan", node=anchor, backup=False, request=777))
                            run(dict(op="pending", node=source, anchor=None, write=False, queued=False))
                        for n in list(core._node_arena.values()):
                            if n is not core.root_node and n.component_data[0].value is not None:
                                run(dict(op="plan", node=n.id, backup=True, request=None))
                run(dict(op="match", key=list(range(1, 12*page+1)), extra="other"))
                run(dict(op="match", key=[999]*page, extra=""))
                for mismatch in (page, 5*page+page-1, 11*page+page-1):
                    key = list(range(1, 12*page+1))
                    key[mismatch] = 999
                    run(dict(op="match", key=key, extra=""))
                run(dict(op="release", node=3, host=True, receipt=1))
                run(dict(op="release", node=4, host=True, receipt=0))
    else:
        for types, page, window_pages, wb in itertools.product(([0], [0, 1], [0, 2]), (1, 2, 4), (4, 6, 20), (False, True)):
            for sample in range(18):
                # Full device presence is a contiguous prefix, as in the actual tree.
                prefix = sample % 4
                data = []
                for i in range(3):
                    row = [[i < prefix, bool(rng.getrandbits(1))]]
                    row += [[bool(rng.getrandbits(1)), bool(rng.getrandbits(1))] for _ in range(2)]
                    data.append(row)
                run(dict(op="init", types=types, page=page, window=window_pages*page, write_back=wb, data=data))
                scenarios += 1
                # Unlocked splits exercise host LRU insertion order as well as device links.
                if sample % 3 == 0:
                    run(dict(op="split", node=2, length=page))
                run(dict(op="acquire", node=1, host=True, receipt=10))
                run(dict(op="release", node=1, host=True, receipt=10))
                # Nested/overlapping receipts; host-only, device-only, dual and tombstone components.
                run(dict(op="acquire", node=4, host=True, receipt=0))
                run(dict(op="acquire", node=3, host=True, receipt=1))
                run(dict(op="acquire", node=4, host=True, receipt=2))
                run(dict(op="split", node=4, length=page))
                run(dict(op="split", node=3, length=2*page))
                # Splitting a prefix already moved by the first split extends the receipt again.
                run(dict(op="split", node=3, length=page))
                if sample % 2:
                    run(dict(op="release", node=3, host=True, receipt=0))  # wrong anchor, no mutation
                for c in types[1:]:
                    if not data[2][c][0]:
                        run(dict(op="materialize", node=4, ct=c))
                for r, n in ((2, 4), (1, 3), (0, 4)):
                    run(dict(op="release", node=n, host=True, receipt=r))
                # Fresh receipts after all splits and after materialization.
                run(dict(op="acquire", node=4, host=True, receipt=3))
                run(dict(op="release", node=4, host=True, receipt=3))
                run(dict(op="acquire", node=4, host=False, receipt=4))
                run(dict(op="acquire", node=4, host=True, receipt=5))
                run(dict(op="release", node=4, host=False, receipt=4))
                run(dict(op="release", node=4, host=True, receipt=5))
    if plan_mode:
        # A load source split while another anchor owns it stays pinned on both
        # fragments. Matching may split; admission must still back off.
        for page in (1, 2, 4):
            data = [[[False, True], [False, False], [False, False]] for _ in range(3)]
            run(dict(op="init", types=[0], page=page, window=12*page, write_back=True,
                     data=data, hicache=True, host_only=False))
            scenarios += 1
            run(dict(op="pending", node=4, anchor=999, write=False, queued=False))
            for length in (10*page, 9*page, 12*page):
                run(dict(op="match", key=list(range(1, length+1)), extra=""))
                run(dict(op="plan", node=match.best_match_node, backup=False, request=None))
        # Pending writes stop window backup unless their anchor is queued in
        # this write-back round; buffer mode plans only the addressed node.
        for page, buffer, host_pool, backed in itertools.product((1, 2, 4), (False, True), (False, True), (False, True)):
            data = [[[True, False], [True, backed and i == 2], [False, False]] for i in range(3)]
            run(dict(op="init", types=[0, 1], page=page, window=12*page, write_back=True,
                     data=data, hicache=True, host_only=False, buffer=buffer, swa_pool=host_pool))
            scenarios += 1
            run(dict(op="plan", node=4, backup=True, request=None))
            for pending, queued in ((3, False), (3, True), (999, False), (None, False)):
                run(dict(op="pending", node=3, anchor=pending, write=True, queued=queued))
                run(dict(op="plan", node=4, backup=True, request=None))
    if prefetch_mode:
        # insert_host: refills of host tombstones, backed prefixes, splits, new
        # host leaves, dropped refills, namespaces and the write-through
        # invariant, under both write policies.
        for page, write_back, types, backed in itertools.product(
                (1, 2, 4), (False, True), ([0], [0, 2], [0, 1]),
                ((False, False, False), (True, False, False), (True, True, False), (False, True, False))):
            edge = 4 * page
            data = [[[True, b] for _ in range(3)] for b in backed]
            for node, start, length, extra in ((1, 0, 12*page, ""), (1, 0, 14*page, ""), (1, 0, 6*page, ""),
                                               (1, 0, 0, ""), (2, edge, 9*page, ""), (3, 2*edge, 2*page, ""),
                                               (1, 0, 3*page, "ns")):
                # Mamba PREFETCH commit: staged state lands on the grafted node,
                # or its slot is freed (no slot, no hit, no result, occupied).
                commits = [None]
                if 2 in types and length:
                    commits += [([9000], 1), ([9000], 0), (None, 1), ([9000], None)]
                # SWA PREFETCH commit: a staged window (one window, a shorter
                # tail, or two pages) fills the leaf->anchor path when every
                # page loaded; a short load, no staging or no result drops it.
                if 1 in types and length:
                    for pages in sorted({min(length // page, 12), min(length // page, 2), 1}):
                        staged = [9000 + i for i in range(pages * page)]
                        commits += [(staged, pages), (staged, pages - 1), (staged, None)]
                    commits += [(None, 1)]
                for commit in commits:
                    run(dict(op="init", types=types, page=page, window=12*page, write_back=write_back,
                             data=data, hicache=True, commit_test=True, prefetch_test=True))
                    scenarios += 1
                    key = list(range(1+start, 1+start+length))
                    if node == 3:
                        key = [10**6 + i for i in range(length)]
                    run(dict(op="insert_host", node=node, key=key, extra=extra, write_back=write_back,
                             host=[5000+i for i in range(length)],
                             hashes=["%016x" % (7919*(start+i)) for i in range(0, length, page)]))
                    # Only after a successful host insert (insert_host raises on the
                    # write-through invariant).
                    if commit is not None and last_insert is not None:
                        run(dict(op="prefetch_commit", node=node, host=commit[0], hit=commit[1],
                                 ct=1 if 1 in types else 2))
                    if length:
                        run(dict(op="match", key=key, extra=extra))
    result = subprocess.run([sys.argv[1]], input="".join(json.dumps(x)+"\n" for x in ops),
                            text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if result.returncode:
        raise AssertionError(result.stderr)
    actual = [json.loads(x) for x in result.stdout.splitlines()]
    assert len(actual) == len(expected), (len(actual), len(expected))
    for i, (got, want) in enumerate(zip(actual, expected)):
        if got != want:
            raise AssertionError(dict(index=i, op=ops[i], actual=got, expected=want))
    print(json.dumps(dict(status="pass", scenarios=scenarios, operations=len(ops))))
    return 0


BASE_HASH = "369f0c81edf53c4ea5f00e8f15f9247fe0d7d635f48811068a22bed039590035"
if __name__ == "__main__":
    sys.exit(main())
