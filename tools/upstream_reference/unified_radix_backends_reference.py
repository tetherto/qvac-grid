#!/usr/bin/env python3
"""FULL+MAMBA conformance against SGLang using both production tree backends.

Only storage is fake. Replay the same operation file through the Python and Rust
tree backends and the existing native unified_radix_cache_replay. Compare public
results, ordered frees and component sizes; the production Rust binding has no
node inspection API. No Python fallback or Rust source compilation is permitted.
"""
from __future__ import annotations

import argparse
import json
import os
import random
from array import array
from pathlib import Path
from types import SimpleNamespace
import sys
sys.path.append(str(Path(__file__).resolve().parents[2] / "tools"))
from sglang_commit import SGLANG_COMMIT  # noqa: E402

PIN = SGLANG_COMMIT


def generate(page, seed, count, full_only=False):
    rng = random.Random(seed)
    ops = []
    next_slot = 1000
    next_state = 1

    def insert(key, extra=None):
        nonlocal next_slot, next_state
        ops.append(dict(op="insert", key=key, extra=extra,
                        value=list(range(next_slot, next_slot + len(key))),
                        mamba=None if full_only else next_state, prev=0))
        next_slot += len(key)
        next_state += 1

    # The cold suffix must be evicted before the newer hot node.
    insert([1] * (2 * page))
    insert([2] * (2 * page))
    ops.append(dict(op="match", key=[1] * page, extra=None))
    ops.append(dict(op="evict", full=page if full_only else 0, mamba=0 if full_only else 1, swa=0, plain=True, group=False, scale=1))
    docs = [[rng.randrange(1, 5) for _ in range(8 * page)] for _ in range(5)]
    held = []
    while len(ops) < count:
        action = rng.randrange(10)
        key = rng.choice(docs)[:rng.randrange(1, 9) * page]
        extra = rng.choice([None, None, "a", "b"])
        if action < 4:
            insert(key, extra)
        elif action < 7:
            ref = len(ops)
            ops.append(dict(op="match", key=key, extra=extra))
            if action == 6:
                lock = len(ops)
                ops.append(dict(op="lock", ref=ref, skip=["mamba"] if not full_only and rng.randrange(4) == 0 else []))
                held.append((ref, lock))
        elif action == 7 and held:
            ref, lock = held.pop(rng.randrange(len(held)))
            ops.append(dict(op="unlock", ref=ref, lock=lock))
        elif action == 8 and not held:
            ops.append(dict(op="reset"))
        else:
            ops.append(dict(op="evict", full=rng.randrange(4) * page,
                            mamba=0 if full_only else rng.randrange(3), swa=0,
                            plain=bool(rng.randrange(2)), group=bool(rng.randrange(2)),
                            scale=rng.choice([1, 1, 2])))
    for ref, lock in held:
        ops.append(dict(op="unlock", ref=ref, lock=lock))
    return dict(page_size=page, mamba_cache_chunk_size=max(64, page), full_only=full_only, ops=ops)


def reference(doc, backend):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND"] = backend
    os.environ["SGLANG_RUST_BUILD_MODE"] = "never"
    import subprocess
    import sglang
    import torch
    from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler
    source = Path(sglang.__file__).resolve().parents[2]
    revision = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    if revision != PIN:
        raise RuntimeError(f"Expected upstream {PIN}, found {revision}")
    # hybrid_cache_checkpoints_level picks the per-path state cap
    # (arg_groups/overrides.py:271-275): level 3 keeps every state on a path,
    # lower levels keep one. Documents without a level use 3.
    level = doc.get("checkpoints_level", 3)
    args = ServerArgs(model_path="dummy", page_size=doc["page_size"], hybrid_cache_checkpoints_level=level)
    args._mamba_cache_chunk_size = doc["mamba_cache_chunk_size"]
    set_global_server_args_for_scheduler(args)
    from sglang.srt.mem_cache.base_prefix_cache import EvictParams, InsertParams, MatchPrefixParams
    from sglang.srt.mem_cache.cache_init_params import CacheInitParams
    from sglang.srt.mem_cache.kv.alloc.demand import KVDemand
    from sglang.srt.mem_cache.radix_cache import RadixKey
    from sglang.srt.mem_cache.unified_cache.component_type import ComponentType as CT
    from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
    from sglang.test.tree_slots import tree_slots_of

    class Storage:
        device = torch.device("cpu")
        page_size = doc["page_size"]
        pools_share_memory = False
        def __init__(self):
            self.events = []
            self.freed = self.held = 0
            self.states = 0
            self.group = False
            self.scale = 1
            self.state_slots = SimpleNamespace(available_size=lambda: self.states * self.scale,
                                               schedulable_available_size=lambda: self.states * self.scale)
        def available_size(self):
            return (self.freed - self.held) * self.scale
        def owner_available_size(self):
            return self.available_size()
        def window_available_size(self, sub_pool):
            return 0
        def mamba_full_cache_donor(self):
            return None
        def free_token_rows(self, indices):
            values = list(map(int, indices.tolist()))
            if values:
                self.events.append(["kv", values])
                self.freed += len(values)
                if self.group:
                    self.held += len(values)
        def tree_sub_pool(self, component, family):
            assert component in ("FULL", "MAMBA")
            return component
        def free_units(self, sub_pool, indices):
            assert sub_pool == "FULL"
            self.free_token_rows(indices)
        def quantizes_checkpoints(self, sub_pool):
            return False
        def free_state_slots(self, sub_pool, indices):
            for slot in indices.reshape(-1).tolist():
                self.events.append(["m", int(slot)])
                self.states += 1

    full_only = doc.get("full_only", False)
    storage = Storage()
    cache = UnifiedRadixCache(CacheInitParams(
        disable=doc.get("disable", False), req_to_token_pool=SimpleNamespace(holds_state_slots=not full_only),
        token_to_kv_pool_allocator=storage, page_size=doc["page_size"],
        tree_slots=tree_slots_of((CT.FULL,) if full_only else (CT.FULL, CT.MAMBA)),
        enable_mamba_extra_buffer=not full_only, eviction_policy="lru", tree_core_backend=backend))
    assert cache._tree_core_backend == backend, cache._tree_core_backend
    if not full_only:
        assert cache.components[CT.MAMBA].mamba_max_states_per_path == (1 if level < 3 else -1)
    cache.kv_storage = lambda: storage
    # The slot-based API rejects allocation demands for absent windows, even
    # when storage exposes an unrelated window capacity reader.
    try:
        cache.evict_for_alloc(KVDemand(window_tokens={"swa": 1}))
    except KeyError as error:
        assert not doc.get("disable", False)
        assert "no window slot keeps sub-pool 'swa'" in str(error), error
    else:
        assert doc.get("disable", False), "Absent SWA component allocation was accepted"
    handles, receipts = {}, {}
    for i, op in enumerate(doc["ops"]):
        kind = op["op"]
        if kind == "match":
            r = cache.match_prefix(MatchPrefixParams(key=RadixKey(array("q", op["key"]), op["extra"])))
            handles[i] = r.best_match_node
            value = None if full_only else cache.tree_core.get_component_device_value(r.best_match_node, CT.MAMBA)
            indices = cache.tree_core.collect_full_device_indices(r.last_device_node, cache.root_node_handle(op["extra"]))
            res = dict(idx=list(map(int, indices[:r.device_prefix_len].tolist())),
                       hit=int(r.full_kv_hit_length), mamba=None if value is None else int(value.reshape(-1)[0]),
                       branch=r.mamba_branching_seqlen)
        elif kind == "insert":
            r = cache.insert(InsertParams(key=RadixKey(array("q", op["key"]), op["extra"]),
                                          value=torch.tensor(op["value"], dtype=torch.int64),
                                          mamba_value=None if full_only else torch.tensor([op["mamba"]], dtype=torch.int64),
                                          prev_prefix_len=op["prev"]))
            handles[i] = r.last_device_node
            res = dict(prefix=int(r.prefix_len), exist=bool(r.mamba_exist))
        elif kind == "lock":
            r = cache.inc_lock_ref(handles[op["ref"]], tuple(CT[name.upper()] for name in op["skip"]))
            receipts[i] = r
            res = dict(delta=r.delta, swa=r.component_lock_uuids.get(CT.SWA),
                       skip=[str(ct) for ct in r.skipped_lock_components])
        elif kind == "unlock":
            r = cache.dec_lock_ref(handles[op["ref"]], receipts.pop(op["lock"]).to_dec_params())
            res = dict(delta=r.delta)
        elif kind == "evict":
            storage.group, storage.scale = op["group"], op["scale"]
            assert op["swa"] == 0, op
            if op["plain"]:
                r = cache.evict(EvictParams(num_tokens=op["full"], mamba_num=op["mamba"]))
            else:
                # The op names each pool's shortfall; the allocation's demand is
                # what that pool can serve now plus the shortfall.
                states = storage.state_slots.schedulable_available_size()
                r = cache.evict_for_alloc(KVDemand(
                    full_tokens=storage.owner_available_size() + op["full"] if op["full"] else 0,
                    state_slots=states + op["mamba"] if op["mamba"] else 0))
            storage.group, storage.scale, storage.held = False, 1, 0
            assert not r.window_num_tokens_evicted, r
            res = dict(full=r.num_tokens_evicted, swa=0, mamba=r.mamba_num_evicted)
        elif kind == "reset":
            cache.reset()
            handles.clear()
            res = dict(ok=True)
        else:
            raise AssertionError(kind)
        full, mamba = cache.total_size()
        sizes = [cache.full_evictable_size(), cache.full_protected_size(),
                 cache.mamba_evictable_size(), cache.mamba_protected_size(), full, mamba]
        yield dict(i=i, op=kind, res=res, frees=storage.events, sizes=sizes)
        storage.events = []


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--generate", action="store_true")
    p.add_argument("--page-size", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--ops", type=int, default=400)
    p.add_argument("--backend", choices=("python", "rust"), default="rust")
    p.add_argument("--input", type=Path)
    p.add_argument("--matrix", type=Path, help="Write the page/seed matrix here")
    p.add_argument("--seeds", type=int, default=20)
    p.add_argument("--disable", action="store_true")
    p.add_argument("--full-only", action="store_true")
    p.add_argument("--checkpoints-level", type=int, choices=(1, 2, 3), default=3,
                   help="hybrid_cache_checkpoints_level the cache is built with")
    a = p.parse_args()
    if a.generate:
        doc = generate(a.page_size, a.seed, a.ops, a.full_only)
        doc["checkpoints_level"] = a.checkpoints_level
        print(json.dumps(doc))
    elif a.matrix:
        a.matrix.mkdir(parents=True, exist_ok=True)
        for page in (1, 4, 64):
            for seed in range(a.seeds):
                stem = a.matrix / f"page{page}-seed{seed}"
                doc = generate(page, seed, a.ops, a.full_only)
                doc["disable"] = a.disable
                doc["checkpoints_level"] = a.checkpoints_level
                stem.with_suffix(".json").write_text(json.dumps(doc))
                with stem.with_suffix(f".{a.backend}.jsonl").open("w") as out:
                    for row in reference(doc, a.backend):
                        out.write(json.dumps(row, sort_keys=True) + "\n")
        print(f"backend={a.backend} pages=1,4,64 seeds={a.seeds} "
              f"checkpoints_level={a.checkpoints_level} status=pass")
    else:
        for row in reference(json.loads(a.input.read_text()), a.backend):
            print(json.dumps(row, sort_keys=True))


if __name__ == "__main__":
    main()
