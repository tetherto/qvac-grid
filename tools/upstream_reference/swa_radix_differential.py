#!/usr/bin/env python3
"""FULL+SWA lifecycle differential vs SGLang, on CPU.

Uses the real radix tree, StaticKVStorage and SWA allocators. Only KV buffers
and GPU-only allocation kernels are CPU stand-ins (the naive allocator).
Python generates valid lifecycle operations; --input replays them on either
production backend. Public results, capacity and allocator mappings are compared;
private tree layout is deliberately not an acceptance criterion.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from array import array

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ["SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND"] = (sys.argv[sys.argv.index("--backend") + 1] if "--backend" in sys.argv else "python")
# Strict: the allocator invariants (swa.peer_mapped / peer_released) raise.
os.environ["SGLANG_INVARIANT_CHECK"] = "2"

os.environ["SGLANG_RUST_BUILD_MODE"] = "never"
import subprocess
from pathlib import Path
import sglang
sys.path.append(str(Path(__file__).resolve().parents[2] / "tools"))
from sglang_commit import SGLANG_COMMIT  # noqa: E402
PIN = SGLANG_COMMIT
source = Path(sglang.__file__).resolve().parents[2]
assert subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip() == PIN
import torch  # noqa: E402

from sglang.srt.server_args import (  # noqa: E402
    ServerArgs,
    set_global_server_args_for_scheduler,
)


def _int_argument(name: str, default: int) -> int:
    # Server arguments are global and set before the cache modules import.
    for index, arg in enumerate(sys.argv):
        if arg == name and index + 1 < len(sys.argv):
            return int(sys.argv[index + 1])
        if arg.startswith(name + "="):
            return int(arg.split("=", 1)[1])
    return default


PAGE_SIZE = _int_argument("--page-size", 1)
set_global_server_args_for_scheduler(ServerArgs(model_path="dummy", page_size=PAGE_SIZE))

from paged_allocator_differential import (  # noqa: E402
    _alloc_decode_cpu,
    _alloc_extend_cpu,
    _Launcher,
    parse_seeds,
)
from swa_allocator_differential import (  # noqa: E402
    _free_lists,
    _mapping_runs,
    _MappingOnlySWAPool,
    _tensor,
)

from sglang.srt.mem_cache.allocator import paged  # noqa: E402
from sglang.srt.mem_cache.allocator.swa import SWATokenToKVPoolAllocator  # noqa: E402
from sglang.srt.mem_cache.base_prefix_cache import (  # noqa: E402
    EvictParams,
    InsertParams,
    MatchPrefixParams,
    TreeLock,
)
from sglang.test.tree_slots import only_window, tree_slots_of, window_evictable, window_protected
from sglang.srt.mem_cache.kv.alloc.demand import KVDemand  # noqa: E402
from sglang.srt.mem_cache.cache_init_params import CacheInitParams  # noqa: E402
from sglang.srt.mem_cache.common import (  # noqa: E402
    evict_from_tree_cache,
    free_kv_row_segments,
)
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool  # noqa: E402
from sglang.srt.mem_cache.radix_cache import RadixKey  # noqa: E402
from sglang.srt.mem_cache.unified_cache.components.base import (  # noqa: E402
    ComponentType,
)
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache  # noqa: E402

FULL = ComponentType.FULL
SWA = ComponentType.SWA
MAX_REQUESTS = 6


def _ints(values):
    # Tensors, or the root's [] value.
    if isinstance(values, torch.Tensor):
        values = values.reshape(-1).tolist()
    return [int(v) for v in values]


def dump_state(cache, alloc):
    total_full, total_aux = cache.total_size()
    full_free, full_staged = _free_lists(alloc.full_attn_allocator)
    swa_free, swa_staged = _free_lists(alloc.swa_attn_allocator)
    return {"sizes": [cache.full_evictable_size(), cache.full_protected_size(),
                       window_evictable(cache), window_protected(cache),
                       int(total_full), int(total_aux)],
            "alloc": {"full_free": full_free, "full_staged": full_staged,
                      "swa_free": swa_free, "swa_staged": swa_staged,
                      "avail": [int(alloc.full_available_size()), int(alloc.swa_available_size())],
                      "map": _mapping_runs(alloc.full_to_swa_index_mapping),
                      "tail": int(alloc.full_to_swa_index_mapping[-1])}}


class Request:
    """A request's view: its key, its kv row (row[:p] the tree's slots it
    locked, the rest its own), its SWA floor (swa_evicted_seqlen), and the
    node handle and lock receipt it holds."""

    def __init__(self, key, extra):
        self.key = key
        self.extra = extra
        self.row = []
        self.p = 0
        self.floor = 0
        self.node = None  # op index of the locked node's handle
        self.lock = None  # op index of the lock receipt
        self.released = False  # swa_prefix_lock_released
        self.branch = None  # swa_branching_seqlen of its match


class Driver:
    def __init__(self, seed: int, num_ops: int, window: int) -> None:
        self.rng = random.Random(seed)
        self.num_ops = num_ops
        self.window = window
        self.unit = PAGE_SIZE if PAGE_SIZE > 1 else 4
        # tail_size: the smallest page-aligned size covering the window.
        self.tail = (window + PAGE_SIZE - 1) // PAGE_SIZE * PAGE_SIZE
        self.size = 64 * self.unit
        self.size_swa = 40 * self.unit
        self.alloc = SWATokenToKVPoolAllocator(
            self.size, self.size_swa, PAGE_SIZE, torch.int64, "cpu", _MappingOnlySWAPool(), False)
        params = CacheInitParams(
            disable=False,
            req_to_token_pool=ReqToTokenPool.__new__(ReqToTokenPool),
            token_to_kv_pool_allocator=self.alloc,
            page_size=PAGE_SIZE,
            tree_slots=tree_slots_of((FULL, SWA), window=window),
            tree_core_backend=os.environ["SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND"],
            eviction_policy="lru",
        )
        self.cache = UnifiedRadixCache(params=params)
        assert self.cache._tree_core_backend == os.environ["SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND"]
        self.window_pool = only_window(self.cache)
        self.stats: dict[str, int] = {}
        self._instrument()
        max_doc = max(12 * self.unit, 4 * self.tail + 2 * PAGE_SIZE)
        rng = self.rng
        self.docs = [[rng.randint(1, 4) for _ in range(rng.randint(2 * self.unit, max_doc))]
                     for _ in range(4)]
        self.handles: dict[int, int] = {}  # op index -> node id
        self.receipts: dict = {}  # op index -> IncLockRefResult
        self.requests: list[Request] = []
        self.held: list[int] = []  # temporary lock op indices
        self.held_released: set[int] = set()  # those whose SWA window was released
        self.ops: list[dict] = []
        self.trace: list[str] = []

    def count(self, name: str, n: int = 1) -> None:
        self.stats[name] = self.stats.get(name, 0) + n

    def _instrument(self) -> None:
        cache = self.cache
        apply_action = cache._apply_cache_action

        def counting_apply(action):
            name = type(action).__name__
            if hasattr(action, "component_type") and name == "FreeComponentDeviceSlot":
                name += f"_{action.component_type}"
            self.count(f"action_{name}")
            return apply_action(action)

        cache._apply_cache_action = counting_apply
        swa = cache.components[SWA]
        overlap = swa.update_component_on_insert_overlap

        def counting_overlap(*args, **kwargs):
            consumed_from = overlap(*args, **kwargs)
            prefix_len = kwargs["prefix_len"]
            if consumed_from == 0:
                self.count("overlap_recover_whole")
            elif consumed_from < prefix_len:
                self.count("overlap_recover_split")
            return consumed_from

        swa.update_component_on_insert_overlap = counting_overlap

    # ------------------------------------------------------------- recording

    def record(self, op: dict, res: dict, node_id=None) -> int:
        i = len(self.ops)
        self.ops.append(op)
        state = dump_state(self.cache, self.alloc)
        res.pop("node", None)
        self.trace.append(json.dumps({"i": i, "op": op["op"], "res": res, **state},
                                     separators=(",", ":")))
        return i

    def alive(self, node_id: int) -> bool:
        return node_id in self.cache.tree_core._node_arena

    # ------------------------------------------------------------ primitives

    def do_match(self, key, extra):
        r = self.cache.match_prefix(
            MatchPrefixParams(key=RadixKey(array("q", key), extra)))
        node_id = r.best_match_node
        indices = self.cache.tree_core.collect_full_device_indices(
            r.last_device_node, self.cache.root_node_handle(extra))[:r.device_prefix_len]
        res = {"idx": _ints(indices), "node": None,
               "hit": int(r.full_kv_hit_length), "branch": r.swa_branching_seqlen}
        i = self.record({"op": "match", "key": key, "extra": extra}, res, node_id)
        self.handles[i] = node_id
        return i, _ints(indices), r.swa_branching_seqlen

    def do_path(self, ref):
        node = self.handles[ref]
        indices = _ints(self.cache.path_device_indices(node))
        i = self.record({"op": "path", "ref": ref}, {"idx": indices})
        self.handles[i] = node
        return i, indices

    def do_insert(self, key, value, extra, prev, floor, branch):
        r = self.cache.insert(InsertParams(
            key=RadixKey(array("q", key), extra),
            value=torch.tensor(value, dtype=torch.int64),
            prev_prefix_len=prev,
            component_evicted_seqlens={SWA: floor},
            swa_branching_seqlen=branch,
        ))
        if r.swa_branch_inserted:
            self.count("swa_branch_inserted")
        res = {"prefix": int(r.prefix_len), "node": None, "branch": bool(r.swa_branch_inserted)}
        i = self.record({"op": "insert", "key": key, "value": value, "extra": extra,
                         "prev": prev, "swa": floor, "branch": branch}, res,
                        r.last_device_node)
        self.handles[i] = r.last_device_node
        return i

    def do_lock(self, ref: int, skip=()) -> int:
        r = self.cache.inc_lock_ref(self.handles[ref], skip_lock_components=tuple(skip))
        res = {"delta": None if r.delta is None else int(r.delta), "node": None,
               "swa": r.component_lock_uuids.get(SWA),
               "skip": [str(ct) for ct in r.skipped_lock_components]}
        i = self.record({"op": "lock", "ref": ref, "skip": [str(ct) for ct in skip]}, res,
                        r.node_id)
        self.receipts[i] = r
        self.count("locks")
        return i

    def do_unlock(self, ref: int, lock: int, skip_swa: bool) -> None:
        receipt = self.receipts.pop(lock).to_dec_params()
        r = self.cache.dec_lock_ref(self.handles[ref], receipt, skip_swa=skip_swa)
        self.record({"op": "unlock", "ref": ref, "lock": lock, "skip_swa": skip_swa},
                    {"delta": r.delta})
        if skip_swa:
            self.count("unlock_skip_swa")

    def do_alloc(self, prefix: int, seq: int, last: int):
        """evict_from_tree_cache for the shortfall, then the allocation
        (alloc_token_slots at page 1, alloc_paged_token_slots_extend above)."""
        n = seq - prefix
        need = n if PAGE_SIZE == 1 else n + PAGE_SIZE
        self.do_evict_tree(need)
        if PAGE_SIZE == 1:
            out = self.alloc.alloc(n)
            op = {"op": "alloc", "need": n}
        else:
            out = self.alloc.alloc_extend(_tensor([prefix]), _tensor([prefix]), _tensor([seq]),
                                          _tensor([seq]), _tensor([last]), n)
            op = {"op": "extend", "prefix": [prefix], "seq": [seq], "last": [last], "n": n}
        slots = None if out is None else _ints(out)
        self.record(op, {"out": slots})
        if slots is None:
            self.count("alloc_failed")
        return slots

    def do_evict_tree(self, n: int) -> None:
        if (self.alloc.full_available_size() < n or self.alloc.swa_available_size() < n):
            if self.alloc.swa_available_size() < n:
                self.count("evict_tree_swa_shortfall")
            self.count("evict_tree_shortfall")
        evict_from_tree_cache(self.cache, n)
        self.record({"op": "evict_tree", "n": n}, {})

    def free_window(self, req: Request, pre_len: int) -> None:
        """Retire below the page-rounded retained window."""
        req.floor = max(req.floor, req.p)  # swa_dead_lo: the tree-owned prefix
        threshold = pre_len - self.tail
        new_floor = max(req.floor, threshold) // PAGE_SIZE * PAGE_SIZE
        if new_floor > req.floor:
            index = req.row[req.floor:new_floor]
            self.alloc.free_swa_segment(_tensor(index), start_pos=req.floor)
            self.record({"op": "free_swa_segment", "idx": index, "start": req.floor}, {})
            req.floor = new_floor
            self.count("window_free")

    def free_row(self, segments, floor: int) -> None:
        segments = [(index, start) for index, start in segments if index]
        if not segments:
            return
        free_kv_row_segments(self.alloc, [(_tensor(i), s) for i, s in segments],
                             window_evicted_seqlen=floor)
        self.record({"op": "free_row", "segments": [[i, s] for i, s in segments],
                     "floor": floor}, {})
        if any(s < floor for _, s in segments):
            self.count("free_row_dead_segment")

    # ------------------------------------------------------------ operations

    def random_key(self):
        rng = self.rng
        doc = rng.choice(self.docs)
        key = list(doc[: rng.randint(1, len(doc))])
        if rng.random() < 0.4:
            key += [rng.randint(1, 4) for _ in range(rng.randint(1, 2 * self.unit))]
        extra = "a" if rng.random() < 0.15 else None
        return key, extra

    def op_new_request(self) -> None:
        if len(self.requests) >= MAX_REQUESTS:
            return
        key, extra = self.random_key()
        if len(key) < 2:
            return
        req = Request(key, extra)
        # Keep one token to compute.
        match_i, indices, branch = self.do_match(key[: len(key) - 1], extra)
        req.node, req.row, req.p, req.branch = match_i, indices, len(indices), branch
        req.lock = self.do_lock(match_i)
        slots = self.do_alloc(req.p, len(key), req.row[-1] if req.row else -1)
        if slots is None:
            self.do_unlock(req.node, req.lock, False)
            return
        req.row = req.row + slots
        self.requests.append(req)
        self.count("requests")

    def op_grow(self) -> None:
        if not self.requests:
            return
        req = self.rng.choice(self.requests)
        t = self.rng.choice([1, 2, self.unit, self.rng.randint(1, 3 * self.unit)])
        slots = self.do_alloc(len(req.row), len(req.row) + t, req.row[-1])
        if slots is None:
            return
        req.key = req.key + [self.rng.randint(1, 4) for _ in range(t)]
        req.row = req.row + slots

    def op_window(self) -> None:
        if not self.requests:
            return
        req = self.rng.choice(self.requests)
        last = len(req.row) - 1
        pre_len = self.rng.choice([last, self.rng.randint(min(req.p, last), last)])
        self.free_window(req, pre_len)

    def op_chunk(self) -> None:
        """cache_unfinished_req: free out-of-window SWA, insert the page-aligned
        row, rematch, re-point the row, unlock the old node, lock the new.
        Chunked prefill precedes decode, so never after an early SWA release
        (its prefix window may be gone, which the reference asserts against)."""
        candidates = [r for r in self.requests if not r.released]
        if not candidates:
            return
        req = self.rng.choice(candidates)
        self.free_window(req, len(req.key) - 1)
        aligned = len(req.row) // PAGE_SIZE * PAGE_SIZE
        branch = req.branch if req.branch is not None and req.p < req.branch else None
        inserted = self.do_insert(req.key[:aligned], req.row[:aligned], req.extra, req.p, req.floor, branch)
        match_i, indices = self.do_path(inserted)
        m = len(indices)
        if m != aligned:
            raise AssertionError(f"rematch {m} != inserted {aligned} (p {req.p}, floor {req.floor})")
        req.row[req.p:m] = indices[req.p:m]
        self.do_unlock(req.node, req.lock, req.released)
        req.node, req.lock, req.p, req.released = match_i, self.do_lock(match_i), m, False
        if branch is not None:
            req.branch = None
        self.count("chunks")

    def op_finish(self) -> None:
        """cache_finished_req: insert the page-aligned row, free the unaligned
        tail, unlock."""
        if not self.requests:
            return
        req = self.rng.choice(self.requests)
        aligned = len(req.row) // PAGE_SIZE * PAGE_SIZE
        branch = req.branch if req.branch is not None and req.p < req.branch else None
        self.do_insert(req.key[:aligned], req.row[:aligned], req.extra, req.p, req.floor, branch)
        self.free_row([(req.row[aligned:], aligned)], req.floor)
        self.do_unlock(req.node, req.lock, req.released)
        self.requests.remove(req)
        self.count("finishes")

    def op_abort(self) -> None:
        if not self.requests:
            return
        req = self.rng.choice(self.requests)
        self.free_row([(req.row[req.p:], req.p)], req.floor)
        self.do_unlock(req.node, req.lock, req.released)
        self.requests.remove(req)
        self.count("aborts")

    def op_swa_release(self) -> None:
        candidates = [r for r in self.requests if not r.released
                      and self.receipts[r.lock].component_lock_uuids.get(SWA) is not None]
        if not candidates:
            return
        req = self.rng.choice(candidates)
        before = int(self.alloc.swa_available_size())
        self.cache.release_swa(TreeLock(self.handles[req.node],
                                     self.receipts[req.lock].to_dec_params()))
        self.record({"op": "swa_release", "ref": req.node, "lock": req.lock}, {})
        req.released = True
        self.count("swa_releases")
        if int(self.alloc.swa_available_size()) > before:
            self.count("swa_release_freed")

    def op_match(self) -> None:
        key, extra = self.random_key()
        self.do_match(key, extra)

    def op_lock(self) -> None:
        # A temporary lock (PrefillAdder._lock_node); some skip the full
        # lock, so an early SWA release can leave a device leaf unlocked.
        live = [i for i, nid in self.handles.items() if self.alive(nid)]
        if not live:
            return
        skip = (FULL,) if self.rng.random() < 0.4 else ()
        leaves = [i for i in live
                  if not self.cache.tree_core.node_by_id(self.handles[i]).children]
        pool = leaves if skip and leaves else live
        self.held.append(self.do_lock(self.rng.choice(pool), skip))

    def op_unlock(self) -> None:
        if self.held:
            lock = self.held.pop(self.rng.randrange(len(self.held)))
            ref = self.ops[lock]["ref"]
            if lock in self.held_released and not self.alive(self.handles[ref]):
                # A full-skipping lock whose SWA window was released holds
                # nothing; its node may be gone, and so is the receipt.
                self.receipts.pop(lock)
            else:
                self.do_unlock(ref, lock, lock in self.held_released)
            self.held_released.discard(lock)

    def op_swa_release_held(self) -> None:
        candidates = [i for i in self.held if i not in self.held_released
                      and self.receipts[i].component_lock_uuids.get(SWA) is not None]
        if not candidates:
            return
        lock = self.rng.choice(candidates)
        ref = self.ops[lock]["ref"]
        before = int(self.alloc.swa_available_size())
        self.cache.release_swa(TreeLock(self.handles[ref], self.receipts[lock].to_dec_params()))
        self.record({"op": "swa_release", "ref": ref, "lock": lock}, {})
        self.held_released.add(lock)
        self.count("swa_releases")
        if int(self.alloc.swa_available_size()) > before:
            self.count("swa_release_freed")

    def op_evict(self) -> None:
        rng = self.rng
        total_full, total_swa = self.cache.tree_core.total_size()
        full = swa = 0
        kind = rng.random()
        if kind < 0.35:
            full = rng.randint(1, int(total_full) // 2 + 1)
        elif kind < 0.8:
            swa = rng.randint(1, int(total_swa) // 2 + 1)
        else:
            full = rng.randint(1, int(total_full) // 3 + 1)
            swa = rng.randint(1, int(total_swa) // 3 + 1)
        plain = rng.random() < 0.3
        res = self.do_evict({"op": "evict", "full": full, "swa": swa, "plain": plain})
        self.count("evict" if plain else "evict_for_alloc")
        self.count("swa_tokens_evicted", res["swa"])
        self.count("full_tokens_evicted", res["full"])

    def do_evict(self, op):
        """A plain evict takes per-component counts. evict_for_alloc takes the
        allocation's demand (KVDemand) and evicts its shortfall; the op names
        each pool's shortfall, so the demand is what that pool can serve now
        plus the shortfall."""
        if op["plain"]:
            windows = {self.window_pool: op["swa"]} if op["swa"] else {}
            r = self.cache.evict(EvictParams(num_tokens=op["full"], window_num_tokens=windows))
        else:
            available = self.alloc.window_available_size(self.window_pool)
            windows = {self.window_pool: available + op["swa"]} if op["swa"] else {}
            full = self.alloc.owner_available_size() + op["full"] if op["full"] else 0
            r = self.cache.evict_for_alloc(KVDemand(full_tokens=full, window_tokens=windows))
        assert set(r.window_num_tokens_evicted) <= {self.window_pool}, r
        res = dict(full=int(r.num_tokens_evicted),
                   swa=int(r.window_num_tokens_evicted.get(self.window_pool, 0)),
                   mamba=int(r.mamba_num_evicted))
        self.record(op, dict(res))
        return res

    def op_evict_tree(self) -> None:
        self.do_evict_tree(self.rng.randint(1, self.size))

    def op_reset(self) -> None:
        if self.requests or self.held:
            return
        self.cache.reset()
        self.alloc.clear()
        self.handles.clear()
        self.record({"op": "reset"}, {"ok": True})
        self.count("resets")

    def protected_prefix_recovery(self) -> None:
        # A stale SWA cursor is below a protected prefix that ends inside an
        # evicted node. Those incoming IDs are canonical.
        page = PAGE_SIZE
        length = 2 * page + max(self.tail, 2 * page)
        key = list(range(1, length + 1))
        original = self.do_alloc(0, length, -1)
        retired = original[:2 * page]
        self.alloc.free_swa_segment(_tensor(retired), start_pos=0)
        self.record({"op": "free_swa_segment", "idx": retired, "start": 0}, {})
        leaf = self.do_insert(key, original, None, 0, 2 * page, None)
        lock = self.do_lock(leaf)
        fresh = self.do_alloc(0, length - page, -1)
        result = self.do_insert(key, original[:page] + fresh, None, page, 0, None)
        _, path = self.do_path(result)
        assert path == original
        assert self.alloc.full_available_size() == self.size - length
        assert self.alloc.swa_available_size() == self.size_swa - (length - page)
        self.do_unlock(leaf, lock, False)
        self.count("protected_prefix_recovery")
        self.op_reset()

    def run(self) -> None:
        self.protected_prefix_recovery()
        target_ops = len(self.ops) + self.num_ops
        weights = [("new_request", 5), ("grow", 2), ("window", 3), ("chunk", 3),
                   ("finish", 3), ("abort", 1), ("swa_release", 2), ("match", 2),
                   ("lock", 1.5), ("unlock", 1), ("swa_release_held", 1), ("evict", 4),
                   ("evict_tree", 1), ("reset", 0.2)]
        names = [n for n, _ in weights]
        cumulative = [w for _, w in weights]
        while len(self.ops) < target_ops:
            getattr(self, f"op_{self.rng.choices(names, weights=cumulative)[0]}")()
        while self.requests:
            self.op_finish()
        while self.held:
            self.op_unlock()
        self.op_reset()

    def replay(self, ops):
        for op in ops:
            kind = op["op"]
            if kind == "match":
                self.do_match(op["key"], op["extra"])
            elif kind == "path":
                self.do_path(op["ref"])
            elif kind == "insert":
                self.do_insert(op["key"], op["value"], op["extra"], op["prev"], op["swa"], op["branch"])
            elif kind == "lock":
                self.do_lock(op["ref"], tuple(ComponentType[x.upper()] for x in op["skip"]))
            elif kind == "unlock":
                self.do_unlock(op["ref"], op["lock"], op["skip_swa"])
            elif kind == "swa_release":
                self.cache.release_swa(TreeLock(self.handles[op["ref"]], self.receipts[op["lock"]].to_dec_params()))
                self.record(op, {})
            elif kind == "evict":
                self.do_evict(op)
            elif kind == "evict_tree":
                self.do_evict_tree(op["n"])
            elif kind == "alloc":
                out = self.alloc.alloc(op["need"])
                self.record(op, dict(out=None if out is None else _ints(out)))
            elif kind == "extend":
                out = self.alloc.alloc_extend(_tensor(op["prefix"]), _tensor(op["prefix"]),
                    _tensor(op["seq"]), _tensor(op["seq"]), _tensor(op["last"]), op["n"])
                self.record(op, dict(out=None if out is None else _ints(out)))
            elif kind == "free_swa_segment":
                self.alloc.free_swa_segment(_tensor(op["idx"]), start_pos=op["start"])
                self.record(op, {})
            elif kind == "free_row":
                self.free_row(op["segments"], op["floor"])
            elif kind == "reset":
                self.op_reset()
            else:
                raise AssertionError(kind)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--page-size", type=int, default=1,
                        help="tree and allocator page size (read before the upstream imports)")
    parser.add_argument("--window", type=int, required=True, help="sliding_window_size")
    parser.add_argument("--seeds", default="0-7")
    parser.add_argument("--ops", type=int, default=300)
    parser.add_argument("--out", required=True)
    parser.add_argument("--backend", choices=("python", "rust"), default="python")
    parser.add_argument("--input", type=Path)
    parser.add_argument("--both", action="store_true", help="Replay generated operations on production Rust too")
    args = parser.parse_args()
    paged.alloc_extend_kernel = _Launcher(_alloc_extend_cpu)
    paged.alloc_decode_kernel = _Launcher(_alloc_decode_cpu)
    os.makedirs(args.out, exist_ok=True)
    if args.input:
        doc = json.loads(args.input.read_text())
        assert doc["page_size"] == PAGE_SIZE and doc["window"] == args.window
        driver = Driver(0, 0, args.window)
        assert (driver.size, driver.size_swa) == (doc["size"], doc["size_swa"])
        driver.replay(doc["ops"])
        (Path(args.out) / (args.input.stem + f".{args.backend}.jsonl")).write_text("\n".join(driver.trace) + "\n")
        return 0
    assert args.backend == "python", "generate with Python, replay identical operations with either backend"
    for seed in parse_seeds(args.seeds):
        driver = Driver(seed, args.ops, args.window)
        driver.run()
        with open(os.path.join(args.out, f"ops_{seed}.json"), "w") as f:
            json.dump({"page_size": PAGE_SIZE, "window": args.window, "size": driver.size,
                       "size_swa": driver.size_swa, "ops": driver.ops}, f,
                      separators=(",", ":"))
        with open(os.path.join(args.out, f"upstream_{seed}.jsonl"), "w") as f:
            f.write("\n".join(driver.trace) + "\n")
        counts: dict[str, int] = {}
        for op in driver.ops:
            counts[op["op"]] = counts.get(op["op"], 0) + 1
        with open(os.path.join(args.out, f"stats_{seed}.json"), "w") as f:
            json.dump({**{f"op_{k}": v for k, v in counts.items()}, **driver.stats}, f)
        if args.both:
            os.environ["SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND"] = "rust"
            rust = Driver(seed, 0, args.window)
            rust.replay(driver.ops)
            (Path(args.out) / f"rust_{seed}.jsonl").write_text("\n".join(rust.trace) + "\n")
            os.environ["SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND"] = "python"
        print(f"seed {seed}: operations={len(driver.ops)}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
