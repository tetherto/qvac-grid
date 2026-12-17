#!/usr/bin/env python3
"""Differential harness: SGLang's SWATokenToKVPoolAllocator vs
qvac_grid::SWATokenToKVPoolAllocator.

Drives the real ``SWATokenToKVPoolAllocator`` (two
``TokenToKVPoolAllocator`` at page size 1, two ``PagedTokenToKVPoolAllocator``
above it, and the full-to-SWA index mapping) with seeded random sequences of
the calls its callers make: the scheduler's allocations (``alloc`` at page
size 1, ``alloc_extend`` / ``alloc_decode`` above it, PD decode's
``alloc_extend_swa_tail``), sliding-window eviction (``free_swa_segment`` /
``free_swa``), request release through ``free_kv_row_segments``
(``free_full_segments`` below the SWA floor, ``free_segments`` above it),
``free`` / ``free_segment`` / ``free_full`` / ``free_full_segment``, the SWA
component's locked-full recovery (``translate_loc_from_full_to_swa``,
``set_full_to_swa_mapping``, ``clear_full_to_swa_mapping``,
``free_full_segment``), free groups and ``clear``. Requests keep the
allocator's invariant: tokens below the SWA floor have no SWA peer and the
last token of a request that still grows has one.

For every (page size, full size, SWA size, need_sort) of the grid it writes,
under <out>/p<page>_f<full>_s<swa>_n<need_sort>/:

  ops_<seed>.json       the operation sequence (input for the C++ replay)
  upstream_<seed>.jsonl one canonical trace line per op: the result, both
                        sub-allocators' free lists (free and staged /
                        release_pages), the full and SWA available sizes,
                        the non-zero mapping entries as runs
                        [first index, first value, length] of consecutive
                        indices with consecutive values, and the trailing
                        mapping entry

The C++ driver ``qvac_grid_swa_token_to_kv_pool_allocator_replay ops.json``
prints the same trace for the C++ class, so the two files must be
byte-identical.

Sizes are in pages of the page size (of 8 tokens at page size 1, where row
lengths scale the same way). The paged allocators fill out_cache_loc with the
Triton kernels alloc_extend_kernel and alloc_decode_kernel; on CPU (the only
mode) they are replaced exactly as in paged_allocator_differential.py:
the module's own ``alloc_extend_naive`` and a line-for-line transcription of
alloc_decode_kernel. Everything else is the reference code. The allocator
invariants run at SGLANG_INVARIANT_CHECK=2 (strict), so a sequence that breaks
a caller contract fails here instead of producing a trace.

Usage (on the box, with the venv of the reference checkout):
  CUDA_VISIBLE_DEVICES= <sglang-venv>/bin/python \\
      tools/upstream_reference/swa_allocator_differential.py --seeds 0-4 \\
      --ops 300 --page-sizes 1,4,16,64,256 --sizes 24:24,24:12,12:24,32:8 \\
      --need-sort 0,1 --out ~/temp/swa_alloc_diff
"""

from __future__ import annotations

import argparse
import json
import os
import random

# Strict: the swa.peer_mapped / swa.peer_released invariant checks raise.
os.environ["SGLANG_INVARIANT_CHECK"] = "2"

import torch  # noqa: E402

from paged_allocator_differential import (  # noqa: E402
    _alloc_decode_cpu,
    _alloc_extend_cpu,
    _Launcher,
    _pages_needed,
    parse_seeds,
)
from sglang.srt.mem_cache.allocator import paged  # noqa: E402
from sglang.srt.mem_cache.allocator.swa import SWATokenToKVPoolAllocator  # noqa: E402
from sglang.srt.mem_cache.base_swa_memory_pool import BaseSWAKVPool  # noqa: E402
from sglang.srt.mem_cache.common import free_kv_row_segments  # noqa: E402
from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool  # noqa: E402


class _MappingOnlySWAPool(BaseSWAKVPool):
    """The allocator's view of its SWA KV pool: the mapping registration and
    translate_loc_from_full_to_swa, both taken unchanged from SWAKVPool. The
    allocator never touches KV data, so there are no buffers."""

    full_kv_pool = None
    swa_kv_pool = None
    full_to_swa_index_mapping = None
    register_mapping = SWAKVPool.register_mapping
    translate_loc_from_full_to_swa = SWAKVPool.translate_loc_from_full_to_swa

    def __init__(self):  # noqa: D107 - KVCache.__init__ allocates buffers
        pass

    def get_key_buffer(self, layer_id):
        raise NotImplementedError

    def get_value_buffer(self, layer_id):
        raise NotImplementedError

    def get_kv_buffer(self, layer_id):
        raise NotImplementedError

    def set_kv_buffer(self, *args, **kwargs):
        raise NotImplementedError

    def get_state_buf_infos(self):
        raise NotImplementedError


def _tensor(values):
    return torch.tensor(values, dtype=torch.int64)


def _free_lists(allocator):
    free = [int(x) for x in allocator.free_pages.tolist()]
    if hasattr(allocator, "staged_pages"):
        staged = [int(x) for t in allocator.staged_pages for x in t.tolist()]
    else:
        staged = [int(x) for x in allocator.release_pages.tolist()]
    return free, staged


def _mapping_runs(mapping):
    """Maximal runs of non-zero entries with consecutive indices and values."""
    values = mapping[:-1]
    index = torch.nonzero(values).flatten()
    if index.numel() == 0:
        return []
    value = values[index]
    starts = torch.ones(index.numel(), dtype=torch.bool)
    starts[1:] = (index[1:] != index[:-1] + 1) | (value[1:] != value[:-1] + 1)
    first = torch.nonzero(starts).flatten().tolist()
    bounds = first + [index.numel()]
    index, value = index.tolist(), value.tolist()
    return [[index[s], value[s], e - s] for s, e in zip(bounds, bounds[1:])]


class Row:
    """One request's kv row: kv[0:base] freed, kv[base:floor] full slots whose
    SWA peers are gone (floor is swa_evicted_seqlen), kv[floor:] both."""

    def __init__(self, kv=None, base=0, floor=0):
        self.kv = kv if kv is not None else []
        self.base = base
        self.floor = floor


class Driver:
    def __init__(self, seed, num_ops, page_size, full_pages, swa_pages, need_sort):
        self.rng = random.Random(seed)
        self.num_ops = num_ops
        self.ps = page_size
        # Row lengths and sizes scale with the page, or with 8 tokens at page 1.
        self.unit = page_size if page_size > 1 else 8
        self.size = full_pages * self.unit
        self.size_swa = swa_pages * self.unit
        self.window = self.rng.choice([self.unit, 2 * self.unit, 3 * self.unit - 1])
        self.alloc = SWATokenToKVPoolAllocator(
            self.size, self.size_swa, page_size, torch.int64, "cpu", _MappingOnlySWAPool(),
            need_sort)
        self.rows: list[Row] = []
        self.ops = []
        self.trace = []

    # -- bookkeeping -------------------------------------------------------

    def record(self, op, out):
        full_free, full_staged = _free_lists(self.alloc.full_attn_allocator)
        swa_free, swa_staged = _free_lists(self.alloc.swa_attn_allocator)
        mapping = self.alloc.full_to_swa_index_mapping
        self.ops.append(op)
        self.trace.append(json.dumps(
            {"out": out, "full_free": full_free, "full_staged": full_staged,
             "swa_free": swa_free, "swa_staged": swa_staged,
             "avail": [int(self.alloc.full_available_size()),
                       int(self.alloc.swa_available_size())],
             "map": _mapping_runs(mapping), "tail": int(mapping[-1])},
            separators=(",", ":")))

    def available_pages(self):
        return min(self.alloc.full_available_size(),
                   self.alloc.swa_available_size()) // self.ps

    def demand_allowed(self, pages):
        # The scheduler checks capacity first; sometimes ask for too much to
        # cover the None paths.
        return pages <= self.available_pages() or self.rng.random() < 0.15

    def growing(self, row):
        # Its last token still has an SWA peer, so it can extend and decode.
        return len(row.kv) > max(row.base, row.floor)

    def window_floor(self, row):
        # evict_swa: pre_len - max(window, page_size), down to a page.
        threshold = len(row.kv) - max(self.window, self.ps)
        if self.ps > 1:
            threshold = threshold // self.ps * self.ps
        return max(row.floor, threshold)

    def delta(self):
        unit = self.unit
        return self.rng.choice([1, 2, unit - 1, unit, unit + 1, self.rng.randint(1, 3 * unit)])

    def aligned_cuts(self, lo, hi):
        """Page-aligned positions strictly between lo and hi."""
        first = (lo // self.ps + 1) * self.ps
        return list(range(first, hi, self.ps))

    def drop(self, row):
        self.rows.remove(row)

    # -- allocation ------------------------------------------------------

    def op_extend(self):
        live = [r for r in self.rows if self.growing(r)]
        self.rng.shuffle(live)
        batch = live[: self.rng.randint(0, 3)]
        for _ in range(self.rng.randint(0 if batch else 1, 2)):
            batch.append(Row())
        prefix = [len(r.kv) for r in batch]
        seq = [p + self.delta() for p in prefix]
        last = [r.kv[-1] if r.kv else -1 for r in batch]
        n = sum(s - p for p, s in zip(prefix, seq))
        if self.ps == 1:
            if not self.demand_allowed(n):
                return
            out = self.alloc.alloc(n)
            op = {"op": "alloc", "need": n}
        else:
            if not self.demand_allowed(_pages_needed(prefix, seq, self.ps)):
                return
            out = self.alloc.alloc_extend(_tensor(prefix), _tensor(prefix), _tensor(seq),
                                          _tensor(seq), _tensor(last), n)
            op = {"op": "extend", "prefix": prefix, "seq": seq, "last": last, "n": n}
        result = None
        if out is not None:
            result = [int(x) for x in out.tolist()]
            offset = 0
            for row, p, s in zip(batch, prefix, seq):
                row.kv.extend(result[offset: offset + s - p])
                offset += s - p
                if row not in self.rows:
                    self.rows.append(row)
        self.record(op, result)

    def op_decode(self):
        live = [r for r in self.rows if self.growing(r)]
        if not live:
            return
        self.rng.shuffle(live)
        batch = live[: self.rng.randint(1, min(6, len(live)))]
        seq = [len(r.kv) + 1 for r in batch]
        last = [r.kv[-1] for r in batch]
        if self.ps == 1:
            if not self.demand_allowed(len(batch)):
                return
            out = self.alloc.alloc(len(batch))
            op = {"op": "alloc", "need": len(batch)}
        else:
            if not self.demand_allowed(sum(1 for s in seq if s % self.ps == 1)):
                return
            out = self.alloc.alloc_decode(_tensor(seq), _tensor(seq), _tensor(last))
            op = {"op": "decode", "seq": seq, "last": last}
        result = None
        if out is not None:
            result = [int(x) for x in out.tolist()]
            for row, slot in zip(batch, result):
                row.kv.append(slot)
        self.record(op, result)

    def op_swa_tail(self):
        # PD decode prealloc: full KV for the whole row, SWA for its tail only.
        if self.ps == 1:
            return
        fill = self.rng.randint(1, 4 * self.unit)
        floor = self.rng.randrange(0, fill // self.ps + 1) * self.ps
        tail = fill - floor
        demand = max((fill + self.ps - 1) // self.ps, (tail + self.ps - 1) // self.ps)
        if not self.demand_allowed(demand):
            return
        out = self.alloc.alloc_extend_swa_tail(
            prefix_lens=_tensor([0]), prefix_lens_cpu=_tensor([0]), seq_lens=_tensor([fill]),
            seq_lens_cpu=_tensor([fill]), last_loc=_tensor([-1]), extend_num_tokens=fill,
            swa_tail_len=tail)
        result = None
        if out is not None:
            result = [int(x) for x in out.tolist()]
            self.rows.append(Row(list(result), 0, floor))
        self.record({"op": "swa_tail", "prefix": [0], "seq": [fill], "last": [-1], "n": fill,
                     "tail": tail}, result)

    # -- frees -----------------------------------------------------------

    def op_evict_swa(self):
        # Sliding-window eviction (evict_swa, or the SWA component's
        # FreeComponentDeviceSlot / free_swa for a set of slots).
        candidates = [r for r in self.rows if self.window_floor(r) > r.floor]
        if not candidates:
            return
        row = self.rng.choice(candidates)
        new_floor = self.window_floor(row)
        index = row.kv[row.floor:new_floor]
        if self.rng.random() < 0.7:
            self.alloc.free_swa_segment(_tensor(index), start_pos=row.floor)
            self.record({"op": "free_swa_segment", "idx": index, "start": row.floor}, None)
        else:
            index = index[:]
            self.rng.shuffle(index)
            self.alloc.free_swa(_tensor(index))
            self.record({"op": "free_swa", "idx": index}, None)
        row.floor = new_floor

    def op_free_full(self):
        # A tree node whose SWA side is gone frees its full side
        # (FreeDeviceKVFullOnly).
        candidates = [r for r in self.rows if r.floor > r.base]
        if not candidates:
            return
        row = self.rng.choice(candidates)
        index = row.kv[row.base:row.floor]
        if self.rng.random() < 0.7:
            self.alloc.free_full_segment(_tensor(index), start_pos=0)
            self.record({"op": "free_full_segment", "idx": index, "start": 0}, None)
        else:
            index = index[:]
            self.rng.shuffle(index)
            self.alloc.free_full(_tensor(index))
            self.record({"op": "free_full", "idx": index}, None)
        row.base = row.floor
        if row.base == len(row.kv):
            self.drop(row)

    def op_release(self):
        # Request release: free_kv_row_segments over [base, len), in up to
        # three page-aligned segments, split at the SWA floor.
        if not self.rows:
            return
        row = self.rng.choice(self.rows)
        cuts = self.aligned_cuts(row.base, len(row.kv))
        cuts = sorted(self.rng.sample(cuts, min(len(cuts), self.rng.randint(0, 2))))
        bounds = [row.base] + cuts + [len(row.kv)]
        segments = [(row.kv[s:e], s) for s, e in zip(bounds, bounds[1:])]
        free_kv_row_segments(self.alloc, [(_tensor(i), s) for i, s in segments],
                             window_evicted_seqlen=row.floor)
        self.record({"op": "release", "segments": [[i, s] for i, s in segments],
                     "floor": row.floor}, None)
        self.drop(row)

    def op_free(self):
        # ScheduleBatch-style free of a whole row as a slot set. At page 1
        # free_swa needs every slot paired.
        candidates = [r for r in self.rows if self.ps > 1 or r.floor == r.base]
        if not candidates:
            return
        row = self.rng.choice(candidates)
        index = row.kv[row.base:]
        self.rng.shuffle(index)
        self.alloc.free(_tensor(index))
        self.record({"op": "free", "idx": index}, None)
        self.drop(row)

    def op_free_tail(self):
        # free_segment of a row's tail (a duplicate tail the tree already has).
        candidates = []
        for row in self.rows:
            lo = max(row.base, row.floor) + self.ps
            cuts = [k for k in self.aligned_cuts(lo - 1, len(row.kv)) if k >= lo]
            if cuts:
                candidates.append((row, cuts))
        if not candidates:
            return
        row, cuts = self.rng.choice(candidates)
        keep = self.rng.choice(cuts)
        tail = row.kv[keep:]
        self.alloc.free_segment(_tensor(tail), start_pos=keep)
        self.record({"op": "free_segment", "idx": tail, "start": keep}, None)
        del row.kv[keep:]

    def op_recover(self):
        # SWA component RecoverSWAWithLockedFull: a node whose SWA side is gone
        # (kept) takes the SWA pages of a request's freshly computed copy of
        # the same tokens (incoming), whose full side is then freed.
        kept_rows = [r for r in self.rows if r.floor > r.base]
        self.rng.shuffle(kept_rows)
        for kept_row in kept_rows:
            m = kept_row.floor - kept_row.base
            donors = []
            for r in self.rows:
                if r is kept_row or r.base != r.floor:
                    continue
                limit = len(r.kv) - max(self.window, self.ps)
                if self.ps > 1:
                    limit = limit // self.ps * self.ps
                if r.floor + m <= limit:
                    donors.append(r)
            if not donors:
                continue
            donor = self.rng.choice(donors)
            kept = kept_row.kv[kept_row.base:kept_row.floor]
            incoming = donor.kv[donor.floor:donor.floor + m]
            swa_value = self.alloc.translate_loc_from_full_to_swa(_tensor(incoming))
            self.alloc.set_full_to_swa_mapping(_tensor(kept), swa_value)
            self.alloc.clear_full_to_swa_mapping(_tensor(incoming))
            self.alloc.free_full_segment(_tensor(incoming), start_pos=0)
            self.record({"op": "recover", "kept": kept, "incoming": incoming},
                        [int(x) for x in swa_value.tolist()])
            kept_row.floor = kept_row.base
            donor.base = donor.floor = donor.floor + m
            return

    def op_translate(self):
        slots = [s for r in self.rows for s in r.kv[r.base:]]
        picked = self.rng.sample(slots, min(len(slots), self.rng.randint(0, 6))) + [-1]
        self.rng.shuffle(picked)
        out = self.alloc.translate_loc_from_full_to_swa(_tensor(picked))
        self.record({"op": "translate", "idx": picked}, [int(x) for x in out.tolist()])

    def op_group(self):
        self.alloc.free_group_begin()
        self.record({"op": "group_begin"}, None)
        frees = ["release", "free", "evict_swa", "free_full", "free_tail", "recover"]
        for _ in range(self.rng.randint(0, 4)):
            getattr(self, f"op_{self.rng.choice(frees)}")()
        self.alloc.free_group_end()
        self.record({"op": "group_end"}, None)

    def run(self):
        weights = [("extend", 5), ("decode", 6), ("swa_tail", 1), ("evict_swa", 3),
                   ("release", 3), ("free", 1), ("free_full", 1), ("free_tail", 1),
                   ("recover", 1), ("translate", 1), ("group", 1)]
        names = [n for n, _ in weights]
        cumulative = [w for _, w in weights]
        while len(self.ops) < self.num_ops:
            name = self.rng.choices(names, weights=cumulative)[0]
            getattr(self, f"op_{name}")()
        self.alloc.clear()
        self.rows.clear()
        self.record({"op": "clear"}, None)


def parse_sizes(text):
    return [tuple(int(v) for v in pair.split(":")) for pair in text.split(",")]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", default="0-4")
    parser.add_argument("--ops", type=int, default=300)
    parser.add_argument("--page-sizes", default="1,4,16,64,256")
    parser.add_argument("--sizes", default="24:24,24:12,12:24,32:8",
                        help="full:swa pool sizes in pages")
    parser.add_argument("--need-sort", default="0,1")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    paged.alloc_extend_kernel = _Launcher(_alloc_extend_cpu)
    paged.alloc_decode_kernel = _Launcher(_alloc_decode_cpu)
    for page_size in (int(p) for p in args.page_sizes.split(",")):
        for full_pages, swa_pages in parse_sizes(args.sizes):
            for need_sort in (bool(int(n)) for n in args.need_sort.split(",")):
                out = os.path.join(args.out,
                                   f"p{page_size}_f{full_pages}_s{swa_pages}_n{int(need_sort)}")
                os.makedirs(out, exist_ok=True)
                for seed in parse_seeds(args.seeds):
                    driver = Driver(seed, args.ops, page_size, full_pages, swa_pages, need_sort)
                    driver.run()
                    with open(os.path.join(out, f"ops_{seed}.json"), "w") as f:
                        json.dump({"page_size": page_size, "size": driver.size,
                                   "size_swa": driver.size_swa, "need_sort": need_sort,
                                   "window": driver.window, "ops": driver.ops}, f)
                    with open(os.path.join(out, f"upstream_{seed}.jsonl"), "w") as f:
                        f.write("\n".join(driver.trace) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
