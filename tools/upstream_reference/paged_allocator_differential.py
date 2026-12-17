#!/usr/bin/env python3
"""Differential harness: SGLang's PagedTokenToKVPoolAllocator vs
qvac_grid::PagedTokenToKVPoolAllocator.

Drives the real ``PagedTokenToKVPoolAllocator`` with a seeded random
sequence of scheduler-like operations (batched extends and decodes on
page-aligned request rows, direct page allocations, free / free_segment /
free_page_ids, free groups, need_sort staging) and writes:

  <out>/ops_<seed>.json       the operation sequence (input for the C++ replay)
  <out>/upstream_<seed>.jsonl one canonical trace line per op: the indices
                              returned and the free list after the op

The C++ driver ``qvac_grid_paged_token_to_kv_pool_allocator_replay ops.json``
prints the same trace for the C++ class, so the two files must be
byte-identical.

The allocator fills out_cache_loc with the Triton kernels alloc_extend_kernel
and alloc_decode_kernel. With --device cuda those run as they are. On CPU
(--device cpu, the default) alloc_extend_kernel is replaced by the allocator
module's own ``alloc_extend_naive`` and alloc_decode_kernel by a line-for-line
transcription of the kernel; everything else is the reference code.

Usage (on the box, with the venv of the reference checkout):
  CUDA_VISIBLE_DEVICES= <sglang-venv>/bin/python \\
      tools/upstream_reference/paged_allocator_differential.py --seeds 0-9 \\
      --ops 300 --page-size 64 [--need-sort] --out ~/temp/alloc_diff
"""

from __future__ import annotations

import argparse
import json
import os
import random

import torch

from sglang.srt.mem_cache.allocator import paged
from sglang.srt.mem_cache.allocator.paged import (
    PagedTokenToKVPoolAllocator,
    alloc_extend_naive,
)


class _Launcher:
    """Stands in for a @triton.jit function: kernel[grid](*args)."""

    def __init__(self, function):
        self.function = function

    def __getitem__(self, grid):
        return lambda *args: self.function(grid, *args)


def _alloc_extend_cpu(grid, prefix_lens, seq_lens, last_loc, free_pages, out_indices,
                      bs_upper, page_size):
    alloc_extend_naive(prefix_lens, seq_lens, last_loc, free_pages, out_indices,
                       page_size, out_indices.device)


def _alloc_decode_cpu(grid, seq_lens, last_loc, free_pages, out_indices, bs_upper,
                      page_size):
    # alloc_decode_kernel, one program per row.
    for pid in range(grid[0]):
        seq_len = int(seq_lens[pid])
        pre_lens = [int(s) - 1 if j <= pid else int(s) for j, s in enumerate(seq_lens[:pid + 1])]
        new = [(int(seq_lens[j]) + page_size - 1) // page_size
               - (pre_lens[j] + page_size - 1) // page_size for j in range(pid + 1)]
        self_new = (seq_len + page_size - 1) // page_size - (seq_len - 1 + page_size - 1) // page_size
        start = sum(new) - self_new
        if self_new == 0:
            out_indices[pid] = last_loc[pid] + 1
        elif start < free_pages.numel():
            # Past the end the kernel reads garbage; alloc_decode then
            # returns None without using it.
            out_indices[pid] = free_pages[start] * page_size


def _pages_needed(prefix, seq, page_size):
    return sum((s + page_size - 1) // page_size - (p + page_size - 1) // page_size
               for p, s in zip(prefix, seq))


class Driver:
    def __init__(self, seed, num_ops, page_size, num_pages, need_sort, device):
        self.rng = random.Random(seed)
        self.num_ops = num_ops
        self.page_size = page_size
        self.device = device
        self.alloc = PagedTokenToKVPoolAllocator(
            num_pages * page_size, page_size, torch.int64, device, None, need_sort)
        self.rows: dict[int, list[int]] = {}
        self.blobs: list[list[int]] = []
        self.next_rid = 0
        self.in_group = False
        self.ops = []
        self.trace = []

    def tensor(self, values):
        return torch.tensor(values, dtype=torch.int64, device=self.device)

    def available_pages(self):
        return self.alloc.available_size() // self.page_size

    def record(self, op, out):
        free = [int(x) for x in self.alloc.free_pages.tolist()]
        staged = [int(x) for t in self.alloc.staged_pages for x in t.tolist()]
        self.ops.append(op)
        self.trace.append(json.dumps({"out": out, "free": free, "staged": staged,
                                      "avail": int(self.alloc.available_size())},
                                     separators=(",", ":")))

    # -- operations ------------------------------------------------------

    def demand_allowed(self, pages):
        # The scheduler checks capacity first; sometimes ask for too much to
        # cover the None path, never against an empty pool (the kernel then
        # reads past the free list; the scheduler never does that).
        if pages <= self.available_pages():
            return True
        return self.available_pages() > 0 and self.rng.random() < 0.15

    def op_extend(self):
        ps = self.page_size
        rids = []
        live = list(self.rows)
        self.rng.shuffle(live)
        for rid in live[: self.rng.randint(0, 3)]:
            rids.append(rid)
        for _ in range(self.rng.randint(0 if rids else 1, 2)):
            rids.append(self.next_rid)
            self.rows[self.next_rid] = []
            self.next_rid += 1
        prefix = [len(self.rows[r]) for r in rids]
        seq = [p + self.rng.choice([1, 2, ps - 1, ps, ps + 1, self.rng.randint(1, 3 * ps)])
               for p in prefix]
        last = [self.rows[r][-1] if self.rows[r] else -1 for r in rids]
        if not self.demand_allowed(_pages_needed(prefix, seq, ps)):
            for r in rids:
                if not self.rows[r]:
                    del self.rows[r]
            return
        n = sum(s - p for p, s in zip(prefix, seq))
        out = self.alloc.alloc_extend(self.tensor(prefix), self.tensor(prefix).cpu(),
                                      self.tensor(seq), self.tensor(seq).cpu(),
                                      self.tensor(last), n)
        result = None
        if out is not None:
            result = [int(x) for x in out.tolist()]
            offset = 0
            for r, p, s in zip(rids, prefix, seq):
                self.rows[r].extend(result[offset: offset + s - p])
                offset += s - p
        for r in rids:
            if not self.rows[r]:
                del self.rows[r]
        self.record({"op": "extend", "prefix": prefix, "seq": seq, "last": last, "n": n},
                    result)

    def op_decode(self):
        live = list(self.rows)
        if not live:
            return
        self.rng.shuffle(live)
        rids = live[: self.rng.randint(1, min(6, len(live)))]
        seq = [len(self.rows[r]) + 1 for r in rids]
        last = [self.rows[r][-1] for r in rids]
        new_pages = sum(1 for s in seq if s % self.page_size == 1)
        if not self.demand_allowed(new_pages):
            return
        out = self.alloc.alloc_decode(self.tensor(seq), self.tensor(seq).cpu(), self.tensor(last))
        result = None
        if out is not None:
            result = [int(x) for x in out.tolist()]
            for r, slot in zip(rids, result):
                self.rows[r].append(slot)
        self.record({"op": "decode", "seq": seq, "last": last}, result)

    def op_alloc(self):
        need = self.rng.randint(1, 3) * self.page_size
        if not self.demand_allowed(need // self.page_size):
            return
        out = self.alloc.alloc(need)
        result = None
        if out is not None:
            result = [int(x) for x in out.tolist()]
            self.blobs.append(result)
        self.record({"op": "alloc", "need": need}, result)

    def op_free(self):
        ps = self.page_size
        choices = list(self.rows)
        if not choices and not self.blobs:
            return
        if self.blobs and (not choices or self.rng.random() < 0.2):
            blob = self.blobs.pop(self.rng.randrange(len(self.blobs)))
            self.alloc.free(self.tensor(blob))
            self.record({"op": "free", "idx": blob}, None)
            return
        rid = self.rng.choice(choices)
        row = self.rows[rid]
        mode = self.rng.choice(["free", "segment", "page_ids", "tail"])
        if mode == "tail" and len(row) > ps:
            # Keep the first k pages, free the rest as one segment.
            keep = self.rng.randint(1, (len(row) - 1) // ps) * ps
            segment, self.rows[rid] = row[keep:], row[:keep]
            self.alloc.free_segment(self.tensor(segment), start_pos=keep)
            self.record({"op": "free_segment", "idx": segment, "start": keep}, None)
            return
        del self.rows[rid]
        if mode == "segment":
            self.alloc.free_segment(self.tensor(row), start_pos=0)
            self.record({"op": "free_segment", "idx": row, "start": 0}, None)
        elif mode == "page_ids":
            pages = [x // ps for x in row[::ps]]
            self.rng.shuffle(pages)
            self.alloc.free_page_ids(self.tensor(pages))
            self.record({"op": "free_page_ids", "pages": pages}, None)
        else:
            shuffled = row[:]
            self.rng.shuffle(shuffled)
            self.alloc.free(self.tensor(shuffled))
            self.record({"op": "free", "idx": shuffled}, None)

    def op_group(self):
        self.alloc.free_group_begin()
        self.record({"op": "group_begin"}, None)
        for _ in range(self.rng.randint(0, 4)):
            self.op_free()
        self.alloc.free_group_end()
        self.record({"op": "group_end"}, None)

    def op_merge(self):
        self.alloc.merge_and_sort_free()
        self.record({"op": "merge"}, None)

    def run(self):
        weights = [("extend", 5), ("decode", 6), ("free", 4), ("alloc", 1), ("group", 1),
                   ("merge", 1)]
        names = [n for n, _ in weights]
        cumulative = [w for _, w in weights]
        while len(self.ops) < self.num_ops:
            name = self.rng.choices(names, weights=cumulative)[0]
            getattr(self, f"op_{name}")()
        self.alloc.clear()
        self.rows.clear()
        self.record({"op": "clear"}, None)


def parse_seeds(text):
    if "-" in text:
        first, last = text.split("-")
        return list(range(int(first), int(last) + 1))
    return [int(s) for s in text.split(",")]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", default="0-4")
    parser.add_argument("--ops", type=int, default=300)
    parser.add_argument("--page-size", type=int, default=64)
    parser.add_argument("--num-pages", type=int, default=24)
    parser.add_argument("--need-sort", action="store_true")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    if args.device == "cpu":
        paged.alloc_extend_kernel = _Launcher(_alloc_extend_cpu)
        paged.alloc_decode_kernel = _Launcher(_alloc_decode_cpu)
    os.makedirs(args.out, exist_ok=True)
    for seed in parse_seeds(args.seeds):
        driver = Driver(seed, args.ops, args.page_size, args.num_pages, args.need_sort,
                        args.device)
        driver.run()
        with open(os.path.join(args.out, f"ops_{seed}.json"), "w") as f:
            json.dump({"page_size": args.page_size, "size": args.num_pages * args.page_size,
                       "need_sort": args.need_sort, "ops": driver.ops}, f)
        with open(os.path.join(args.out, f"upstream_{seed}.jsonl"), "w") as f:
            f.write("\n".join(driver.trace) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
