#!/usr/bin/env python3
"""HybridPrefixCache against SGLang's request cache lifecycle.

  hybrid_prefix_cache_differential.py <upstream venv> <replay binary> <harness> <device>

Runs tools/upstream_reference/hybrid_cache_lifecycle.py (the reference Req,
ScheduleBatch, HybridReqToTokenPool, PagedTokenToKVPoolAllocator and
UnifiedRadixCache at page 64, pools on CUDA device <device>) for seeds 0-2 x
200 scheduling rounds in each of four modes (plain decode or EAGLE
speculative decoding, each with and without overlap scheduling), and in a
pressure mode (requests that outgrow a 6-page pool, 600 rounds), each at
--hybrid-cache-checkpoints-level 3 and at the default 2; replays
every ops file through qvac_grid_hybrid_prefix_cache_replay and requires the
two traces (allocations, track plans, copy-on-write, request rows and
recurrent slots, retraction results, free lists, tree sizes) to be
byte-identical. Every decode step runs the reference update_running_batch
memory check (check_decode_mem, retract_decode with release_req) and the
replay runs SchedulerLoop's (check_decode_mem_or_retract with the prefix
cache's hooks). It also requires the runs to have exercised KV and recurrent
eviction, prefix hits with copy-on-write, chunked prefill, checkpoint
tracking, forced retraction, retraction because the step did not fit (at
least two in every pressure seed), the abort of the last request, aborts of
running requests and of the chunked request.
"""

from __future__ import annotations

import collections
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

POOLS = ["--kv-pages", "24", "--mamba-slots", "18", "--chunk-pages", "3", "--rounds", "200"]
MODES = {"plain": [], "overlap": ["--overlap"], "spec": ["--spec"],
         "spec_overlap": ["--spec", "--overlap"],
         "pressure": ["--pressure", "--kv-pages", "6", "--rounds", "600"]}
# Each mode at checkpoint level 3 (every chunk and tracking boundary) and at
# the default level 2 (branching points and request ends, one state per
# path).
MODES = {**{mode: flags + ["--checkpoints-level", "3"] for mode, flags in MODES.items()},
         **{f"level2_{mode}": flags + ["--checkpoints-level", "2"]
            for mode, flags in MODES.items()}}
SEEDS = range(3)
REQUIRED = ("kv_evictions", "mamba_evictions", "cow", "branching", "chunks", "tracked",
            "forced_retractions", "natural_retractions", "retract_aborts", "aborts",
            "chunk_aborts")


def run(venv, replay, harness, device, scratch, *, generate=True) -> int:
    python = os.path.join(venv, "bin", "python")
    failures = []
    coverage = collections.Counter()
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", SGLANG_RUST_BUILD_MODE="never")
    for mode, flags in MODES.items():
        out = os.path.join(scratch, mode)
        # Later flags win: a mode may change the pools and rounds.
        if generate:
            subprocess.run([python, "-W", "ignore", harness, "--seeds", "0-2",
                            "--page-size", "64", "--device", device, "--out", out]
                           + POOLS + flags,
                           check=True, env=env)
        for seed in SEEDS:
            native = subprocess.run(
                [replay, os.path.join(out, f"ops_{seed}.json")],
                check=True, capture_output=True, text=True).stdout
            with open(os.path.join(out, f"upstream_{seed}.jsonl")) as f:
                upstream = f.read()
            Path(out, f"native_{seed}.jsonl").write_text(native)
            if native != upstream:
                failures.append(f"{mode} seed {seed}")
            with open(os.path.join(out, f"stats_{seed}.json")) as f:
                stats = json.load(f)
            coverage.update(stats)
            if mode == "pressure" and stats["natural_retractions"] < 2:
                failures.append(f"pressure seed {seed}: "
                                f"{stats['natural_retractions']} retractions that did not fit")
    for failure in failures:
        print("FAIL:", failure)
    missing = [name for name in REQUIRED if coverage[name] == 0]
    for name in missing:
        print("FAIL path not exercised:", name)
    if failures or missing:
        return 1
    print("modes=" + ",".join(MODES), "seeds=0-2 page=64 identical")
    print("coverage", dict(coverage))
    print("component=hybrid_prefix_cache_differential\nstatus=pass")
    return 0


def main() -> int:
    venv, replay, harness, device = sys.argv[1:5]
    if not all(Path(p).exists() for p in (Path(venv) / "bin/python", replay, harness)):
        print("QVAC_GRID_TEST_SKIPPED: upstream venv, replay or harness missing")
        return 77
    if len(sys.argv) > 5:
        return run(venv, replay, harness, device, sys.argv[5],
                   generate="--replay-only" not in sys.argv[6:])
    with tempfile.TemporaryDirectory(prefix="qvac-u2-mamba-") as scratch:
        return run(venv, replay, harness, device, scratch)


if __name__ == "__main__":
    sys.exit(main())
