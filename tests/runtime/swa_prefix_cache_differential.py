#!/usr/bin/env python3
"""HybridPrefixCache with FULL + SWA against SGLang's request cache lifecycle
for a hybrid sliding-window model.

  swa_prefix_cache_differential.py <upstream venv> <replay binary> <harness> <device>
      [radix|spec|chunk|adder]

Runs tools/upstream_reference/swa_cache_lifecycle.py (the reference Req,
ScheduleBatch, ReqToTokenPool, SWAKVPool, SWATokenToKVPoolAllocator and
UnifiedRadixCache([FULL, SWA]), pools on CUDA device <device>) for every
(page size, sliding window) of the grid, with and without overlap
scheduling, seeds 0-2 x 300 scheduling rounds; replays every ops file
through qvac_grid_swa_prefix_cache_replay and requires the two traces
(results, request rows, protected lengths, SWA floors and branching points,
lock receipts, the tree with full and SWA values, locks and window uuids,
access order, SWA LRU, leaves, sizes, both allocators' free lists and the
full-to-SWA mapping) to be byte-identical. It also requires the runs to have
exercised chunked prefill, prefix hits past the window, SWA branching points
and their inserts, out-of-window frees before an insert and while decoding,
frees split at the SWA floor, FULL and SWA evictions, tombstone recovery,
aborts and finishes. Every decode step runs the reference update_running_batch
memory check (check_decode_mem, retract_decode with release_req) and the
replay runs SchedulerLoop's (check_decode_mem_or_retract with the prefix
cache's hooks); a pressure workload (requests that outgrow small pools, 600
rounds) at five points must retract because a step did not fit at least
twice in every seed, and the runs must also have retracted when forced and
aborted the last request.

The reference code runs unmodified. Every seed must reach its end without
shared KV ownership or errors. UUIDs are normalized by first use, preserving
their identity across tree entries and lock receipts; all remaining trace
fields are compared exactly.

The suite argument picks the workload (radix, the default, is the above):

  spec   DSPARK speculative decoding (the harness's --spec, verify window 6)
         on the radix cache: the same grid with and without overlap, and the
         pressure workload, which must retract on its own at least twice per
         seed. It must also have run verify steps and released KV allocated
         ahead of the committed length.
  chunk  disabled UnifiedRadixCache (the harness's --chunk-cache, radix cache disabled),
         alone and with DSPARK, over the grid with and without overlap, and
         the pressure workload without speculation. It must have freed out of
         the window before an extend (with and without overlap's arm), while
         decoding and split at the floor, and retracted and aborted.
  adder  admission by the reference PrefillAdder (the harness's
         --prefill-adder) on the radix cache, alone and with DSPARK, over the
         grid with and without overlap, and the pressure workload: every
         add_chunked_req / add_one_req result, extend range and budget
         (rem_total, cur_rem, rem_swa, rem_input, rem_chunk) against
         qvac_grid's PrefillAdder with the prefix cache's admission hooks.
         It must have seen each result (CONTINUE, NO_TOKEN, OTHER), chunk
         continuations, hits past the window and retractions (forced:
         PrefillAdder reserves each request's new tokens, so its pressure
         runs hit the admission budget rather than retract).
"""

from __future__ import annotations

import collections
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

GRID = ((1, 4), (4, 4), (4, 13), (16, 13), (64, 128), (64, 200), (256, 128))
MODES = {"plain": [], "overlap": ["--overlap"]}
# (page, window) -> pool units of the pressure workload.
PRESSURE = {(1, 4): (4, 2), (4, 13): (6, 4), (16, 13): (6, 4), (64, 128): (6, 4),
            (64, 200): (6, 4)}
PRESSURE_ROUNDS = 600
SEEDS = range(3)
ROUNDS = 300
REQUIRED = ("chunks", "hits_past_window", "branching", "branch_inserted",
            "window_frees_insert", "window_frees_decode", "window_frees_tree", "dead_frees",
            "kv_evictions", "swa_evictions", "tombstone_recover", "action_SWARebuild",
            "action_FreeDeviceKVFullOnly", "retracts", "forced_retractions",
            "natural_retractions", "retract_aborts", "chunk_aborts", "aborts", "finished")
SPEC_REQUIRED = REQUIRED + ("verify_steps", "overallocated_frees")
ADDER_REQUIRED = ("chunks", "hits_past_window", "adder_continue", "adder_no_token",
                  "adder_other", "adder_chunked", "retracts", "finished", "verify_steps")
CHUNK_REQUIRED = ("chunks", "window_frees_extend", "window_frees_extend_overlap",
                  "window_frees_decode", "dead_frees", "retracts", "forced_retractions",
                  "natural_retractions", "retract_aborts", "chunk_aborts", "aborts", "finished",
                  "verify_steps", "overallocated_frees")


def suite_runs(suite):
    """(page, window, mode, flags) of every harness run, the coverage the
    suite requires."""
    pressure = ["--pressure", "--rounds", str(PRESSURE_ROUNDS)]
    if suite == "radix":
        variants, pressure_flags, required = [("", [])], [], REQUIRED
    elif suite == "spec":
        variants, pressure_flags, required = [("spec ", ["--spec"])], ["--spec"], SPEC_REQUIRED
    elif suite == "adder":
        variants = [("adder ", ["--prefill-adder"]), ("adder spec ", ["--prefill-adder", "--spec"])]
        pressure_flags, required = ["--prefill-adder"], ADDER_REQUIRED
    elif suite == "chunk":
        variants = [("chunk ", ["--chunk-cache"]), ("chunk spec ", ["--chunk-cache", "--spec"])]
        pressure_flags, required = ["--chunk-cache"], CHUNK_REQUIRED
    else:
        raise SystemExit(f"unknown suite {suite}")
    runs = [(page, window, prefix + mode, extra + flags) for page, window in GRID
            for prefix, extra in variants for mode, flags in MODES.items()]
    runs += [(page, window, variants[0][0] + "pressure",
              pressure_flags + pressure + ["--kv-units", str(kv), "--swa-units", str(swa)])
             for (page, window), (kv, swa) in PRESSURE.items()]
    return runs, required


def run_harness(python, harness, page, window, device, out, flags):
    # Later flags win: the pressure workload changes the rounds and pools.
    subprocess.run([python, "-W", "ignore", harness, "--page-size", str(page),
                    "--window", str(window), "--seeds", f"{SEEDS.start}-{SEEDS.stop - 1}",
                    "--rounds", str(ROUNDS), "--device", device, "--out", out] + flags,
                   check=True, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1",
                                        SGLANG_RUST_BUILD_MODE="never"))


def project(text):
    uuids = {}
    rows = []
    def identity(value):
        return None if value is None else uuids.setdefault(value, len(uuids))
    for line in text.splitlines():
        row = json.loads(line)
        for node in row.get("tree", []):
            node[7] = identity(node[7])
        for req in row.get("reqs", []):
            if "lock" in req:
                req["lock"][1] = identity(req["lock"][1])
        rows.append(row)
    return rows


def run(venv, replay, harness, device, suite, scratch, *, generate=True) -> int:
    python = os.path.join(venv, "bin", "python")
    failures = []
    coverage = collections.Counter()
    runs, required = suite_runs(suite)
    for page, window, mode, flags in runs:
        out = os.path.join(scratch, f"p{page}_w{window}_{mode.replace(' ', '_')}")
        if generate:
            run_harness(python, harness, page, window, device, out, flags)
        for seed in SEEDS:
            name = f"page {page} window {window} {mode} seed {seed}"
            native = subprocess.run(
                [replay, os.path.join(out, f"ops_{seed}.json")],
                capture_output=True, text=True)
            Path(out, f"native_{seed}.jsonl").write_text(native.stdout)
            with open(os.path.join(out, f"upstream_{seed}.jsonl")) as f:
                upstream = f.read()
            if native.returncode != 0:
                failures.append(f"{name}: replay failed: {native.stderr.strip()}")
            else:
                actual, expected = project(native.stdout), project(upstream)
                if len(actual) != len(expected):
                    failures.append(f"{name}: trace lengths {len(actual)} != {len(expected)}")
                else:
                    for i, (a, e) in enumerate(zip(actual, expected)):
                        if a != e:
                            fields = [key for key in e if a.get(key) != e[key]]
                            failures.append(f"{name}: op {i} fields={fields}")
                            break
            with open(os.path.join(out, f"stats_{seed}.json")) as f:
                stats = json.load(f)
            for key in ("error", "shared_ownership"):
                if key in stats:
                    failures.append(f"{name}: seed stopped, {key}: {stats[key]}")
            # PrefillAdder reserves each request's new tokens, so the
            # adder suite's pressure runs stop at admission instead.
            if (mode.endswith("pressure") and suite != "adder"
                    and stats.get("natural_retractions", 0) < 2):
                failures.append(f"{name}: {stats.get('natural_retractions', 0)} "
                                "retractions that did not fit")
            coverage.update({k: v for k, v in stats.items() if isinstance(v, int)})
    for failure in failures:
        print("FAIL", failure)
    missing = [name for name in required if coverage[name] == 0]
    for name in missing:
        print("FAIL path not exercised:", name)
    if failures or missing:
        return 1
    grid = ",".join(f"{p}/{w}" for p, w in GRID)
    pressure = ",".join(f"{p}/{w}" for p, w in PRESSURE)
    modes = sorted({mode for _, _, mode, _ in runs})
    print(f"suite {suite}: page/window={grid} modes={','.join(modes)} seeds=0-{SEEDS.stop - 1} "
          f"rounds={ROUNDS}, pressure at {pressure} rounds={PRESSURE_ROUNDS}: identical, every "
          "seed to its end, no shared ownership")
    print("coverage", dict(sorted(coverage.items())))
    print(f"component=swa_prefix_cache_differential suite={suite}\nstatus=pass")
    return 0


def main() -> int:
    venv, replay, harness, device = sys.argv[1:5]
    suite = sys.argv[5] if len(sys.argv) > 5 else "radix"
    if not all(Path(p).exists() for p in (Path(venv) / "bin/python", replay, harness)):
        print("QVAC_GRID_TEST_SKIPPED: upstream venv, replay or harness missing")
        return 77
    if len(sys.argv) > 6:
        return run(venv, replay, harness, device, suite, sys.argv[6],
                   generate="--replay-only" not in sys.argv[7:])
    with tempfile.TemporaryDirectory(prefix="qvac-u2-swa-lifecycle-") as scratch:
        return run(venv, replay, harness, device, suite, scratch)


if __name__ == "__main__":
    sys.exit(main())
