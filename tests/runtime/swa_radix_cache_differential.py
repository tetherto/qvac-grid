#!/usr/bin/env python3
"""FULL+SWA public API, allocator and lifecycle differential vs SGLang.

Runs the reference Python tree and static allocators; compare exact results,
capacities, ordered free lists and mappings. Private node layout/timestamps are
not compared. UUIDs have backend-specific namespaces; normalize by first use,
preserving identity reuse and inequality. Fourth argument retains raw traces.
The reference Rust tree is not compared by default: its protected-prefix
recovery differs from the reference Python tree. --compare-rust is an optional
diagnostic; --replay-only compares existing traces without generating
references.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

GRID = ((1, 4), (4, 4), (4, 13), (64, 128), (64, 200), (256, 128))
SEEDS = range(8)
OPS = 300
REQUIRED = ("protected_prefix_recovery", "action_FreeDeviceKVFullOnly", "action_SWARebuild", "action_RecoverSWAWithLockedFull",
            "action_FreeComponentDeviceSlot_full", "action_FreeComponentDeviceSlot_swa",
            "overlap_recover_whole", "overlap_recover_split", "swa_tokens_evicted",
            "swa_releases", "swa_release_freed", "unlock_skip_swa",
            "evict_tree_swa_shortfall", "swa_branch_inserted", "chunks", "finishes",
            "free_row_dead_segment", "evict", "evict_for_alloc", "window_free")


def project(text):
    rows = []
    uuids = {}
    for line in text.splitlines():
        row = json.loads(line)
        row = {key: row[key] for key in ("i", "op", "res", "sizes", "alloc")}
        row["res"].pop("node", None)
        if row["op"] == "lock" and row["res"]["swa"] is not None:
            value = row["res"]["swa"]
            row["res"]["swa"] = uuids.setdefault(value, len(uuids))
        rows.append(row)
    return rows


def compare(replay, root, *, compare_rust=False):
    failures = []
    coverage = collections.Counter()
    count = 0
    for ops in sorted(root.glob("p*_w*/ops_*.json")):
        seed = ops.stem.split("_")[1]
        text = subprocess.check_output([str(replay), str(ops)], text=True)
        ops.with_suffix(".native.jsonl").write_text(text)
        native = project(text)
        count += len(native)
        for backend in (("upstream", "rust") if compare_rust else ("upstream",)):
            expected = project((ops.parent / f"{backend}_{seed}.jsonl").read_text())
            if len(native) != len(expected):
                failures.append(f"{ops.parent.name}/{seed}/{backend}: lengths differ")
                continue
            for actual, wanted in zip(native, expected):
                if actual != wanted:
                    keys = [key for key in actual if actual[key] != wanted[key]]
                    failures.append(f"{ops.parent.name}/{seed}/{backend}: op {actual['i']} {actual['op']} fields={keys}")
                    break
        coverage.update(json.loads((ops.parent / f"stats_{seed}.json").read_text()))
    if not count:
        raise RuntimeError("No SWA operations compared")
    missing = [name for name in REQUIRED if not coverage[name]]
    for failure in failures:
        print("FAIL", failure)
    for name in missing:
        print("FAIL path not exercised:", name)
    if failures or missing:
        return 1
    print(f"operations={count} backends={'python,rust' if compare_rust else 'python'} status=pass")
    print("coverage", json.dumps(dict(sorted(coverage.items())), sort_keys=True))
    return 0


def run(venv, replay, harness, root, *, compare_rust=False, replay_only=False):
    if replay_only:
        return compare(replay, root, compare_rust=compare_rust)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1", SGLANG_RUST_BUILD_MODE="never")
    for page, window in GRID:
        subprocess.run([str(venv / "bin/python"), str(harness), "--page-size", str(page),
                        "--window", str(window), "--seeds", "0-7", "--ops", str(OPS),
                        "--out", str(root / f"p{page}_w{window}")]
                       + (["--both"] if compare_rust else []), check=True, env=env)
    return compare(replay, root, compare_rust=compare_rust)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("venv", type=Path)
    parser.add_argument("replay", type=Path)
    parser.add_argument("harness", type=Path)
    parser.add_argument("output", type=Path, nargs="?")
    parser.add_argument("--compare-rust", action="store_true")
    parser.add_argument("--replay-only", action="store_true")
    args = parser.parse_args()
    if args.replay_only and args.output is None:
        parser.error("--replay-only requires a retained output directory")
    if not all(path.exists() for path in (args.venv / "bin/python", args.replay, args.harness)):
        print("QVAC_GRID_TEST_SKIPPED: upstream venv, replay or reference harness missing")
        return 77
    options = dict(compare_rust=args.compare_rust, replay_only=args.replay_only)
    if args.output is not None:
        return run(args.venv, args.replay, args.harness, args.output, **options)
    with tempfile.TemporaryDirectory(prefix="qvac-u2-swa-") as directory:
        return run(args.venv, args.replay, args.harness, Path(directory), **options)


if __name__ == "__main__":
    sys.exit(main())
