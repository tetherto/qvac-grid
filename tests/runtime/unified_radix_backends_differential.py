#!/usr/bin/env python3
"""Compare the native unified radix cache replay with upstream's Python core.

Optional fourth argument retains raw operation files and traces.
--compare-rust additionally requires the Rust backend; it never silently falls back.
The Rust comparison is optional and not part of the default check.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def project(row):
    result = {key: row[key] for key in ("i", "op", "res", "frees", "sizes")}
    result["res"] = {key: value for key, value in row["res"].items() if key != "node"}
    # The reference Python and Rust cores drain component maps in different
    # orders. Preserve exact order (and duplicates) within each allocator;
    # cross-pool ordering cannot affect these independent pools.
    result["frees"] = {pool: [event[1] for event in row["frees"] if event[0] == pool]
                       for pool in ("kv", "m")}
    return result


def compare(replay, out, backends):
    count = 0
    failures = []
    for ops in sorted(out.glob("page*-seed*.json")):
        native_text = subprocess.check_output([str(replay), str(ops)], text=True)
        ops.with_suffix(".native.jsonl").write_text(native_text)
        native = [project(json.loads(line)) for line in native_text.splitlines()]
        for backend in backends:
            upstream = [project(json.loads(line)) for line in ops.with_suffix(f".{backend}.jsonl").read_text().splitlines()]
            if len(native) != len(upstream):
                failures.append(f"{ops.stem}/{backend}: trace lengths differ")
                continue
            for i, (actual, expected) in enumerate(zip(native, upstream)):
                if actual != expected:
                    fields = [key for key in actual if actual[key] != expected[key]]
                    failures.append(f"{ops.stem}/{backend} operation {i}: differing fields={fields}")
                    break
        count += len(native)
    if failures:
        print("\n".join(failures))
        return 1
    if count == 0:
        raise RuntimeError("No cache operations were compared")
    print(f"operations={count} backends={','.join(backends)} status=pass")
    return 0


def run(venv, replay, harness, out, *, compare_rust=False, full_only=False, checkpoints_level=3):
    backends = ("python", "rust") if compare_rust else ("python",)
    python = venv / "bin/python"
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1", SGLANG_RUST_BUILD_MODE="never")
    flags = (["--full-only"] if full_only else []) + ["--checkpoints-level", str(checkpoints_level)]
    for backend in backends:
        subprocess.run([str(python), str(harness), "--backend", backend, "--matrix", str(out)] + flags,
                       env=env, check=True)
    result = compare(replay, out, backends)
    if result:
        return result
    disabled = out / "disabled"
    for backend in backends:
        subprocess.run([str(python), str(harness), "--backend", backend, "--matrix", str(disabled),
                        "--disable", "--seeds", "2", "--ops", "40"] + flags, env=env, check=True)
    return compare(replay, disabled, backends)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("venv", type=Path)
    parser.add_argument("replay", type=Path)
    parser.add_argument("harness", type=Path)
    parser.add_argument("output", type=Path, nargs="?")
    parser.add_argument("--compare-rust", action="store_true")
    parser.add_argument("--full-only", action="store_true")
    parser.add_argument("--checkpoints-level", type=int, choices=(1, 2, 3), default=3,
                        help="hybrid_cache_checkpoints_level for both caches (upstream default 2)")
    args = parser.parse_args()
    venv, replay, harness = args.venv, args.replay, args.harness
    if not all(path.exists() for path in (venv / "bin/python", replay, harness)):
        print("QVAC_GRID_TEST_SKIPPED: upstream venv, native replay or reference harness missing")
        return 77
    if args.output is not None:
        return run(venv, replay, harness, args.output, compare_rust=args.compare_rust,
                   full_only=args.full_only, checkpoints_level=args.checkpoints_level)
    with tempfile.TemporaryDirectory(prefix="qvac-u2-radix-") as directory:
        return run(venv, replay, harness, Path(directory), compare_rust=args.compare_rust,
                   full_only=args.full_only, checkpoints_level=args.checkpoints_level)


if __name__ == "__main__":
    sys.exit(main())
