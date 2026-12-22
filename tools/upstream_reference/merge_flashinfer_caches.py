#!/usr/bin/env python3
"""Merge FlashInfer autotune caches recorded on one GPU into one cache file.

SGLang keeps one FlashInfer cache per model, TP size and worker
(flashinfer_autotune_cache_path: the directory key includes tp_size, and the
draft worker adds its quantization), and one file per rank. A package table
serves every TP size from one file, so the reference runs' post-startup files
(TP1 and TP2, target and draft, every rank) are merged first:

* every input must carry the same `_metadata` stamp (same GPU and libraries);
* an entry present in several inputs must select the same runner and tactic
  (TP ranks all-reduce their timings, and a draft cache starts from the
  target's process-wide tuner, so repeats agree); a conflict is an error that
  names the key;
* `_generation` markers are dropped and `_records` namespaces are merged with
  the same rule.

Separately tuned runs (other layouts or parallel settings on one model) can
time one shape again and pick another winner. With `--first-wins` the inputs
are merged in the given order and a shape keeps the first input's winner, as
if every run had been seeded with the caches before it. A shape is compared
without the winning runner, which is part of the key, and a TRT-LLM MoE shape
without its routing inputs, which the package does not key on. The dropped
winners are listed in the `--conflicts` report.

The output is an ordinary FlashInfer cache: normalize_autotune.py and
clone_autotune_package.py import it, and a reference server can load it, so
`probe_upstream.py --autotune-cache` binds references to the same SHA-256 the
package table records.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from normalize_autotune import TRTLLM_MOE_OPS, parse_key

METADATA_KEY = "_metadata"
GENERATION_KEY = "_generation"
RECORDS_KEY = "_records"


def merge_caches(caches: list[tuple[str, dict]]) -> dict:
    """Merges (name, cache JSON) pairs; returns the merged cache JSON."""
    if not caches:
        raise ValueError("no FlashInfer caches to merge")
    metadata = None
    entries: dict = {}
    origin: dict = {}
    records: dict = {}
    for name, cache in caches:
        cache = dict(cache)
        stamp = cache.pop(METADATA_KEY, None)
        if not isinstance(stamp, dict) or not stamp.get("gpu"):
            raise ValueError(f"{name} has no FlashInfer _metadata stamp with the GPU name")
        if metadata is None:
            metadata = stamp
        elif stamp != metadata:
            differing = sorted(k for k in set(stamp) | set(metadata)
                               if stamp.get(k) != metadata.get(k))
            raise ValueError(f"{name} was recorded in another environment "
                             f"(_metadata differs in {', '.join(differing)})")
        cache.pop(GENERATION_KEY, None)
        namespaced = cache.pop(RECORDS_KEY, {}) or {}
        if not isinstance(namespaced, dict):
            raise ValueError(f"{name}: {RECORDS_KEY} must be a JSON object")
        for key, value in namespaced.items():
            if key in records and records[key] != value:
                raise ValueError(f"{name}: conflicting {RECORDS_KEY} entry {key}")
            records.setdefault(key, value)
        for key, value in cache.items():
            if key.startswith("_"):
                raise ValueError(f"{name}: unknown FlashInfer cache field {key}")
            if not isinstance(value, list) or len(value) < 2:
                raise ValueError(f"{name}: invalid FlashInfer cache entry for {key}: {value!r}")
            if key in entries:
                if entries[key][:2] != value[:2]:
                    raise ValueError(f"conflicting FlashInfer winners for {key}: "
                                     f"{entries[key][:2]} in {origin[key]}, "
                                     f"{value[:2]} in {name}")
                continue
            entries[key] = value
            origin[key] = name
    merged = {METADATA_KEY: metadata}
    if records:
        merged[RECORDS_KEY] = records
    merged.update(sorted(entries.items()))
    return merged


def shape_key(key: str) -> str:
    """A cache key without the winning runner (and, for TRT-LLM MoE, the routing inputs)."""
    op, _runner, shapes, extras = parse_key(key)
    if op in TRTLLM_MOE_OPS:
        # The package keys these by the hidden-state rows and the extras, so
        # the router-logits and precomputed top-k call forms are one shape.
        return repr((op, shapes[0][0], extras))
    return repr((op, shapes, extras))


def keep_first_winners(caches: list[tuple[str, dict]]) -> tuple[list[tuple[str, dict]], list[dict]]:
    """Drops each shape a later input tunes again; returns the caches and the dropped winners."""
    kept: dict = {}
    result, dropped = [], []
    for name, cache in caches:
        cache = dict(cache)
        for key in [k for k in cache if not k.startswith("_")]:
            shape = shape_key(key)
            if shape not in kept:
                kept[shape] = (name, cache[key], key)
                continue
            first_name, first, first_key = kept[shape]
            if first[:2] != cache[key][:2]:
                dropped.append({"key": key, "kept": first[:2], "kept_from": first_name,
                                "dropped": cache[key][:2], "dropped_from": name})
            if first[:2] != cache[key][:2] or first_key != key:
                del cache[key]
        result.append((name, cache))
    return result, dropped


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--flashinfer", type=Path, nargs="+", required=True,
                        help="post-startup FlashInfer caches (rank_tp*_pp*_dp*.json)")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--first-wins", action="store_true",
                        help="keep the first input's winner for a shape a later input tunes again")
    parser.add_argument("--conflicts", type=Path,
                        help="with --first-wins: write the dropped winners to this JSON file")
    parser.add_argument("--compact", action="store_true",
                        help="write the cache on one line instead of indented")
    args = parser.parse_args()
    if args.conflicts and not args.first_wins:
        parser.error("--conflicts requires --first-wins")
    for path in (args.output, args.conflicts):
        if path and path.exists():
            parser.error(f"{path} exists; the merge output is written once")
    caches = [(str(path), json.loads(path.read_text())) for path in args.flashinfer]
    dropped = []
    if args.first_wins:
        caches, dropped = keep_first_winners(caches)
    merged = merge_caches(caches)
    args.output.write_text(json.dumps(merged) if args.compact else json.dumps(merged, indent=2) + "\n")
    if args.conflicts:
        args.conflicts.write_text(json.dumps(dropped, indent=1))
    print(f"{len(merged) - 1 - (RECORDS_KEY in merged)} entries from "
          f"{len(args.flashinfer)} cache(s), {len(dropped)} later winner(s) dropped -> {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
