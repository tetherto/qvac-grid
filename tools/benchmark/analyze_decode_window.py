"""Explain the recorded HTTP decode window without changing its original score.

One explicit-batch HTTP request supplies a common perf_counter origin to all
rows (diagnostic.batch). Token numbers here are one-based. The aligned interval
runs from all rows reaching token 2 to all rows reaching the penultimate token:
same output work, excluding prefill/first-token staggering and completion drain.
It is reported only when the recorded arrivals establish full-batch lockstep.
This is application-observed delivery throughput, not a GPU-kernel measurement.
"""
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import tarfile


def analyze_wave(wave):
    rows = wave["requests"]
    times = [r["token_times"] for r in rows]
    count, output = len(rows), len(times[0])
    assert count > 0 and output >= 4
    for r, ts in zip(rows, times):
        assert len(ts) == len(r["output_ids"]) == output
        assert all(b >= a for a, b in zip(ts, ts[1:]))
        assert r["ttft"] == ts[0]
    first = min(ts[0] for ts in times)
    last_first = max(ts[0] for ts in times)
    end = max(ts[-1] for ts in times)
    result = {
        "first_ms": first * 1000,
        "last_first_ms": last_first * 1000,
        "last_token_ms": end * 1000,
        "first_token_spread_ms": (last_first - first) * 1000,
        "after_last_first_ms": (end - last_first) * 1000,
        "original_window_ms": (end - first) * 1000,
        "original_decode_tokens": count * (output - 1),
        "completion_ms": wave["seconds"] * 1000,
        "completion_tokens": count * output,
    }
    assert abs(result["original_window_ms"] - result["first_token_spread_ms"]
               - result["after_last_first_ms"]) < 1e-6
    # At each output position, all rows must have received it before any row
    # receives the next. This rejects C8 admission cohorts and coalesced streams;
    # no replacement "decode" metric is invented for an ineligible wave.
    aligned = all(max(ts[k] for ts in times) < min(ts[k + 1] for ts in times)
                  for k in range(1, output - 1))
    result["full_batch_lockstep"] = aligned
    if not aligned:
        return result
    start = max(ts[1] for ts in times)
    stop = max(ts[-2] for ts in times)
    assert last_first < start < stop < min(ts[-1] for ts in times)
    work = count * (output - 3)
    result.update(
        aligned_start_token=2, aligned_end_token=output - 1,
        aligned_start_ms=start * 1000, aligned_stop_ms=stop * 1000,
        aligned_output_tokens=work,
        aligned_ms=(stop - start) * 1000,
        aligned_tps=work / (stop - start),
        pre_aligned_ms=(start - first) * 1000,
        completion_drain_ms=(end - stop) * 1000,
        max_same_token_delivery_spread_ms=1000 * max(
            max(ts[k] for ts in times) - min(ts[k] for ts in times)
            for k in range(1, output)),
    )
    assert abs(result["original_window_ms"] - result["pre_aligned_ms"]
               - result["aligned_ms"] - result["completion_drain_ms"]) < 1e-6
    return result


def analyze_case(case):
    assert all(len(w["requests"]) == case["concurrency"] for w in case["runs"])
    assert all(len(r["output_ids"]) == case["output_tokens"]
               for w in case["runs"] for r in w["requests"])
    waves = [analyze_wave(w) for w in case["runs"]]
    fields = [k for k, v in waves[0].items() if type(v) in (int, float)
              and all(k in w for w in waves)]
    median = {k: statistics.median(w[k] for w in waves) for k in fields}
    mean = {k: statistics.mean(w[k] for w in waves) for k in fields}
    median["original_tps"] = median["original_decode_tokens"] * 1000 / median["original_window_ms"]
    median["completion_tps"] = median["completion_tokens"] * 1000 / median["completion_ms"]
    if all(w["full_batch_lockstep"] for w in waves):
        median["aligned_tps"] = median["aligned_output_tokens"] * 1000 / median["aligned_ms"]
    else:
        median.pop("aligned_tps", None)
    return dict(waves=waves, median=median, mean=mean,
                all_waves_full_batch_lockstep=all(w["full_batch_lockstep"] for w in waves))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--prefix", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    original = json.loads(args.summary.read_text())
    raw, hashes = {}, {}
    with tarfile.open(args.archive) as archive:
        for lane in ("fixed", "upstream"):
            data = archive.extractfile(f"{args.prefix}/{lane}/{lane}/batches.json").read()
            hashes[lane] = hashlib.sha256(data).hexdigest()
            assert hashes[lane] == original["raw_batches_sha256"][lane]
            raw[lane] = json.loads(data)
    cells = []
    for native, upstream, prior in zip(raw["fixed"], raw["upstream"], original["cells"], strict=True):
        identity = ("prompt", "concurrency", "input_tokens", "output_tokens")
        assert all(native[k] == upstream[k] == prior[k] for k in identity)
        nseq = [r["output_ids"] for w in native["runs"] for r in w["requests"]]
        useq = [r["output_ids"] for w in upstream["runs"] for r in w["requests"]]
        assert nseq == useq
        n, u = analyze_case(native), analyze_case(upstream)
        for name, analysis in (("native", n), ("upstream", u)):
            for derived, old in (("original_tps", "aggregate_decode_window_tps"),
                                 ("completion_tps", "completion_tps")):
                assert abs(analysis["median"][derived] - prior[name][old]) < 1e-8
        cells.append({
            **{k: native[k] for k in identity}, "exact": len(nseq),
            "native": n, "upstream": u,
            "median_ratio": {k: n["median"][k] / u["median"][k]
                             for k in n["median"] if k in u["median"] and u["median"][k]},
            # Means, unlike independently selected medians, add exactly.
            "mean_native_minus_upstream_ms": {
                k: n["mean"][k] - u["mean"][k] for k in n["mean"]
                if k.endswith("_ms") and k in u["mean"]},
        })
    result = {
        "archive_sha256": hashlib.sha256(args.archive.read_bytes()).hexdigest(),
        "raw_batches_sha256": hashes, "archive_prefix": args.prefix,
        "clock": "One explicit HTTP batch and shared perf_counter origin per wave.",
        "method": __doc__,
        "scope": "All measured waves; warmups excluded as in original. "
                 "No new GPU run, no runtime changes, no replacement of original metrics. "
                 "Aligned throughput is available only for verified lockstep batches.",
        "cells": cells,
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    for cell in cells:
        print(cell["prompt"], cell["concurrency"], "exact", cell["exact"])
        for lane in ("native", "upstream"):
            print(lane, json.dumps(cell[lane]["median"], sort_keys=True))
        print("mean deltas", cell["mean_native_minus_upstream_ms"])
        print("ratios", cell["median_ratio"])


if __name__ == "__main__":
    main()
