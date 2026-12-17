#!/usr/bin/env python3
"""Sampled-token distributions: native vs SGLang, chi-squared homogeneity.

Seeded sampling is compared bit-exactly by drive_traffic.py; this checks the
unseeded distributions, over many draws, for each sampling path.

  sampling_distribution.py record --url http://127.0.0.1:30000 --out sglang.json [--n 2000]
  sampling_distribution.py compare sglang.json native.json [--alpha 0.01]

record sends --n unseeded /generate requests per configuration and stores the
histogram of the last generated token. The penalty configuration generates
two tokens, so its histogram is the second token's marginal distribution,
which the output penalties shape. compare runs a 2xK chi-squared homogeneity
test per configuration, pooling bins whose expected count is below 5, and
fails when p < alpha. Standard library only.
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import json
import math
import sys
import urllib.request

PROMPT = "Write one word that describes the ocean:"
CONFIGS = {
    "temperature": dict(temperature=1.0, max_new_tokens=1),
    "top_k_top_p": dict(temperature=1.0, top_k=20, top_p=0.95, max_new_tokens=1),
    "top_p_min_p": dict(temperature=0.7, top_p=0.8, min_p=0.05, max_new_tokens=1),
    "penalties": dict(temperature=0.6, repetition_penalty=1.1, frequency_penalty=0.3,
                      presence_penalty=0.2, max_new_tokens=2, ignore_eos=True),
}


def last_token(response: dict) -> int:
    ids = response.get("output_ids") or [entry[1] for entry in
        response.get("meta_info", {}).get("output_token_logprobs", [])]
    if not ids:
        raise ValueError("Server omitted sampled token IDs and output logprobs")
    return ids[-1]


def sample(url: str, params: dict) -> int:
    body = json.dumps({"text": PROMPT, "sampling_params": params, "return_logprob": True,
                       "logprob_start_len": -1}).encode()
    request = urllib.request.Request(url + "/generate", data=body, method="POST",
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=300) as response:
        return last_token(json.loads(response.read()))


def sample_batch(url: str, params: dict, size: int) -> list[int]:
    body = json.dumps({"text": [PROMPT] * size, "sampling_params": params, "return_logprob": True,
                       "logprob_start_len": -1}).encode()
    request = urllib.request.Request(url + "/generate", data=body, method="POST",
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=300) as response:
        rows = json.loads(response.read())
    if not isinstance(rows, list) or len(rows) != size:
        raise ValueError("Server returned a different sampling batch size")
    return [last_token(row) for row in rows]


def record(args) -> int:
    url = args.url.rstrip("/")
    if args.batch_size <= 0 or args.n <= 0 or args.n % args.batch_size:
        raise ValueError("n must be positive and divisible by batch-size")
    if args.batch_size > 1 and args.concurrency != 1:
        raise ValueError("Explicit batches require concurrency=1")
    result = {"prompt": PROMPT, "n": args.n, "batch_size": args.batch_size,
              "concurrency": args.concurrency, "configs": {}}
    with concurrent.futures.ThreadPoolExecutor(args.concurrency) as pool:
        for name, params in CONFIGS.items():
            if args.config and name not in args.config:
                continue
            if args.batch_size > 1:
                tokens = [token for _ in range(args.n // args.batch_size)
                          for token in sample_batch(url, params, args.batch_size)]
            else:
                tokens = list(pool.map(lambda _: sample(url, params), range(args.n)))
            histogram = collections.Counter(tokens)
            result["configs"][name] = {"params": params,
                                       "histogram": {str(k): v for k, v in histogram.items()}}
            print(f"{name:12} {len(histogram)} distinct tokens", file=sys.stderr)
    with open(args.out, "w") as f:
        json.dump(result, f, indent=1)
    return 0


def chi2_sf(x: float, dof: int) -> float:
    """Survival function of the chi-squared distribution: Q(dof/2, x/2)."""
    if x <= 0:
        return 1.0
    a, z = dof / 2.0, x / 2.0
    if z < a + 1:  # series for P(a, z)
        term = total = 1.0 / a
        n = a
        while abs(term) > 1e-15 * abs(total):
            n += 1
            term *= z / n
            total += term
        return max(0.0, 1.0 - total * math.exp(-z + a * math.log(z) - math.lgamma(a)))
    # Continued fraction for Q(a, z) (Lentz).
    tiny = 1e-300
    b = z + 1 - a
    c, d = 1 / tiny, 1 / b
    h = d
    for i in range(1, 10000):
        an = -i * (i - a)
        b += 2
        d = an * d + b
        d = tiny if abs(d) < tiny else d
        c = b + an / c
        c = tiny if abs(c) < tiny else c
        d = 1 / d
        delta = d * c
        h *= delta
        if abs(delta - 1) < 1e-15:
            break
    return h * math.exp(-z + a * math.log(z) - math.lgamma(a))


def homogeneity(a: dict, b: dict) -> tuple[float, int, float]:
    na, nb = sum(a.values()), sum(b.values())
    total = na + nb
    bins, other_a, other_b = [], 0, 0
    for token in set(a) | set(b):
        ca, cb = a.get(token, 0), b.get(token, 0)
        if min((ca + cb) * na / total, (ca + cb) * nb / total) < 5:
            other_a, other_b = other_a + ca, other_b + cb
        else:
            bins.append((ca, cb))
    if other_a + other_b:
        bins.append((other_a, other_b))
    if len(bins) < 2:
        return 0.0, 0, 1.0
    statistic = 0.0
    for ca, cb in bins:
        for observed, n in ((ca, na), (cb, nb)):
            expected = (ca + cb) * n / total
            statistic += (observed - expected) ** 2 / expected
    dof = len(bins) - 1
    return statistic, dof, chi2_sf(statistic, dof)


def compare(args) -> int:
    ref = json.load(open(args.reference))
    cand = json.load(open(args.candidate))
    if ref["prompt"] != cand["prompt"] or ref["n"] != cand["n"] or ref.get("batch_size", 1) != cand.get("batch_size", 1):
        raise ValueError("Different sampling workloads")
    reference, candidate = ref["configs"], cand["configs"]
    if set(reference) != set(candidate):
        raise ValueError("Different sampling configuration sets")
    failed = []
    for name in reference:
        if reference[name]["params"] != candidate[name]["params"]:
            raise ValueError("Different sampling parameters: " + name)
        for data, expected in ((reference[name], ref['n']), (candidate[name], cand['n'])):
            counts = data['histogram'].values()
            if any(not isinstance(v, int) or v < 0 for v in counts) or sum(counts) != expected:
                raise ValueError("Incomplete or invalid sample histogram: " + name)
        statistic, dof, p = homogeneity(reference[name]["histogram"],
                                        candidate[name]["histogram"])
        verdict = "ok" if p >= args.alpha else "DIFFERENT"
        print(f"{name:12} chi2={statistic:8.2f} dof={dof:3d} p={p:.4f} {verdict}")
        if p < args.alpha:
            failed.append(name)
    return 1 if failed else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    rec = sub.add_parser("record")
    rec.add_argument("--url", required=True)
    rec.add_argument("--out", required=True)
    rec.add_argument("--n", type=int, default=2000)
    rec.add_argument("--concurrency", type=int, default=32)
    rec.add_argument("--batch-size", type=int, default=1,
                     help="Explicit API batch size; use concurrency=1 for fixed batches")
    rec.add_argument("--config", action="append", choices=sorted(CONFIGS),
                     help="record only this configuration; repeatable")
    cmp = sub.add_parser("compare")
    cmp.add_argument("reference")
    cmp.add_argument("candidate")
    cmp.add_argument("--alpha", type=float, default=0.01)
    args = parser.parse_args()
    return record(args) if args.command == "record" else compare(args)


if __name__ == "__main__":
    sys.exit(main())
