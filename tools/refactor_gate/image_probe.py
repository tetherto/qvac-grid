#!/usr/bin/env python3
"""Replay a frozen image corpus against either production HTTP server.

Host/model launch settings are data in hosts.json. This client runs outside
serving and keeps raw responses and arrival times for later same-host gates.
"""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import time
import urllib.request

HERE = Path(__file__).resolve().parent


def profile(host, model):
    deployment = json.loads((HERE / "hosts.json").read_text())[host]
    return deployment["image_profiles"][model]


def quantiles(values):
    values = sorted(values)
    if not values:
        raise ValueError("empty latency sample")
    def at(q):
        index = (len(values) - 1) * q
        lo, hi = math.floor(index), math.ceil(index)
        return values[lo] + (values[hi] - values[lo]) * (index - lo)
    return {f"p{int(q * 100)}": at(q) for q in (.5, .95, .99)}


def payload(case, media, outputs, stream):
    images = []
    for name in case["images"]:
        item = media[name]
        raw = Path(item.get("path", item.get("file"))).read_bytes()
        if hashlib.sha256(raw).hexdigest() != item["sha256"]:
            raise ValueError("image digest differs: " + name)
        images.append("data:image/png;base64," + base64.b64encode(raw).decode())
    return dict(text=case["text"], image_data=images, stream=stream,
                sampling_params=dict(temperature=0, max_new_tokens=outputs, ignore_eos=True),
                return_logprob=True, logprob_start_len=-1, top_logprobs_num=3)


def request(url, path, body=None):
    req = urllib.request.Request(url + path,
        None if body is None else json.dumps(body).encode(), {"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=1200)


def generate(url, body, expected_prompt_tokens=None):
    start = time.monotonic()
    arrivals = []
    with request(url, "/generate", body) as response:
        if body["stream"]:
            for line in response:
                if not line.startswith(b"data: ") or line[6:].strip() == b"[DONE]":
                    continue
                row = json.loads(line[6:])
                count = row.get("meta_info", {}).get("completion_tokens", 0)
                if count:
                    arrivals.append([time.monotonic() - start, count])
            if not arrivals:
                raise ValueError("stream has no generated tokens")
        else:
            row = json.load(response)
    elapsed = time.monotonic() - start
    meta = row["meta_info"]
    logs = meta["output_token_logprobs"]
    ids = row.get("output_ids", [x[1] for x in logs])
    expected = body["sampling_params"]["max_new_tokens"]
    if len(ids) != expected or len(logs) != expected or meta["completion_tokens"] != expected:
        raise ValueError("incomplete generation")
    if not all(math.isfinite(x[0]) for x in logs):
        raise ValueError("nonfinite logprob")
    if expected_prompt_tokens is not None and meta["prompt_tokens"] != expected_prompt_tokens:
        raise ValueError("image prompt expansion differs")
    intervals = []
    for (before, n), (after, m) in zip(arrivals, arrivals[1:]):
        if m > n:
            intervals.extend([(after - before) / (m - n)] * (m - n))
    return dict(seconds=elapsed, response=row, arrivals=arrivals,
                ttft=arrivals[0][0] if arrivals else None, itl=intervals,
                output_tokens=len(ids), prompt_tokens=meta["prompt_tokens"])


def run(url, manifest, settings, output):
    output.mkdir(parents=True, exist_ok=False)
    cells = {}
    missing = set(settings.get("cases", [])) - {c["name"] for c in manifest["cases"]}
    if missing:
        raise ValueError("missing image gate cases: " + ", ".join(sorted(missing)))
    for case in manifest["cases"]:
        if settings.get("cases") and case["name"] not in settings["cases"]:
            continue
        # Processor-budget fixtures use request kwargs SGLang ignores;
        # performance replays only the normal served configuration.
        if case.get("kwargs"):
            continue
        ids = case.get("expanded_ids", case.get("input_ids"))
        if ids and isinstance(ids[0], list):
            ids = ids[0]
        for stream in (False, True):
            body = payload(case, manifest["media"], settings["output_tokens"], stream)
            for concurrency in settings["concurrency"]:
                name = f'{case["name"]}-c{concurrency}-' + ("stream" if stream else "nonstream")
                with request(url, "/flush_cache") as response:
                    response.read()
                for _ in range(settings["warmup_rounds"]):
                    with ThreadPoolExecutor(concurrency) as pool:
                        list(pool.map(lambda _: generate(url, body, len(ids) if ids else None), range(concurrency)))
                start = time.monotonic()
                with ThreadPoolExecutor(concurrency) as pool:
                    rows = list(pool.map(lambda _: generate(url, body, len(ids) if ids else None), range(settings["requests"])))
                seconds = time.monotonic() - start
                metrics = dict(aggregate_output_tokens_per_second=sum(r["output_tokens"] for r in rows) / seconds,
                               e2e=quantiles([r["seconds"] for r in rows]))
                if stream:
                    metrics.update(ttft=quantiles([r["ttft"] for r in rows]),
                                   itl=quantiles([x for r in rows for x in r["itl"]]),
                        median_prefill_tokens_per_second=quantiles([
                            r["prompt_tokens"] / r["ttft"] for r in rows])["p50"],
                        median_decode_tokens_per_second=quantiles([
                            (r["output_tokens"] - r["arrivals"][0][1]) /
                            (r["arrivals"][-1][0] - r["arrivals"][0][0]) for r in rows])["p50"])
                cells[name] = dict(metrics=metrics, wall_seconds=seconds, requests=rows)
                (output / (name + ".json")).write_text(json.dumps(cells[name], indent=2) + "\n")
                print(name, metrics, flush=True)
    return cells


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host-profile", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--url", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    settings = profile(args.host_profile, args.model)
    manifest = json.loads(args.corpus.read_text())
    run(args.url.rstrip("/"), manifest, settings, args.output)


if __name__ == "__main__":
    main()
