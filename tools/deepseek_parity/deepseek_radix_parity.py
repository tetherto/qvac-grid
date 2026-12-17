#!/usr/bin/env python3
"""Radix-cache parity of a DeepSeek V4 server against SGLang.

  deepseek_radix_parity.py capture --url URL --output FILE
  deepseek_radix_parity.py compare --native N1.json [N2.json ...] \
      --upstream U1.json [U2.json ...]

Run it on a freshly started server (the DeepSeek runtime has no
/flush_cache). capture sends a fixed sequence of greedy requests to a server's /generate
(one at a time unless a step says otherwise) and records each request's
meta_info.cached_tokens and output ids:

- a 257-token prompt twice (miss, then a one-page hit);
- for each prefix length in BOUNDARIES: a cold prompt of that length, the
  same prompt again (hit), a prompt that shares it and continues (branch),
  and one that shares all but its last token (near);
- a shared-prefix stream: six requests sharing a 1024-token prefix one
  after the other, then four more at once;
- two reject-heavy prompts (pseudo-random tokens, so speculative drafts
  are mostly rejected) of 300 and 700 tokens, 64 output tokens each.

compare requires every request's cached_tokens to be equal in every
capture, and the output ids of every request whose greedy output is stable
on both sides (the same in every capture of that side) to be equal.
Neither implementation's greedy decode is bitwise deterministic run to run:
near-tie prompts can change a token between two launches of the same
server, so a request unstable on either side only has its cached_tokens
compared (and is reported). Concurrent requests are matched by name.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import sys
import urllib.request

BOUNDARIES = (1, 3, 4, 5, 121, 122, 127, 128, 129, 255, 256, 257, 1024)
MAX_NEW_TOKENS = 24


def generate(url: str, tokens: list[int], max_new_tokens: int = MAX_NEW_TOKENS) -> dict:
    payload = json.dumps({
        "input_ids": tokens,
        "sampling_params": {"temperature": 0.0, "max_new_tokens": max_new_tokens,
                            "ignore_eos": True},
    }).encode()
    request = urllib.request.Request(url, data=payload,
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=600) as response:
        result = json.loads(response.read().decode("utf-8", errors="replace"))
    return {"cached_tokens": result.get("meta_info", {}).get("cached_tokens"),
            "output_ids": result.get("output_ids", [])}


def capture(url: str) -> list[dict]:
    records: list[dict] = []

    def run(name: str, tokens: list[int]) -> None:
        records.append({"name": name, "prompt_tokens": len(tokens), **generate(url, tokens)})
        print(name, records[-1]["cached_tokens"], file=sys.stderr)

    page = [5000] * 257
    run("p257-miss", page)
    run("p257-hit", page)
    for boundary in BOUNDARIES:
        prompt = [1000 + boundary] * boundary
        run(f"b{boundary}-cold", prompt)
        run(f"b{boundary}-hit", prompt)
        run(f"b{boundary}-branch", prompt + [3000 + boundary] * 40)
        run(f"b{boundary}-near", prompt[:-1] + [3500 + boundary])
    prefix = [6000 + (index % 13) for index in range(1024)]
    for step in range(6):
        run(f"stream-{step}", prefix + [7000 + step] * (50 + 17 * step))
    with ThreadPoolExecutor(max_workers=4) as executor:
        names = [f"stream-concurrent-{step}" for step in range(4)]
        prompts = [prefix + [7100 + step] * (60 + 13 * step) for step in range(4)]
        for name, prompt, result in zip(names, prompts,
                                        executor.map(lambda p: generate(url, p), prompts)):
            records.append({"name": name, "prompt_tokens": len(prompt), **result})
    state = 12345
    for length in (300, 700):
        tokens = []
        for _ in range(length):
            state = (state * 1103515245 + 12345) % (1 << 31)
            tokens.append(1000 + state % 120000)
        records.append({"name": f"reject-heavy-{length}", "prompt_tokens": length,
                        **generate(url, tokens, 64)})
    return records


def compare(natives: list[list[dict]], upstreams: list[list[dict]]) -> int:
    def by_name(capture):
        return {record["name"]: record for record in capture}
    native = [by_name(capture) for capture in natives]
    upstream = [by_name(capture) for capture in upstreams]
    names = [record["name"] for record in natives[0]]
    failures = 0
    compared = unstable = 0
    for name in names:
        records = [capture.get(name) for capture in native + upstream]
        if any(record is None for record in records):
            print("MISSING", name)
            failures += 1
            continue
        cached = {record["cached_tokens"] for record in records}
        if len(cached) != 1:
            failures += 1
            print(f"FAIL {name}: cached_tokens differ {sorted(cached, key=str)}")
        native_ids = {tuple(capture[name]["output_ids"]) for capture in native}
        upstream_ids = {tuple(capture[name]["output_ids"]) for capture in upstream}
        if len(native_ids) != 1 or len(upstream_ids) != 1:
            unstable += 1
            print(f"unstable {name}: native {len(native_ids)} / upstream {len(upstream_ids)} "
                  "distinct outputs")
            continue
        compared += 1
        if native_ids != upstream_ids:
            failures += 1
            print(f"FAIL {name}: stable outputs differ")
    print(json.dumps({"requests": len(names), "ids_compared": compared, "unstable": unstable,
                      "failures": failures, "passed": failures == 0}))
    return 0 if failures == 0 else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    cap = sub.add_parser("capture")
    cap.add_argument("--url", required=True)
    cap.add_argument("--output", required=True)
    cmp_ = sub.add_parser("compare")
    cmp_.add_argument("--native", nargs="+", required=True)
    cmp_.add_argument("--upstream", nargs="+", required=True)
    args = parser.parse_args()
    if args.command == "capture":
        records = capture(args.url)
        with open(args.output, "w") as f:
            json.dump(records, f)
        return 0
    def load(paths):
        captures = []
        for path in paths:
            with open(path) as f:
                captures.append(json.load(f))
        return captures
    return compare(load(args.native), load(args.upstream))


if __name__ == "__main__":
    raise SystemExit(main())
