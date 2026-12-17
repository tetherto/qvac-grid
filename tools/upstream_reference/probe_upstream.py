#!/usr/bin/env python3
"""Record reference outputs from a running SGLang server.

Development/CI tool. Talks HTTP only, so the same prompts can be replayed
against qvac_grid_server (--backend native) and compared token by token.

Writes <output>:
  server_info    /server_info (resolved arguments), --backend upstream only
  model_info     /model_info
  cases[]        per prompt: input_ids, output_ids, SHA-256 of output_ids
                 (little-endian uint32, as tools/benchmark_gate.py), finish
                 reason, per-token logprobs and top-k logprobs

Prompts are token IDs so both servers see identical input. --chat-prompt adds
cases rendered by the checkpoint's chat template (tokenized here with the
checkpoint tokenizer; the IDs are stored, so replay needs no tokenizer).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path


def token_hash(token_ids: list[int]) -> str:
    digest = hashlib.sha256()
    for token_id in token_ids:
        digest.update(struct.pack("<I", token_id))
    return digest.hexdigest()


def request(url: str, payload: dict | None = None, timeout: int = 3600):
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"},
        method="GET" if payload is None else "POST")
    with urllib.request.urlopen(req, timeout=timeout) as response:
        body = response.read()
    if not body:
        return None
    try:
        return json.loads(body)
    except json.JSONDecodeError:
        # /flush_cache and a few control endpoints answer with plain text.
        return {"text": body.decode(errors="replace")}


def optional_get(url: str):
    try:
        return request(url)
    except (urllib.error.HTTPError, urllib.error.URLError) as error:
        return {"unavailable": str(error)}


def build_cases(args) -> list[dict]:
    cases = []
    for length in args.repeated_lengths:
        cases.append({
            "name": f"repeat{args.token_id}x{length}",
            "input_ids": [args.token_id] * length,
        })
    if args.chat_prompt:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.model)
        for index, prompt in enumerate(args.chat_prompt):
            text = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False, add_generation_prompt=True)
            cases.append({
                "name": f"chat{index}",
                "prompt": prompt,
                "input_ids": tokenizer(text, add_special_tokens=False)["input_ids"],
            })
    return cases


def run_case(base: str, case: dict, args) -> dict:
    payload = {
        "input_ids": case["input_ids"],
        "sampling_params": {
            "temperature": 0.0,
            "max_new_tokens": args.max_new_tokens,
            "ignore_eos": args.ignore_eos,
        },
        "return_logprob": not args.no_logprob,
        "top_logprobs_num": args.top_logprobs,
        "logprob_start_len": -1,
    }
    started = time.perf_counter()
    response = request(base + "/generate", payload)
    elapsed = time.perf_counter() - started
    meta = response["meta_info"]
    output_ids = response.get("output_ids") or [
        int(entry[1]) for entry in meta.get("output_token_logprobs", [])]
    return {
        **case,
        "input_len": len(case["input_ids"]),
        "output_ids": output_ids,
        "output_sha256": token_hash(output_ids),
        "text": response.get("text"),
        "finish_reason": meta.get("finish_reason"),
        "output_token_logprobs": meta.get("output_token_logprobs"),
        "output_top_logprobs": meta.get("output_top_logprobs"),
        "seconds": elapsed,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", default="http://127.0.0.1:30000")
    parser.add_argument("--backend", choices=("upstream", "native"), default="upstream")
    parser.add_argument("--model", help="checkpoint directory (tokenizer for --chat-prompt)")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--token-id", type=int, default=9419)
    parser.add_argument("--repeated-lengths", type=int, nargs="*",
                        default=[1, 64, 8191, 8192, 8193, 10000])
    parser.add_argument("--chat-prompt", action="append", default=[])
    parser.add_argument("--replay", type=Path,
                        help="reuse the input_ids of an earlier output file")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--ignore-eos", action="store_true")
    parser.add_argument("--top-logprobs", type=int, default=5)
    parser.add_argument("--no-logprob", action="store_true",
                        help="request token ids only (return_logprob false)")
    parser.add_argument("--autotune-cache", type=Path,
                        help="FlashInfer cache used for this reference; record its SHA-256")
    args = parser.parse_args()

    base = args.url.rstrip("/")
    if args.replay:
        cases = [{k: c[k] for k in ("name", "input_ids", "prompt") if k in c}
                 for c in json.loads(args.replay.read_text())["cases"]]
    else:
        cases = build_cases(args)

    result = {
        "backend": args.backend,
        "url": base,
        "max_new_tokens": args.max_new_tokens,
        "ignore_eos": args.ignore_eos,
        "model_info": optional_get(base + "/model_info"),
        "cases": [],
    }
    if args.backend == "upstream":
        result["server_info"] = optional_get(base + "/server_info")
    if args.autotune_cache:
        result["autotune_source"] = {"flashinfer_cache_sha256": hashlib.sha256(
            args.autotune_cache.read_bytes()).hexdigest()}
    for case in cases:
        # Every case starts from an empty prefix cache.
        try:
            request(base + "/flush_cache", {})
        except (urllib.error.HTTPError, urllib.error.URLError):
            pass
        record = run_case(base, case, args)
        print(f"{record['name']}: in={record['input_len']} "
              f"out={len(record['output_ids'])} sha={record['output_sha256'][:16]} "
              f"{record['seconds']:.2f}s", file=sys.stderr)
        result["cases"].append(record)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
