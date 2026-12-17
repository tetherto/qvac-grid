#!/usr/bin/env python3
"""Exercise sampled DSpark serving without depending on exact RNG draws."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import struct
import time
import urllib.request


def request(base_url: str, tokens: int, top_k: int, top_p: float,
            prompt_tokens: int, stream: bool) -> dict:
    payload = {
        "input_ids": [1000 + 37 * index for index in range(prompt_tokens)],
        "sampling_params": {
            "temperature": 0.8,
            "top_k": top_k,
            "top_p": top_p,
            "max_new_tokens": tokens,
            "ignore_eos": True,
        },
        "stream": stream,
    }
    started = time.perf_counter()
    request = urllib.request.Request(
        base_url.rstrip("/") + "/generate",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=180) as response:
        if stream:
            result = None
            events = 0
            chunks = []
            for line in response:
                if line.startswith(b"data:"):
                    data = line[5:].strip()
                    if data and data != b"[DONE]":
                        result = json.loads(data)
                        events += 1
                        chunks.append(result.get("text", ""))
            assert result is not None
            assert events > 1 and result["meta_info"]["finish_reason"]
            assert "".join(chunks)
        else:
            result = json.loads(response.read())
    output = result.get("output_ids", [])
    if not stream:
        assert len(output) == tokens, result
        assert all(isinstance(token, int) and 0 <= token < 129280
                   for token in output), output
    return {
        "tokens": len(output) if not stream else None,
        "stream_events": events if stream else None,
        "seconds": time.perf_counter() - started,
        "first_tokens": output[:8],
        "runtime_metrics": result.get("meta_info", {}).get("runtime_metrics"),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--tokens", type=int, default=64)
    parser.add_argument("--prompt-tokens", type=int, default=128)
    parser.add_argument("--concurrent-only", action="store_true")
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--stream", action="store_true")
    parser.add_argument("--greedy-gate", action="store_true")
    parser.add_argument("--mixed", action="store_true",
                        help="batch a top-k=1 row with a sampled row")
    parser.add_argument("--controls", action="store_true",
                        help="test upstream verify-time penalties and bias")
    args = parser.parse_args()
    if args.controls:
        cases = [
            ("bias", {"logit_bias": {"42": 100.0}}),
            ("penalties", {
                "logit_bias": {"42": 100.0},
                "presence_penalty": 1.0,
                "frequency_penalty": 0.5,
                "repetition_penalty": 1.1,
            }),
        ]
        results = []
        for name, controls in cases:
            payload = {
                "input_ids": [1000 + 37 * index for index in range(128)],
                "sampling_params": {
                    "temperature": 0.8, "top_k": 20, "top_p": 1.0,
                    "max_new_tokens": 16,
                    "ignore_eos": True, **controls,
                },
            }
            started = time.perf_counter()
            response = urllib.request.Request(
                args.base_url.rstrip("/") + "/generate",
                data=json.dumps(payload).encode(),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(response, timeout=180) as stream:
                output = json.loads(stream.read())
            ids = output["output_ids"]
            assert ids == [42] * 16, (name, ids)
            results.append({"case": name, "tokens": ids,
                            "seconds": time.perf_counter() - started})
        logprob_payload = {
            "model": "DeepSeek-V4-Flash-0731", "prompt": [9419] * 128,
            "max_tokens": 4, "temperature": 0, "logprobs": 3,
        }
        response = urllib.request.Request(
            args.base_url.rstrip("/") + "/v1/completions",
            data=json.dumps(logprob_payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(response, timeout=180) as stream:
            completion = json.loads(stream.read())
        logprobs = completion["choices"][0]["logprobs"]
        assert len(logprobs["token_logprobs"]) == 4, logprobs
        assert all(len(row) == 3 for row in logprobs["top_logprobs"]), logprobs
        sampled_logprob_payload = {
            "model": "DeepSeek-V4-Flash-0731", "prompt": [9419] * 128,
            "max_tokens": 8, "temperature": 0.8, "top_p": 1.0,
            "logprobs": 3,
        }
        response = urllib.request.Request(
            args.base_url.rstrip("/") + "/v1/completions",
            data=json.dumps(sampled_logprob_payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(response, timeout=180) as stream:
            sampled_completion = json.loads(stream.read())
        sampled_logprobs = sampled_completion["choices"][0]["logprobs"]
        assert len(sampled_logprobs["token_logprobs"]) == 8, sampled_logprobs
        assert all(len(row) == 3 for row in sampled_logprobs["top_logprobs"]), sampled_logprobs
        print(json.dumps({"controls": results,
                          "greedy_logprobs": logprobs["token_logprobs"],
                          "sampled_logprobs": sampled_logprobs["token_logprobs"]}))
        return
    if args.greedy_gate:
        payload = {
            "input_ids": [9419] * 10_000,
            "sampling_params": {
                "temperature": 0.0,
                "max_new_tokens": 1_000,
                "ignore_eos": True,
            },
        }
        started = time.perf_counter()
        request_url = urllib.request.Request(
            args.base_url.rstrip("/") + "/generate",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request_url, timeout=180) as response:
            result = json.loads(response.read())
        ids = result["output_ids"]
        digest = hashlib.sha256()
        for token in ids:
            digest.update(struct.pack("<I", token))
        expected = "8266b120ecd0082287694f05d3499cfc755c4cf7921ad289e871fe06f67aa8bf"
        assert len(ids) == 1_000 and digest.hexdigest() == expected, (
            len(ids), digest.hexdigest())
        print(json.dumps({"greedy_gate": True,
                          "seconds": time.perf_counter() - started,
                          "sha256": digest.hexdigest()}))
        return
    cases = [(1, 1.0), (20, 0.8)] if args.mixed else [(-1, 1.0), (20, 0.8)]
    sequential = [] if args.concurrent_only else [
        request(args.base_url, args.tokens, top_k, top_p,
                args.prompt_tokens, args.stream)
        for top_k, top_p in cases
    ]
    concurrent_results = []
    for _ in range(args.rounds):
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            futures = [
                pool.submit(request, args.base_url, args.tokens, top_k, top_p,
                            args.prompt_tokens, args.stream)
                for top_k, top_p in cases
            ]
            concurrent_results.append([future.result() for future in futures])
    print(json.dumps({"sequential": sequential,
                      "concurrent": concurrent_results}))


if __name__ == "__main__":
    main()
