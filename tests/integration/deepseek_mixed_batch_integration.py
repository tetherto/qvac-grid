#!/usr/bin/env python3
"""Start prefill after the first token of an active speculative decode."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import struct
import threading
import urllib.request


GOLDEN = "8266b120ecd0082287694f05d3499cfc755c4cf7921ad289e871fe06f67aa8bf"


def sha256_tokens(tokens):
    return hashlib.sha256(
        b"".join(struct.pack("<I", token) for token in tokens)
    ).hexdigest()


def request(base_url, generated_tokens, stream=False, first_token=None,
            prompt_tokens=10000, token_id=9419):
    payload = json.dumps({
        "input_ids": [token_id] * prompt_tokens,
        "sampling_params": {
            "temperature": 0,
            "max_new_tokens": generated_tokens,
            "ignore_eos": True,
        },
        "stream": stream,
    }).encode()
    req = urllib.request.Request(
        base_url.rstrip("/") + "/generate", data=payload,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=3600) as response:
        if not stream:
            return json.load(response)
        # /generate streams non-incrementally: every chunk carries
        # the accumulated text, so the last chunk is the whole output.
        chunks = []
        for raw_line in response:
            line = raw_line.decode().strip()
            if not line.startswith("data:") or line[5:].strip() == "[DONE]":
                continue
            result = json.loads(line[5:])
            chunks.append(result.get("text", ""))
            if first_token is not None and chunks[-1]:
                first_token.set()
                first_token = None
        if not chunks or not chunks[-1]:
            raise AssertionError("stream produced no tokens")
        return chunks[-1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--newcomer-prompt-tokens", type=int, default=10000)
    parser.add_argument("--newcomer-token-id", type=int, default=9419)
    args = parser.parse_args()
    if args.newcomer_prompt_tokens <= 0:
        parser.error("--newcomer-prompt-tokens must be positive")
    first_token = threading.Event()
    with ThreadPoolExecutor(max_workers=2) as executor:
        running = executor.submit(request, args.base_url, 1000, True, first_token)
        if not first_token.wait(timeout=120):
            raise AssertionError("running decode did not produce its first token")
        newcomer = executor.submit(
            request, args.base_url, 64, False, None,
            args.newcomer_prompt_tokens, args.newcomer_token_id)
        first_text = running.result()
        second = newcomer.result()
    reference = request(args.base_url, 1000)
    reference_ids = reference["output_ids"]
    if len(reference_ids) != 1000 or sha256_tokens(reference_ids) != GOLDEN:
        raise AssertionError("unmixed reference changed")
    if first_text != reference["text"]:
        raise AssertionError("mixed batch changed the running stream")
    second_ids = second["output_ids"]
    expected_newcomer = (reference_ids[:64]
                         if (args.newcomer_prompt_tokens == 10000 and
                             args.newcomer_token_id == 9419)
                         else request(args.base_url, 64, prompt_tokens=
                                      args.newcomer_prompt_tokens, token_id=
                                      args.newcomer_token_id)["output_ids"])
    if len(second_ids) != 64 or second_ids != expected_newcomer:
        raise AssertionError("mixed batch changed the new request")
    print(json.dumps({
        "passed": True,
        "reference_sha256_u32le": sha256_tokens(reference_ids),
        "newcomer_sha256_u32le": sha256_tokens(second_ids),
        "newcomer_prompt_tokens": args.newcomer_prompt_tokens,
        "newcomer_token_id": args.newcomer_token_id,
    }))


if __name__ == "__main__":
    main()
