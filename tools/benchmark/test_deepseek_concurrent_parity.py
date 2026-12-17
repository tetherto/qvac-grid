#!/usr/bin/env python3
"""Compare serial and concurrent DeepSeek requests with nonrepeating prompts."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import struct
import sys
import urllib.request


def run(url: str, tokens: list[int]) -> list[int]:
    payload = json.dumps(
        {
            "input_ids": tokens,
            "sampling_params": {
                "temperature": 0.0,
                "max_new_tokens": 128,
                "ignore_eos": True,
            },
        }
    ).encode()
    request = urllib.request.Request(
        url, data=payload, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        # Arbitrary token IDs can detokenize outside UTF-8. Compare numeric IDs.
        result = json.loads(response.read().decode("utf-8", errors="replace"))
    return result["output_ids"]


def summarize(output: list[int]) -> tuple[int, str]:
    digest = hashlib.sha256(
        b"".join(struct.pack("<I", token) for token in output)
    ).hexdigest()
    return len(output), digest


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("usage: test_deepseek_concurrent_parity.py <generate-url>")
    url = sys.argv[1]
    prompts = [
        [9419, 1000, 2000, 3000] * 512,
        [4000, 9419, 5000, 6000] * 512,
    ]
    serial = [run(url, prompt) for prompt in prompts]
    serial_repeat = [run(url, prompt) for prompt in prompts]
    with ThreadPoolExecutor(max_workers=2) as executor:
        parallel = list(executor.map(lambda prompt: run(url, prompt), prompts))
    passed = serial == serial_repeat == parallel
    print(
        json.dumps(
            {
                "serial": [summarize(output) for output in serial],
                "serial_repeat": [summarize(output) for output in serial_repeat],
                "parallel": [summarize(output) for output in parallel],
                "passed": passed,
            }
        )
    )
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
