#!/usr/bin/env python3
"""Check DeepSeek priority admission and running-request preemption."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import struct
import time
import urllib.request


def generate(base, name, prompt_tokens, new_tokens, priority):
    payload = {
        "input_ids": [9419] * prompt_tokens,
        "priority": priority,
        "sampling_params": {
            "temperature": 0,
            "max_new_tokens": new_tokens,
            "ignore_eos": True,
        },
    }
    request = urllib.request.Request(
        base + "/generate",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=3600) as response:
        output = json.load(response)
    ids = output["output_ids"]
    assert len(ids) == new_tokens, (name, output)
    digest = hashlib.sha256(
        b"".join(struct.pack("<I", token) for token in ids)
    ).hexdigest()
    return name, time.monotonic(), digest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--expect-preemption", action="store_true")
    args = parser.parse_args()
    base = args.base_url.rstrip("/")
    with ThreadPoolExecutor(max_workers=3) as executor:
        blocker = executor.submit(generate, base, "blocker", 10000, 1000, 0)
        time.sleep(0.2)
        low = executor.submit(generate, base, "low", 128, 1, 1)
        time.sleep(0.05)
        high = executor.submit(generate, base, "high", 128, 1, 10)
        completed = [future.result() for future in as_completed(
            (blocker, low, high))]
    names = [item[0] for item in completed]
    if args.expect_preemption:
        assert names.index("high") < names.index("blocker"), names
        assert blocker.result()[2] == (
            "8266b120ecd0082287694f05d3499cfc755c4cf7921ad289e871fe06f67aa8bf"
        )
    else:
        assert names == ["blocker", "high", "low"], names
    print(json.dumps({"passed": True, "completion_order": names,
                      "blocker_sha256_u32le": blocker.result()[2]}))


if __name__ == "__main__":
    main()
