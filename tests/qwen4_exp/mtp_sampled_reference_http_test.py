#!/usr/bin/env python3
"""Replay sampled MTP requests against agreeing patched-SGLang references.

The fixture is a list of {request: /generate payload, responses: [response, ...]}.
Each case needs two independent reference launches with identical tokens,
acceptance statistics and (when requested) output/top logprobs. Launch the
native URL with the same checkpoint, steps, graph and overlap configuration.
"""

import json
import os
from pathlib import Path
import struct
import urllib.request


def normalized(response):
    info = response["meta_info"]
    result = {"output_ids": response["output_ids"]}
    for key in ("spec_verify_ct", "spec_num_correct_drafts",
                "spec_num_proposed_drafts", "spec_correct_drafts_histogram"):
        result[key] = info[key]
    if info.get("output_token_logprobs"):
        def logprobs(values):
            return [(struct.pack("f", value), token) for value, token, *_ in values]
        result["logprobs"] = logprobs(info["output_token_logprobs"])
        result["top_logprobs"] = [logprobs(row) for row in info["output_top_logprobs"]]
    return result


def main():
    url = os.environ.get("QVAC_GRID_TEST_QWEN_MTP_SAMPLED_URL", "").rstrip("/")
    fixture = Path(os.environ.get("QVAC_GRID_TEST_QWEN_MTP_SAMPLED_REFERENCE", ""))
    if not url or not fixture.is_file():
        print("QVAC_GRID_TEST_SKIPPED: provide the sampled MTP URL and upstream fixture")
        return
    cases = json.loads(fixture.read_text())
    if not cases:
        raise AssertionError("empty sampled MTP reference")
    for index, case in enumerate(cases):
        references = case["responses"]
        if len(references) < 2:
            raise AssertionError("two independent upstream launches required")
        expected = normalized(references[0])
        if any(normalized(row) != expected for row in references[1:]):
            raise AssertionError(f"upstream references disagree: case {index}")
        with urllib.request.urlopen(urllib.request.Request(
                url + "/flush_cache?timeout=60", data=b""), timeout=90) as response:
            response.read()
        request = urllib.request.Request(
            url + "/generate", json.dumps(case["request"]).encode(),
            {"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=600) as response:
            actual = normalized(json.load(response))
        for key, value in expected.items():
            if actual.get(key) != value:
                raise AssertionError(f"sampled MTP mismatch: case {index}, {key}")
    print(f"exact_sampled_mtp_cases={len(cases)}")


if __name__ == "__main__":
    main()
