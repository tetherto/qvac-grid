"""EAGLE without radix tracking: cross recurrent checkpoint boundaries safely.

The caller owns an exclusive GPU claim and an already running EAGLE server
with --disable-radix-cache. Saved corpus IDs keep the request reproducible.
"""
import json
import os
from pathlib import Path
import sys
import urllib.request


def main():
    url = os.environ.get("QVAC_GRID_TEST_EAGLE_TRACKING_URL")
    corpus = os.environ.get("QVAC_GRID_TEST_EAGLE_TRACKING_CORPUS")
    output = os.environ.get("QVAC_GRID_TEST_EAGLE_TRACKING_RESULT")
    if not url or not corpus or not Path(corpus).is_file() or not output:
        print("QVAC_GRID_TEST_SKIPPED: EAGLE server, corpus and result path required")
        return 77
    tokens = json.loads(Path(corpus).read_text())
    if len(tokens) < 512:
        raise ValueError("checkpoint-boundary regression requires 512 corpus IDs")
    records = []
    for count in (300, 300, 16):
        request = dict(input_ids=tokens[:512], stream=False,
                       sampling_params=dict(temperature=0, max_new_tokens=count,
                                            ignore_eos=True))
        req = urllib.request.Request(url.rstrip("/") + "/generate",
                                     json.dumps(request).encode(),
                                     {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as response:
            result = json.load(response)
        records.append(dict(request=request, response=result))
        Path(output).write_text(json.dumps(records, indent=2) + "\n")
        actual = len(result.get("output_ids", []))
        if actual != count or result.get("error"):
            raise RuntimeError(f"EAGLE boundary/recovery returned {actual}/{count}: {result}")
        finish = result.get("meta_info", {}).get("finish_reason", {})
        if finish.get("type") != "length":
            raise RuntimeError(f"EAGLE boundary/recovery finish differs: {finish}")
    print("PASS EAGLE no-radix checkpoint boundaries and recovery: 616 tokens")
    return 0


if __name__ == "__main__":
    sys.exit(main())
