"""Exercise shared-prefix decode beyond the physical KV pool on a live server."""
import json
import os
from pathlib import Path
import sys
import urllib.request


def get(url):
    with urllib.request.urlopen(url, timeout=600) as response:
        return response.read()


def generate(url, payload):
    request = urllib.request.Request(
        url + "/generate", json.dumps(payload).encode(),
        {"Content-Type": "application/json"})
    return json.loads(get(request))


def main():
    url = os.environ.get("QVAC_GRID_TEST_DECODE_KV_URL", "").rstrip("/")
    fixture = os.environ.get("QVAC_GRID_TEST_DECODE_KV_REQUEST")
    if not url or not fixture or not Path(fixture).is_file():
        print("QVAC_GRID_TEST_SKIPPED: live decode KV server/request missing")
        return 77
    data = json.loads(Path(fixture).read_text())
    payload = data["request"]
    width = len(payload["input_ids"])
    assert width > 1 and all(isinstance(row, list) for row in payload["input_ids"])
    assert all(row == payload["input_ids"][0] for row in payload["input_ids"])
    assert payload["sampling_params"]["max_new_tokens"] >= 2
    info = json.loads(get(url + "/server_info"))
    state = info["internal_states"][0]
    physical = state["max_total_tokens"]
    buckets = state["decode_cuda_graph_bs"]
    assert buckets and width <= max(buckets), "request does not exercise decode graphs"
    assert width * (data["expanded_prompt_tokens"] + 1) > physical + max(buckets) + 1, (
        "request does not cross the former physical-pool graph capacity")
    get(url + "/flush_cache")
    warm = dict(payload, input_ids=payload["input_ids"][0])
    if "image_data" in warm:
        warm["image_data"] = payload["image_data"][0]
    generate(url, warm)
    rows = generate(url, payload)
    assert len(rows) == width
    for row in rows:
        meta = row["meta_info"]
        assert meta["prompt_tokens"] == data["expanded_prompt_tokens"]
        assert meta["completion_tokens"] == payload["sampling_params"]["max_new_tokens"]
    print("shared-prefix captured decode exceeds physical KV capacity: pass")
    return 0


if __name__ == "__main__":
    sys.exit(main())
