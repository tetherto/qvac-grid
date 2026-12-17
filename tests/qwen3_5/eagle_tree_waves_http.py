"""Repeated queued EAGLE tree waves against a caller-owned, claimed server."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import sys
import threading
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/benchmark"))
from benchmark_gate_http import request


def main():
    url = os.environ.get("QVAC_GRID_TEST_EAGLE_TREE_URL", "").rstrip("/")
    corpus = os.environ.get("QVAC_GRID_TEST_EAGLE_TREE_CORPUS")
    output = os.environ.get("QVAC_GRID_TEST_EAGLE_TREE_RESULT")
    if not url or not corpus or not Path(corpus).is_file() or not output:
        print("QVAC_GRID_TEST_SKIPPED: tree server, corpus and result path required")
        return 77
    with urllib.request.urlopen(url + "/server_info", timeout=60) as response:
        info = json.load(response)
    if (info["tp_size"] != 1 or info["speculative_eagle_topk"] <= 1
            or info["max_running_requests"] != 4 or not info["disable_radix_cache"]
            or info["disable_prefill_cuda_graph"] or info["disable_overlap_schedule"]):
        raise ValueError("regression needs TP1 tree, running4, radix off, graphs and overlap on")
    tokens = json.loads(Path(corpus).read_text())
    if isinstance(tokens, dict):
        tokens = tokens.get("input_ids", tokens.get("tokens"))
    if not isinstance(tokens, list) or len(tokens) < 512 + 7 * 257:
        raise ValueError("regression requires 2311 corpus token IDs")
    records = []
    for wave in range(20):
        flush = urllib.request.Request(url + "/flush_cache", data=b"")
        with urllib.request.urlopen(flush, timeout=60) as response:
            if b"Cache flushed" not in response.read():
                raise RuntimeError("cache flush was not acknowledged")
        barrier = threading.Barrier(8)
        with ThreadPoolExecutor(8) as pool:
            rows = list(pool.map(lambda i: request(
                url, tokens[i * 257:i * 257 + 512], 256, barrier), range(8)))
        if any(row["finish_reason"].get("type") != "length" for row in rows):
            raise RuntimeError("tree wave stopped before its token limit")
        records.append(rows)
        Path(output).write_text(json.dumps(records) + "\n")
        print(f"tree C8 wave {wave + 1}/20", flush=True)
    # Asynchronous C8 partitions vary with arrival order; exact token parity
    # belongs to the separate C1/ordered-C8 gate, not this availability check.
    return 0


if __name__ == "__main__":
    sys.exit(main())
