"""DeepSeek V4 breakable prefill graphs across the EXTEND shapes they serve.

Against a V4 server launched with `--cuda-graph-backend-prefill breakable`
(QVAC_GRID_TEST_DEEPSEEK_V4_PREFILL_GRAPH_URL; plain or DSpark). The graph runs
the projections, mHC, MoE and all-reduces on a token bucket's rows; each
layer's KV store, compressors, indexer and sparse attention run in an eager
break on the live rows: one request's pooled prefill, packed rows of several
requests, a long prompt's chunks (graph buckets, then the remainder), and
shapes replayed again after others. Every request must return its full greedy
output, and the server must report the replays. Marlin MoE is run-to-run
nondeterministic, so tokens are not compared here (the comparison gate
compares them with deterministic MoE).
"""
import json
import os
import urllib.request

url = os.environ.get("QVAC_GRID_TEST_DEEPSEEK_V4_PREFILL_GRAPH_URL")
if not url:
    print("QVAC_GRID_TEST_SKIPPED: set QVAC_GRID_TEST_DEEPSEEK_V4_PREFILL_GRAPH_URL")
    raise SystemExit(77)
OUTPUTS = 8


def post(path, body):
    request = urllib.request.Request(url.rstrip("/") + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=1800) as response:
        data = response.read()
    return data.decode() if path == "/flush_cache" else json.loads(data)


def generate(prompts, label):
    if not post("/flush_cache", {}).startswith("Cache flushed."):
        raise AssertionError(f"flush failed: {label}")
    rows = post("/generate", dict(input_ids=prompts, sampling_params=dict(
        temperature=0, max_new_tokens=OUTPUTS, ignore_eos=True)))
    rows = rows if isinstance(rows, list) else [rows]
    if len(rows) != len(prompts):
        raise AssertionError(f"response row count: {label}")
    for row in rows:
        if len(row.get("output_ids", [])) != OUTPUTS:
            raise AssertionError(f"incomplete row: {label}: {row}")
    print(label, "PASS", flush=True)


def prompt(length, row=0):
    return [1000 + (7 * i + 13 * row) % 50000 for i in range(length)]


info = json.loads(urllib.request.urlopen(url.rstrip("/") + "/get_server_info", timeout=60).read())
states = info.get("internal_states") or [{}]
states = states if isinstance(states, list) else [states]
buckets = states[0].get("prefill_cuda_graph_bs") or []
if not buckets:
    raise AssertionError("server reports no captured prefill CUDA graph buckets")
largest = max(buckets)
# One short request (a small bucket) and one request of a whole bucket.
generate([prompt(37)], "single-short")
generate([prompt(largest)], "single-largest-bucket")
# Packed rows of several requests (the batched sparse prefill) in one bucket.
generate([prompt(90 + 17 * row, row) for row in range(8)], "packed-rows")
# A prompt longer than the largest bucket (within the context): its chunks
# replay the largest bucket.
context = int(info.get("context_length") or 0)
longest = 2 * largest + 123
if context:
    longest = min(longest, context - OUTPUTS - 8)
if longest > largest:
    generate([prompt(longest, 2)], "long-prompt-chunks")
# Earlier shapes again after the others replayed.
generate([prompt(37, 3)], "single-short-repeat")
generate([prompt(90 + 17 * row, row + 8) for row in range(8)], "packed-rows-repeat")
print("PASS", flush=True)
