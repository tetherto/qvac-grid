"""Replay run571's packed EXTEND rows with rank consensus enabled by the launcher."""
import hashlib
import json
import os
from pathlib import Path
import urllib.request

url = os.environ.get("QVAC_GRID_TEST_DEEPSEEK_GRAPH_URL")
if not url:
    print("QVAC_GRID_TEST_SKIPPED: set QVAC_GRID_TEST_DEEPSEEK_GRAPH_URL")
    raise SystemExit(77)
out = os.environ.get("QVAC_GRID_TEST_PACKED_EXTEND_OUT")
out = Path(out) if out else None
if out:
    out.mkdir(parents=True, exist_ok=False)


def post(path, body, label):
    payload = json.dumps(body).encode()
    if out:
        (out / (label + ".request.json")).write_bytes(payload)
        (out / (label + ".sha256")).write_text(hashlib.sha256(payload).hexdigest() + "\n")
    request = urllib.request.Request(url.rstrip("/") + path, data=payload,
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=600) as response:
        data = response.read()
    if out:
        (out / (label + ".response.json")).write_bytes(data)
    return data.decode() if path == "/flush_cache" else json.loads(data)


def check_rows(prompts, logprobs, label):
    flushed = post("/flush_cache", {}, label + "-flush")
    if not flushed.startswith("Cache flushed."):
        raise AssertionError(f"flush failed: {flushed}")
    body = dict(input_ids=prompts,
                sampling_params=dict(temperature=0, max_new_tokens=32, ignore_eos=True),
                return_logprob=logprobs)
    if logprobs:
        body["logprob_start_len"] = -1
    rows = post("/generate", body, label + "-generate")
    if not isinstance(rows, list) or len(rows) != len(prompts):
        raise AssertionError(f"response row count: {label}")
    for row in rows:
        if len(row.get("output_ids", [])) != 32:
            raise AssertionError(f"incomplete row: {label}: {row}")
        if logprobs and len(row["meta_info"]["output_token_logprobs"]) != 32:
            raise AssertionError(f"incomplete logprobs: {label}: {row}")
    print(label, "PASS", flush=True)
    return len(rows)


# Preserve the original order, flush boundaries, distinct row IDs and three
# repeats. L3/C8's first logprob batch failed at epoch 105 in run571.
requests = tokens = 0
for logprobs in (True, False):
    for length in (3, 17, 1000):
        for concurrency in (1, 4, 8):
            for repeat in range(3):
                label = f"{'logprobs' if logprobs else 'fast'}-{length}-c{concurrency}-r{repeat}"
                prompts = [[1000 + i % 7 + row for i in range(length)]
                           for row in range(concurrency)]
                requests += check_rows(prompts, logprobs, label)
                tokens += concurrency * 32

# Variable C128 history widths and prompts longer than the configured 8192
# token chunk exercise prefix-tail gathers on subsequent scheduler steps.
lengths = (3, 127, 128, 129, 1023, 1025, 8191, 8193)
prompts = [[1000 + i % 7 + row for i in range(length)]
           for row, length in enumerate(lengths)]
requests += check_rows(prompts, False, "mixed-lengths-cross-chunk-c8")
tokens += len(prompts) * 32
print(f"PASS {requests} requests, {tokens} tokens; run571 L3/C8 included", flush=True)
