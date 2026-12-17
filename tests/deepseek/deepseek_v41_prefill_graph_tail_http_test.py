"""V4.1 breakable prefill graphs: the decoder replay tail across bucket classes.

Against a V4.1 server launched with `--cuda-graph-backend-prefill breakable`
(QVAC_GRID_TEST_DEEPSEEK_PREFILL_GRAPH_URL). Buckets of at least 2048 tokens
run the late-layer tail in one break on the live tail rows: from the row-bucket
tail graph covering them (at most 2048 rows), eagerly above that. Cases: a long
prompt's chunks (a window-sized tail per chunk), a batch of short prompts whose
rows all are tail rows (eager above 2048 rows, graph buckets of 2048 and 1280
rows below). A shorter bucket keeps the tail captured. Every request must
return its full greedy output; Marlin MoE is run-to-run nondeterministic, so
tokens are not compared.
"""
import json
import os
import urllib.request

url = os.environ.get("QVAC_GRID_TEST_DEEPSEEK_PREFILL_GRAPH_URL")
if not url:
    print("QVAC_GRID_TEST_SKIPPED: set QVAC_GRID_TEST_DEEPSEEK_PREFILL_GRAPH_URL")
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


# Several chunks of one long prompt: tail break with a window-sized tail.
generate([prompt(9000)], "long-prompt-chunks")
# Forty short prompts in one step (about 2400 tokens): every row is a tail row.
generate([prompt(60, row) for row in range(40)], "short-batch-tail-break")
# Sixteen 150-token prompts: a 2400-token step whose tail is 16 windows
# (the 2048-row tail graph).
generate([prompt(150, row) for row in range(16)], "tail-graph-2048")
# Ten 250-token prompts: 2500 tokens, a 1280-row tail graph.
generate([prompt(250, row) for row in range(10)], "tail-graph-1280")
# A bucket below 2048 tokens keeps the captured tail.
generate([prompt(1500)], "captured-tail")
# The long prompt again after both shapes have replayed.
generate([prompt(9000, 1)], "long-prompt-repeat")
print("PASS", flush=True)
