"""Live image lifecycle over a frozen corpus; final GLM tokens are informational."""
import base64
import concurrent.futures
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
import urllib.request

url = os.environ.get("QVAC_GRID_TEST_GLM5_NEXT_IMAGE_URL", "").rstrip("/")
corpus = Path(os.environ.get("QVAC_GRID_TEST_GLM5_NEXT_IMAGE_CORPUS", ""))
if not url or not corpus.is_file():
    print("QVAC_GRID_TEST_SKIPPED: provide GLM image URL and frozen corpus manifest")
    raise SystemExit(77)
chat_tokens = os.environ.get("QVAC_GRID_TEST_GLM5_NEXT_IMAGE_CHAT_PROMPT_TOKENS", "")
if not chat_tokens.isdigit() or int(chat_tokens) <= 0:
    raise ValueError("provide pinned upstream expanded chat prompt-token count")
manifest = json.loads(corpus.read_text())
media = manifest["media"]
for item in media.values():
    assert hashlib.sha256(Path(item["path"]).read_bytes()).hexdigest() == item["sha256"]

def request(path, body=None, raw=False):
    req = urllib.request.Request(url + path, None if body is None else json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1200) as response:
        return response.read().decode() if raw else json.load(response)

def body(case, tokens=8):
    images = ["data:image/png;base64," + base64.b64encode(Path(media[n]["path"]).read_bytes()).decode()
              for n in case["images"]]
    return dict(text=case["text"], image_data=images,
                sampling_params=dict(temperature=0, max_new_tokens=tokens, ignore_eos=True),
                return_logprob=True, logprob_start_len=-1)

def check(row, count):
    assert len(row["output_ids"]) == count, row
    values = row["meta_info"]["output_token_logprobs"]
    assert len(values) == count and all(math.isfinite(x[0]) for x in values), row
    assert [x[1] for x in values] == row["output_ids"], row

cases = manifest["cases"]
for case in cases:
    row = request("/generate", body(case))
    check(row, 8)
    assert row["meta_info"]["prompt_tokens"] == len(case["expanded_ids"]), row
    print(json.dumps(dict(kind="prompt-grid-budget", case=case["name"], response=row)), flush=True)

# Chat uses its own model template while the same ordered media envelope is
# collected by the shared frontend. Text-only chat is covered separately.
single = body(cases[0])
chat = dict(model=request("/v1/models")["data"][0]["id"],
    messages=[dict(role="user", content=[dict(type="text", text="Describe."),
    dict(type="image_url", image_url=dict(url=single["image_data"][0]))])],
    temperature=0, max_tokens=8, ignore_eos=True)
row = request("/v1/chat/completions", chat)
assert row["usage"]["completion_tokens"] == 8, row
assert row["usage"]["prompt_tokens"] == int(chat_tokens), row
print(json.dumps(dict(kind="image-chat", response=row)), flush=True)

# Abort only this owned request after receiving its first generated chunk.
rid = "glmv-image-cancel-" + str(time.time_ns())
stream = body(cases[-1], 512)
stream.update(rid=rid, stream=True)
req = urllib.request.Request(url + "/generate", json.dumps(stream).encode(), {"Content-Type": "application/json"})
with urllib.request.urlopen(req, timeout=1200) as response:
    for line in response:
        if line.startswith(b"data: ") and line[6:].strip() != b"[DONE]":
            first = json.loads(line[6:])
            break
    else:
        raise AssertionError("image stream produced no chunk")
    request("/abort_request", dict(rid=rid), raw=True)
    print(json.dumps(dict(kind="cancel", rid=rid, first=first)), flush=True)
check(request("/generate", body(cases[0])), 8)

if "--pressure" in sys.argv:
    # Shared 3K image prefix + eight distinct decode tails exceeds a 16K pool
    # at 2304 outputs. Record counters/logs; do not claim retraction from traffic alone.
    pressure_tokens = int(sys.argv[sys.argv.index("--pressure-tokens") + 1]) if "--pressure-tokens" in sys.argv else 2304
    if pressure_tokens <= 0:
        raise ValueError("pressure token budget must be positive")
    def pressure(index):
        payload = body(cases[-1], pressure_tokens)
        payload["text"] += f" Request {index}."
        payload["return_logprob"] = False
        return request("/generate", payload)
    before = request("/server_info")
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        rows = list(pool.map(pressure, range(8)))
    assert all(len(row["output_ids"]) == pressure_tokens for row in rows), rows
    if "--require-retraction" in sys.argv:
        assert any(row["meta_info"].get("num_retractions", 0) > 0 for row in rows), "workload did not exercise retraction"
    print(json.dumps(dict(kind="pressure", before=before, after=request("/server_info"), responses=rows)), flush=True)

print("PASS GLM image budgets/chat/cancellation/continuation" + ("/pressure" if "--pressure" in sys.argv else ""))
