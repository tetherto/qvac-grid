"""Compare a served config with its frozen pinned request and token response."""
import json
import os
from pathlib import Path
import sys
import urllib.request
sys.path.append(str(Path(__file__).resolve().parents[2] / "tools"))
from sglang_commit import SGLANG_COMMIT  # noqa: E402

mode = sys.argv[1]
prefix = "QVAC_GRID_TEST_" + mode.upper()
url = os.environ[prefix + "_URL"].rstrip("/")
reference = json.loads(Path(os.environ[prefix + "_REFERENCE"]).read_text())
assert reference["upstream_revision"] == SGLANG_COMMIT
assert reference["language_model_only"] == (mode == "language_only")
if mode == "nextn":
    assert reference["speculative_algorithm"] == "NEXTN"
body = reference["request"]
assert bool(body.get("image_data")) == (mode == "stock_image")
body = dict(body, stream=False)
# The frozen response was recorded with an empty prefix cache. Reproduce
# that state: a cache hit changes prefill shapes and quantized GEMM tactics.
flush = urllib.request.Request(url + "/flush_cache", b"{}",
                               {"Content-Type": "application/json"})
with urllib.request.urlopen(flush, timeout=600) as response:
    response.read()
request = urllib.request.Request(url + "/generate", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
with urllib.request.urlopen(request, timeout=600) as response:
    actual = json.load(response)
responses = actual if isinstance(actual, list) else [actual]
expected = reference["output_ids"] if isinstance(actual, list) else [reference["output_ids"]]
assert len(responses) == len(expected)
for index, (response, wanted) in enumerate(zip(responses, expected)):
    logs = response["meta_info"]["output_token_logprobs"]
    ids = response.get("output_ids", [row[1] for row in logs])
    assert ids == wanted, (index, ids, wanted)
    assert len(ids) == body["sampling_params"]["max_new_tokens"]
print(f"PASS {mode}: {len(responses)} requests match the pin's literal tokens")
