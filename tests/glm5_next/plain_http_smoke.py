"""Exercise a live plain GLM server; this is a lifecycle smoke, not parity."""
import json
import math
import os
import sys
import urllib.error
import urllib.request

url = os.environ.get("QVAC_GRID_TEST_GLM5_NEXT_URL", "").rstrip("/")
if not url:
    print("QVAC_GRID_TEST_SKIPPED: provide a plain GLM server URL")
    raise SystemExit(77)


def request(path, body=None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url + path, data, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as response:
        return json.load(response)


records = []
for count, temperature in (() if "--chat-only" in sys.argv else
                           ((1, 0), (2, 0), (1, 0.8), (2, 0.8), (1, 0))):
    prompts = ["Explain why the sky looks blue.", "Name three ways to save water at home."][:count]
    rows = request("/generate", dict(
        text=prompts if count > 1 else prompts[0],
        sampling_params=dict(temperature=temperature, max_new_tokens=8, ignore_eos=True),
        return_logprob=True, top_logprobs_num=3, logprob_start_len=-1))
    rows = rows if isinstance(rows, list) else [rows]
    assert len(rows) == count, rows
    for row in rows:
        assert len(row["output_ids"]) == 8, row
        info = row["meta_info"]
        values = info["output_token_logprobs"]
        assert len(values) == 8 and all(math.isfinite(x[0]) for x in values), row
        assert [x[1] for x in values] == row["output_ids"], row
        assert len(info["output_top_logprobs"]) == 8, row
    records.append(dict(count=count, temperature=temperature, responses=rows))
    print(json.dumps(records[-1]), flush=True)

# Negative output lengths are rejected with HTTP 400. Prompt vocabulary
# bounds are not checked; do not invent a stronger contract for this model's
# lifecycle smoke.
try:
    request("/generate", dict(input_ids=[1], sampling_params=dict(max_new_tokens=-1)))
except urllib.error.HTTPError as error:
    assert error.code == 400, error
else:
    raise AssertionError("negative max_new_tokens was accepted")

model = request("/v1/models")["data"][0]["id"]
chat = dict(model=model, messages=[dict(role="user", content="Why is the sky blue?")],
    temperature=0, max_tokens=8, ignore_eos=True)
row = request("/v1/chat/completions", chat)
message = row["choices"][0]["message"]
assert message["role"] == "assistant", row
assert message.get("content") or message.get("reasoning_content"), row
assert row["usage"]["completion_tokens"] == 8, row
print(json.dumps(dict(chat_response=row)), flush=True)

chat["stream"] = True
req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(chat).encode(),
    {"Content-Type": "application/json"})
pieces, done = [], False
with urllib.request.urlopen(req, timeout=600) as response:
    for line in response:
        if not line.startswith(b"data: "):
            continue
        data = line[6:].strip()
        if data == b"[DONE]":
            done = True
            break
        pieces.append(json.loads(data))
assert done and pieces, pieces
assert any(choice.get("delta", {}).get("content") or
           choice.get("delta", {}).get("reasoning_content")
           for piece in pieces for choice in piece.get("choices", [])), pieces
assert any(choice.get("finish_reason") is not None
           for piece in pieces for choice in piece.get("choices", [])), pieces
print(json.dumps(dict(chat_stream=pieces)), flush=True)
print("PASS GLM text chat, streaming and invalid-sampling continuation" if "--chat-only" in sys.argv else
      "PASS plain GLM HTTP: greedy/sampled batches, logprobs, row reuse, invalid input, text chat and streaming")
