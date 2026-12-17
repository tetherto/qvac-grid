"""Served NEXTN lifecycle; numerical/performance parity is a separate gate."""
import concurrent.futures
import json
import math
import os
import urllib.request

url = os.environ.get("QVAC_GRID_TEST_GLM5_NEXT_NEXTN_URL", "").rstrip("/")
if not url:
    print("QVAC_GRID_TEST_SKIPPED: provide a GLM NEXTN server URL")
    raise SystemExit(77)


def get(path, body=None):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url + path, data, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as response:
        return json.load(response)


info = get("/server_info")
assert info.get("internal_states"), info


def generate(index, length):
    row = get("/generate", dict(
        input_ids=[100 + i % 32 for i in range(256)] + [200 + index],
        sampling_params=dict(temperature=0, max_new_tokens=length, ignore_eos=True)))
    assert len(row["output_ids"]) == length, row
    assert row["meta_info"]["finish_reason"]["type"] == "length", row
    return row


records = []
# Partial width budgets, a tracking boundary, concurrent prefix reuse and
# post-flush request-slot reuse all go through the serving scheduler.
for count, length in ((1, 1), (3, 17), (8, 33), (1, 257), (1, 9)):
    with concurrent.futures.ThreadPoolExecutor(max_workers=count) as executor:
        rows = list(executor.map(lambda i: generate(i, length), range(count)))
    records.append(dict(count=count, length=length, rows=rows))
    print(json.dumps(records[-1]), flush=True)
with urllib.request.urlopen(urllib.request.Request(url + "/flush_cache", data=b""), timeout=60) as response:
    assert "Cache flushed" in response.read().decode()
print(json.dumps(dict(post_flush=generate(0, 8))), flush=True)


def sampled(index):
    params = dict(temperature=0 if index == 0 else 0.8, top_k=20,
                  top_p=0.9, max_new_tokens=17, ignore_eos=True,
                  frequency_penalty=0.1, presence_penalty=0.1,
                  logit_bias={"100": 1})
    row = get("/generate", dict(text="Name three ways to save water at home.",
        sampling_params=params, return_logprob=True, top_logprobs_num=3,
        logprob_start_len=-1))
    assert len(row["output_ids"]) == 17, row
    meta = row["meta_info"]
    assert meta["spec_verify_ct"] > 0, row
    values = meta["output_token_logprobs"]
    assert len(values) == 17 and all(math.isfinite(x[0]) for x in values), row
    assert [x[1] for x in values] == row["output_ids"], row
    assert len(meta["output_top_logprobs"]) == 17, row
    return row


for count in (1, 3, 8):
    with concurrent.futures.ThreadPoolExecutor(max_workers=count) as executor:
        rows = list(executor.map(sampled, range(count)))
    print(json.dumps(dict(sampled_count=count, rows=rows)), flush=True)

# Each request must retain speculation while its matcher advances across
# overlapped steps. The C++ TP regression checks the precise barrier order.
with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
    rows = list(executor.map(lambda _: get("/generate", dict(
        text="Write eight digits.", sampling_params=dict(temperature=0.8,
            top_k=20, max_new_tokens=32, regex="[0-9]{8}"))), range(3)))
for row in rows:
    assert len(row["text"]) == 8 and row["text"].isascii() and row["text"].isdigit(), row
    assert row["meta_info"]["spec_verify_ct"] > 0, row
print(json.dumps(dict(grammar=rows)), flush=True)
info = get("/server_info")
acceptance = info["internal_states"][0]["avg_spec_accept_length"]
assert 1 <= acceptance <= 4, info
print(json.dumps(dict(acceptance=acceptance)), flush=True)
print("PASS NEXTN budgets, cached prefixes, tracking, row reuse, sampled/logprob/penalty and grammar traffic")
