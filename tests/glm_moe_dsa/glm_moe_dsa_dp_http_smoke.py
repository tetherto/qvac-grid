"""Served GLM-5.3 under attention DP8 and EP8 with NEXTN.

Run against a server of the block-FP8 checkpoint and one of the NVFP4
checkpoint (QVAC_GRID_TEST_GLM_MOE_DSA_URL). Every answer is checkable, so a
misplaced expert block, shard row or draft shows up as a wrong answer, and the
batch shapes cover idle shards, unequal shards, packed prefills and prompts
beyond the sparse attention's top-k.
"""
import concurrent.futures
import json
import os
import urllib.request

url = os.environ.get("QVAC_GRID_TEST_GLM_MOE_DSA_URL", "").rstrip("/")
if not url:
    print("QVAC_GRID_TEST_SKIPPED: provide a GLM-5.3 attention-DP server URL")
    raise SystemExit(77)


def call(path, body=None):
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(url + path, data, {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=900) as response:
        return json.load(response)


def filler(index, lines):
    return "".join(f"Shelf {index}-{i} holds {(i * 37 + index) % 90 + 10} books.\n" for i in range(lines))


def recall(index, lines):
    """The code stands early in a prompt of about 12 tokens per line."""
    code = 100000 + 7919 * (index + 1)
    prompt = (f"Note {index}: the access code is {code}.\n" + filler(index, lines) +
              f"Question: what is the access code in note {index}?\nAnswer: the access code is")
    row = call("/generate", dict(text=prompt, sampling_params=dict(temperature=0, max_new_tokens=12)))
    assert str(code) in row["text"], (index, lines, code, row["text"])
    return row


def wave(lines):
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(lines)) as executor:
        rows = list(executor.map(recall, range(len(lines)), lines))
    print(f"passed requests={len(lines)} prompt tokens "
          f"{min(r['meta_info']['prompt_tokens'] for r in rows)}-"
          f"{max(r['meta_info']['prompt_tokens'] for r in rows)}", flush=True)


wave([4])                                    # seven idle shards
wave([4, 40, 8])                             # unequal shards
wave([8] * 8)
wave([600] * 8)                              # full prefill chunks on every shard
wave([1500, 4, 700, 4, 4, 300, 4, 4, 4, 4])  # sparse and dense rows together
wave([6 + i % 11 for i in range(64)])        # packed prefills, eight rows a shard

row = call("/generate", dict(text="Count from 1 to 60, separated by spaces: 1 2 3 4 5",
                             sampling_params=dict(temperature=0, max_new_tokens=128)))
numbers = [int(word) for word in row["text"].split() if word.isdigit()][:25]
assert numbers == list(range(6, 31)), row["text"]
# Without an accepted draft a verify step yields one token, so counting must
# take clearly fewer steps than tokens.
meta = row["meta_info"]
assert meta["spec_verify_ct"] > 0 and meta["completion_tokens"] > 1.5 * meta["spec_verify_ct"], meta
print("PASS GLM-5.3 attention-DP recall over idle, unequal, packed and sparse batches, NEXTN accepted")
