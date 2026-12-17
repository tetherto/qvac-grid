#!/usr/bin/env python3
"""V4.1 served tail/cache/logprob contract; an external TP server is required."""
import concurrent.futures
import json
import math
import os
from pathlib import Path
import urllib.request


def main():
    url = os.environ.get("QVAC_GRID_TEST_V41_HTTP_URL")
    corpus = os.environ.get("QVAC_GRID_TEST_V41_HTTP_CORPUS")
    checkpoint = os.environ.get("QVAC_GRID_TEST_V41_CHECKPOINT")
    chunk = os.environ.get("QVAC_GRID_TEST_V41_HTTP_CHUNK_SIZE")
    if not all((url, corpus, checkpoint, chunk)):
        return 77
    if not Path(corpus).is_file() or not (Path(checkpoint) / "config.json").is_file():
        return 77
    config = json.loads((Path(checkpoint) / "config.json").read_text())
    config = {**config.get("text_config", {}), **config}
    window = int(config["sliding_window"])
    chunk = int(chunk)
    seed = json.loads(Path(corpus).read_text())[0]["input_ids"]
    assert seed and chunk > 0 and window > 0
    records = []

    def ids(n, offset=0):
        return (seed * ((n + len(seed) + offset) // len(seed)))[offset:offset + n]

    def generate(label, prompts, logprobs=False, sampled=False):
        payload = dict(input_ids=prompts, sampling_params=dict(
            temperature=.8 if sampled else 0, max_new_tokens=8, ignore_eos=True))
        if sampled:
            payload["sampling_params"].update(top_k=20, top_p=.8)
        if logprobs:
            payload.update(return_logprob=True, logprob_start_len=0, top_logprobs_num=3)
        request = urllib.request.Request(url.rstrip("/") + "/generate",
            data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=600) as response:
            value = json.load(response)
        rows = value if isinstance(value, list) else [value]
        inputs = prompts if isinstance(prompts[0], list) else [prompts]
        assert len(rows) == len(inputs), (label, value)
        for tokens, row in zip(inputs, rows):
            assert len(row["output_ids"]) == 8, (label, row)
            meta = row["meta_info"]
            assert meta["prompt_tokens"] == len(tokens), (label, meta)
            if logprobs:
                prompt = meta["input_token_logprobs"]
                output = meta["output_token_logprobs"]
                assert len(prompt) == len(tokens) and len(output) == 8, (label, meta)
                assert all(x[0] is None or math.isfinite(x[0]) for x in prompt + output)
                assert len(meta["output_top_logprobs"]) == 8
                assert all(len(x) == 3 for x in meta["output_top_logprobs"])
        records.append(dict(label=label, payload=payload, response=value))
        print("PASS", label, flush=True)
        return rows

    generate("cache-cold", ids(4 * window + 1))
    hit = generate("cache-prefix-hit", ids(5 * window + 1))
    assert hit[0]["meta_info"].get("cached_tokens", 0) > 0, hit
    generate("mixed-tail-boundaries", [ids(n, i) for i, n in enumerate(
        [max(1, window // 4 - 1), window - 1, window, window + 1, 2 * window + 1])])
    generate("chunked-prompt-logprobs", ids(chunk + window + 1, 3), True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        futures = [pool.submit(generate, "concurrent-" + str(n), ids(n, i + 5), lp)
            for i, (n, lp) in enumerate([(window + 1, False),
                (2 * window + 1, True), (chunk + window + 1, False)])]
        for future in futures:
            future.result()
    generate("sampled", ids(window + 1, 9), True, True)
    generate("post-traffic-reuse", ids(2 * window + 1, 11))
    if destination := os.environ.get("QVAC_GRID_TEST_V41_HTTP_OUTPUT"):
        Path(destination).write_text(json.dumps(records, indent=2))
    print(json.dumps(dict(passed=True, requests=sum(
        len(x["response"]) if isinstance(x["response"], list) else 1 for x in records))))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
