#!/usr/bin/env python3
"""Exercise an exclusively owned live HiCache server; missing inputs skip CTest.

Corpus: {target: [token IDs], pressure: [[token IDs], ...], cycles: 8,
         output_tokens: 32, cancel_tokens: 256, prime_count: 3}.
The caller supplies identical corpus/server flags to SGLang and this server and
compares the saved completed responses. Cancellation length is intentionally untimed.
"""
import json
import os
from pathlib import Path
import sys
import urllib.request


def main():
    url = os.environ.get("QVAC_GRID_TEST_HICACHE_URL")
    corpus_path = os.environ.get("QVAC_GRID_TEST_HICACHE_CORPUS")
    output = os.environ.get("QVAC_GRID_TEST_HICACHE_RESULT")
    if not url or not corpus_path or not Path(corpus_path).is_file() or not output:
        print("SKIP: live HiCache URL, corpus and result directory required")
        return 77
    corpus = json.loads(Path(corpus_path).read_text())
    target, pressure = corpus["target"], corpus["pressure"]
    cycles = corpus.get("cycles", 8)
    count = corpus.get("output_tokens", 32)
    cancel_count = corpus.get("cancel_tokens", 256)
    primes = corpus.get("prime_count", 3)
    if not target or not pressure or cycles < 2 or count < 1 or cancel_count <= count or primes < 1:
        raise ValueError("nonempty target/pressure, cycles>=2, and cancel_tokens>output_tokens required")
    out = Path(output)
    out.mkdir(parents=True, exist_ok=False)
    records = []

    def save(name, value):
        (out / name).write_text(json.dumps(value, indent=2) + "\n")

    def open_request(path, payload):
        req = urllib.request.Request(url.rstrip("/") + path,
                                     data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
        return urllib.request.urlopen(req, timeout=600)

    def api(path, payload):
        with open_request(path, payload) as response:
            raw = response.read().decode()
        try:
            return json.loads(raw)
        except ValueError:
            return {"raw_response": raw}

    def payload(ids, length):
        return {"input_ids": ids, "sampling_params": {
            "temperature": 0, "max_new_tokens": length, "ignore_eos": True},
            "return_logprob": True, "logprob_start_len": -1}

    def generate(label, ids, length=count):
        reply = api("/generate", payload(ids, length))
        if "error" in reply or len(reply.get("output_ids", [])) != length:
            raise AssertionError((label, reply))
        records.append({"label": label, "response": reply})
        save("requests.json", records)
        return reply

    def flush(label):
        save(label + "-flush.json", api("/flush_cache?timeout=60", {}))

    def host_hit(reply):
        details = reply.get("meta_info", {}).get("cached_tokens_details") or {}
        return details.get("host", 0) > 0

    save("corpus.json", corpus)
    flush("initial")
    baseline = generate("baseline", target, cancel_count)["output_ids"]
    cancelled = []
    for cycle in range(cycles):
        flush(f"cycle-{cycle}")
        for prime in range(primes):
            generate(f"{cycle}-prime-{prime}", target)
        for index, ids in enumerate(pressure):
            generate(f"{cycle}-pressure-{index}", ids)

        kind = "abort" if cycle % 2 == 0 else "disconnect"
        rid = f"hicache-stress-{os.getpid()}-{cycle}"
        request = dict(payload(target, cancel_count), rid=rid, stream=True)
        frames, sent, abort_response = [], False, None
        with open_request("/generate", request) as response:
            for raw in response:
                if not raw.startswith(b"data:"):
                    continue
                data = raw[5:].strip()
                if data == b"[DONE]":
                    break
                frame = json.loads(data)
                frames.append(frame)
                save(f"cancel-{cycle}.json", {"kind": kind, "request": request,
                                             "frames": frames, "sent": sent})
                if "error" in frame:
                    raise AssertionError(frame)
                tokens = frame.get("output_ids", [])
                if tokens != baseline[:len(tokens)]:
                    raise AssertionError("cancelled output differs from cold greedy prefix")
                if tokens and not sent:
                    if frame.get("meta_info", {}).get("finish_reason") is not None:
                        raise AssertionError("request completed before cancellation")
                    if not host_hit(frame):
                        raise AssertionError("pressure did not produce a CPU-tier reload")
                    sent = True
                    if kind == "disconnect":
                        break
                    abort_response = api("/abort_request", {"rid": rid})
        if not sent:
            raise AssertionError("no live request to cancel")
        if kind == "abort":
            reason = frames[-1].get("meta_info", {}).get("finish_reason") or {}
            if reason.get("type") != "abort":
                raise AssertionError(("missing abort completion", reason))
        cancelled.append({"cycle": cycle, "kind": kind, "request": request,
                          "frames": frames, "abort_response": abort_response})
        save("cancellations.json", cancelled)

        # Reuse without flushing: request rows/state slots and pending cache
        # ownership must survive the previous cancellation.
        reuse = generate(f"{cycle}-reuse", target)
        if reuse["output_ids"] != baseline[:count]:
            raise AssertionError("post-cancel reuse changed tokens")
        for index, ids in enumerate(pressure):
            generate(f"{cycle}-repressure-{index}", ids)
        reload = generate(f"{cycle}-reload", target)
        if reload["output_ids"] != baseline[:count] or not host_hit(reload):
            raise AssertionError("post-cancel eviction/reload failed")
        print(f"PASS cycle {cycle}: {kind}, reuse and host reload", flush=True)
    flush("final")
    cold = generate("post-flush", target)
    if cold["output_ids"] != baseline[:count]:
        raise AssertionError("post-flush cold request changed tokens")
    save("complete.json", {"cycles": cycles, "requests": len(records),
                           "aborts": sum(c["kind"] == "abort" for c in cancelled),
                           "disconnects": sum(c["kind"] == "disconnect" for c in cancelled)})
    return 0


if __name__ == "__main__":
    sys.exit(main())
