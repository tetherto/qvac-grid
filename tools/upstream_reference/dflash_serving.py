#!/usr/bin/env python3
"""DFLASH serving cells for SGLang vs QVAC Grid comparisons. Development tool only.

  dflash_serving.py freeze --tokenizer <model> --out prompts.json   (reference venv)
  dflash_serving.py serve --side upstream|native --out DIR --port P --gpus 2
      --prompts prompts.json [--upstream-venv V | --server BIN --artifacts DIR]
      --model M -- <identical explicit server flags>

Both sides receive the same frozen prompt IDs, greedy sampling and cells:
prose/code/random at C1 (sequential) and C8 (eight concurrent streams),
ordered C8 (one batched request) for token parity, and a 4K-token prefill.
Records output IDs, spec_* acceptance counters, TTFT/ITL/E2E, tok/s and
per-GPU peak process memory.

  ... serve ... --ties NAME=REF/result.json:CAND/result.json ... -- <flags>

replaces the cells with a near-tie check on the launched server: at each
parity row's first REF/CAND divergence, the shared prefix is scored (one
greedy token, top-5 logprobs) and both tokens' logprobs are recorded.

  ... serve ... --logprobs ... -- <flags>

replaces the cells with greedy C1 and ordered-C8 parity rows that request
return_logprob with top-5, recording output IDs and output (top) logprobs.
"""
import argparse
import concurrent.futures
import json
import os
import random
import statistics
import sys
import threading
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROSE = [
    "Explain why the sky appears blue in three sentences.",
    "Summarize the water cycle in a short paragraph.",
    "Write a short story about a cat finding a lost key.",
    "Describe the history of the printing press.",
    "Explain how vaccines train the immune system.",
    "Write a letter to a friend describing a trip to the mountains.",
    "Describe the difference between weather and climate.",
    "Explain the causes of the French Revolution.",
]
CODE = [
    "Write a Python function that checks whether a string is a palindrome.",
    "Implement binary search in C++ with comments.",
    "Write a JavaScript function that debounces another function.",
    "Write a SQL query that returns the top five customers by total order value.",
    "Implement a thread-safe queue in Rust.",
    "Write a Python class implementing an LRU cache.",
    "Write a bash script that finds the ten largest files in a directory tree.",
    "Implement merge sort in Go.",
]
SPEC_KEYS = ("spec_verify_ct", "spec_accept_length", "spec_accept_rate",
             "spec_num_correct_drafts", "spec_num_proposed_drafts", "completion_tokens")


def freeze(args):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)
    chat = lambda text: tok.encode(tok.apply_chat_template(
        [{"role": "user", "content": text}], add_generation_prompt=True, tokenize=False),
        add_special_tokens=False)
    rng = random.Random(1234)
    corpus = tok.encode(" ".join(PROSE + CODE) * 200)
    out = {"prose": [chat(t) for t in PROSE], "code": [chat(t) for t in CODE],
           "random": [[rng.randrange(1000, 150000) for _ in range(256)] for _ in range(8)],
           "prefill4k": [corpus[i * 97:i * 97 + 4096] for i in range(3)]}
    Path(args.out).write_text(json.dumps(out) + "\n")


def post(url, payload, stream=False):
    req = urllib.request.Request(url + "/generate", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=1800)


def params(tokens):
    return {"temperature": 0.0, "max_new_tokens": tokens, "ignore_eos": True}


def meta(row):
    info = row.get("meta_info", {})
    return {k: info[k] for k in SPEC_KEYS if k in info}


def generate(url, ids, tokens):
    with post(url, {"input_ids": ids, "sampling_params": params(tokens)}) as r:
        result = json.load(r)
    rows = result if isinstance(result, list) else [result]
    for row in rows:
        if len(row.get("output_ids") or []) != tokens:
            raise ValueError("incomplete generation")
    return [dict(output_ids=row["output_ids"], **meta(row)) for row in rows]


def stream(url, ids, tokens):
    start = time.perf_counter()
    first = last = None
    final = None
    with post(url, {"input_ids": ids, "sampling_params": params(tokens), "stream": True}) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            row = json.loads(body)
            now = time.perf_counter()
            done = row.get("meta_info", {}).get("completion_tokens", 0)
            if done >= 1 and first is None:
                first = now
            last = now
            final = row
    m = meta(final)
    n = m.get("completion_tokens", 0)
    if n != tokens:
        raise ValueError(f"stream produced {n} of {tokens} tokens")
    return dict(ttft=first - start, e2e=last - start,
                itl=(last - first) / (n - 1) if n > 1 else 0.0, **m)


def quantiles(values):
    v = sorted(values)
    pick = lambda q: v[min(len(v) - 1, int(q * len(v)))]
    return dict(mean=statistics.fmean(v), p50=pick(.5), p90=pick(.9), p99=pick(.99))


def acceptance(rows):
    verify = sum(r.get("spec_verify_ct", 0) for r in rows)
    tokens = sum(r.get("completion_tokens", 0) for r in rows)
    return tokens / verify if verify else None


def perf_cell(url, prompts, concurrency, tokens, repeats):
    runs = []
    for _ in range(repeats):
        start = time.perf_counter()
        if concurrency == 1:
            rows = [stream(url, ids, tokens) for ids in prompts]
        else:
            with concurrent.futures.ThreadPoolExecutor(concurrency) as pool:
                rows = list(pool.map(lambda ids: stream(url, ids, tokens), prompts))
        wall = time.perf_counter() - start
        runs.append(dict(wall=wall, rows=rows,
                         tokens_per_second=sum(r["completion_tokens"] for r in rows) / wall))
    rows = [r for run in runs for r in run["rows"]]
    return dict(runs=runs,
                output_tokens_per_second=statistics.median(r["tokens_per_second"] for r in runs),
                ttft=quantiles([r["ttft"] for r in rows]), itl=quantiles([r["itl"] for r in rows]),
                e2e=quantiles([r["e2e"] for r in rows]), accept_length=acceptance(rows))


def cells(url, prompts, args):
    out = {"parity": {}, "perf": {}}
    generate(url, prompts["prose"][0], 16)
    generate(url, prompts["prose"], 16)
    for wl in ("prose", "code", "random"):
        c1 = [generate(url, ids, args.parity_tokens)[0] for ids in prompts[wl]]
        c8 = generate(url, prompts[wl], args.parity_tokens)
        out["parity"][wl] = {"C1": c1, "C8_ordered": c8,
                             "accept_length": {"C1": acceptance(c1), "C8_ordered": acceptance(c8)}}
    for wl in ("prose", "code", "random"):
        for c in (1, 8):
            out["perf"][f"{wl}-C{c}"] = perf_cell(url, prompts[wl], c, args.perf_tokens, args.repeats)
    out["perf"]["prefill4k-C1"] = perf_cell(url, prompts["prefill4k"], 1, 16, 1)
    return out


def logprob_cells(url, prompts, tokens):
    def rows(ids):
        payload = {"input_ids": ids, "return_logprob": True, "top_logprobs_num": 5,
                   "sampling_params": params(tokens)}
        with post(url, payload) as r:
            result = json.load(r)
        out = []
        for row in result if isinstance(result, list) else [result]:
            info = row["meta_info"]
            out.append(dict(output_ids=row["output_ids"],
                            logprobs=[t[:2] for t in info["output_token_logprobs"]],
                            top=[[t[:2] for t in step] for step in info["output_top_logprobs"]],
                            **meta(row)))
        return out
    return {wl: {"C1": [rows(ids)[0] for ids in prompts[wl]], "C8_ordered": rows(prompts[wl])}
            for wl in ("prose", "code", "random")}


def first_divergence(a, b):
    return next((j for j, (x, y) in enumerate(zip(a, b)) if x != y), None)


def ties(url, prompts, pairs):
    out = {}
    for spec in pairs:
        name, files = spec.split("=", 1)
        ref, cand = (json.loads(Path(p).read_text()) for p in files.split(":", 1))
        rows = []
        for wl, cells_ in ref["parity"].items():
            for cell in ("C1", "C8_ordered"):
                for i, (r, c) in enumerate(zip(cells_[cell], cand["parity"][wl][cell])):
                    a, b = r["output_ids"], c["output_ids"]
                    k = first_divergence(a, b)
                    if k is None:
                        continue
                    payload = {"input_ids": prompts[wl][i] + a[:k], "return_logprob": True,
                               "top_logprobs_num": 5, "sampling_params": params(1)}
                    with post(url, payload) as resp:
                        row = json.load(resp)
                    top = [t[:2] for t in row["meta_info"]["output_top_logprobs"][0]]
                    lp = {int(t[1]): float(t[0]) for t in top}
                    rows.append(dict(workload=wl, cell=cell, row=i, index=k, ref=a[k], cand=b[k],
                                     scored=row["output_ids"][0], ref_logprob=lp.get(a[k]),
                                     cand_logprob=lp.get(b[k]), top=top))
        gaps = [abs(r["ref_logprob"] - r["cand_logprob"]) for r in rows
                if r["ref_logprob"] is not None and r["cand_logprob"] is not None]
        out[name] = dict(divergent=len(rows), both_in_top5=len(gaps),
                         max_gap=max(gaps, default=None), rows=rows)
    return out


class Memory:
    """Per-GPU peaks of device-used and compute-process MiB, sampled each second."""

    def __init__(self, gpus):
        self.gpus = {str(g) for g in gpus}
        self.device = {g: 0 for g in self.gpus}
        self.process = {g: 0 for g in self.gpus}
        # A GPU lease may hide other GPUs and renumber nvidia-smi indexes;
        # when CUDA_VISIBLE_DEVICES names UUIDs, match those instead.
        visible = [v.strip() for v in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if v.strip()]
        self.by_uuid = ({u: str(g) for u, g in zip(visible, gpus)}
                        if len(visible) == len(gpus) and all(v.startswith("GPU-") for v in visible)
                        else None)
        self.errors = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *_):
        self._stop.set()
        self._thread.join()

    def _query(self, *args):
        import subprocess
        return subprocess.check_output(["nvidia-smi", *args, "--format=csv,noheader,nounits"],
                                       text=True, timeout=10)

    def _run(self):
        while not self._stop.is_set():
            try:
                uuids = {}
                for row in self._query("--query-gpu=index,uuid,memory.used").splitlines():
                    index, uuid, used = (x.strip() for x in row.split(","))
                    if self.by_uuid is not None:
                        index = self.by_uuid.get(uuid)
                    if index in self.gpus:
                        uuids[uuid] = index
                        self.device[index] = max(self.device[index], int(used))
                apps = {g: 0 for g in self.gpus}
                for row in self._query("--query-compute-apps=pid,gpu_uuid,used_gpu_memory").splitlines():
                    _, uuid, used = (x.strip() for x in row.split(","))
                    if uuid in uuids:
                        apps[uuids[uuid]] += int(used)
                for g, used in apps.items():
                    self.process[g] = max(self.process[g], used)
            except Exception:
                self.errors += 1
            self._stop.wait(1.0)


def serve(args, extra):
    sys.path.insert(0, str(HERE))
    import traffic_parity as traffic
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    prompts = json.loads(Path(args.prompts).read_text())
    gpus = [int(g) for g in args.gpus.split(",")]
    url = f"http://127.0.0.1:{args.port}"
    if args.side == "upstream":
        argv = [str(HERE / "serve_upstream.sh"), args.upstream_venv, args.model, str(args.port),
                str(out / "upstream"), *extra]
    else:
        argv = [args.server, "--model", args.model, "--artifacts", args.artifacts,
                "--host", "127.0.0.1", "--port", str(args.port), *extra]
    (out / "command.json").write_text(json.dumps({"argv": argv}, indent=1) + "\n")
    if traffic.healthy(url):
        raise RuntimeError("port already occupied")
    result = {"side": args.side, "argv": argv}
    with Memory(gpus) as memory:
        server = traffic.start(argv, out / "server.log")
        try:
            traffic.wait_healthy(server, url, out / "server.log", args.startup_timeout)
            result["server_info"] = traffic.get_json(url + "/server_info")
            if args.ties:
                result["ties"] = ties(url, prompts, args.ties)
            elif args.logprobs:
                result["logprobs"] = logprob_cells(url, prompts, args.parity_tokens)
            else:
                result.update(cells(url, prompts, args))
        finally:
            traffic.stop(server)
    result["peak_mib"] = memory.process
    result["peak_device_mib"] = memory.device
    result["memory_sample_errors"] = memory.errors
    (out / "result.json").write_text(json.dumps(result) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("freeze")
    f.add_argument("--tokenizer", required=True)
    f.add_argument("--out", required=True)
    s = sub.add_parser("serve")
    s.add_argument("--side", choices=("upstream", "native"), required=True)
    for flag in ("out", "port", "gpus", "prompts", "model"):
        s.add_argument("--" + flag, required=True)
    s.add_argument("--upstream-venv")
    s.add_argument("--server")
    s.add_argument("--artifacts")
    s.add_argument("--startup-timeout", type=float, default=3600)
    s.add_argument("--parity-tokens", type=int, default=128)
    s.add_argument("--perf-tokens", type=int, default=256)
    s.add_argument("--repeats", type=int, default=2)
    s.add_argument("--ties", nargs="+", default=[], metavar="NAME=REF:CAND")
    s.add_argument("--logprobs", action="store_true")
    argv = sys.argv[1:]
    extra = []
    if "--" in argv:
        i = argv.index("--")
        argv, extra = argv[:i], argv[i + 1:]
    args = p.parse_args(argv)
    if args.cmd == "freeze":
        freeze(args)
    else:
        serve(args, extra)


if __name__ == "__main__":
    main()
