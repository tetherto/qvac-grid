#!/usr/bin/env python3
"""qbench.py PORT: decode/prefill throughput at concurrency 1 and 8 (greedy, ignore_eos)."""
import json, sys, time, urllib.request, concurrent.futures as cf
port = int(sys.argv[1])
prefill_observations = []
observations = []
def gen(i, n_in, n_out):
    body = {"input_ids": [100 + (i * 7 + j) % 5000 for j in range(n_in)],
            "sampling_params": {"temperature": 0, "max_new_tokens": n_out, "ignore_eos": True}}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/generate", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    t = time.time()
    with urllib.request.urlopen(req, timeout=1800) as r: response = json.load(r)
    elapsed = time.time() - t
    observations.append({"concurrency": conc, "i": i, "n_in": n_in, "n_out": n_out, "elapsed_s": elapsed, "meta_info": response.get("meta_info", {}), "output_ids": response.get("output_ids")})
    if n_in == 4096:
        prefill_observations.append({"elapsed_s": elapsed, "meta_info": response.get("meta_info", {}), "output_ids": response.get("output_ids")})
    return elapsed
out = {}
for conc in (1, 8):
    for rep in range(3):
        t = time.time()
        with cf.ThreadPoolExecutor(conc) as pool: list(pool.map(lambda i: gen(i + rep * 100, 512, 256), range(conc)))
        out.setdefault(f"c{conc}", []).append(round(conc * 256 / (time.time() - t), 1))
    t = time.time(); gen(999, 4096, 1); out["prefill_4096_s"] = round(time.time() - t, 3)
out["prefill_4096_observations"] = prefill_observations
out["observations"] = sorted(observations, key=lambda r: (r["concurrency"], r["n_in"], r["i"]))
print(json.dumps(out))
