#!/usr/bin/env python3
"""Triton and CuTe DSL runtime compile on a Qwen3_5 checkpoint.

  triton_runtime_compile_test.py <qvac_grid_server> <model> <artifacts> <package dir> [port]

The package ships no Triton cubins (manifest triton_runtime_compile): the
sidecar compiles each specialization on first use. The server is started
twice on one fresh cubin cache:

1. with the recurrent pool sized from free memory: every Triton kernel is
   compiled;
2. with --max-mamba-cache-size set 5 below the first run's pool (5 above
   when that pool has only 5 slots, so it never needs more memory than the
   GPU allowed): the kernels specialized on the pool's row count are
   compiled again for that row count, the rest come from the cache.

The package ships no CuTe DSL modules either: the first run builds the
Gemma RMSNorms (and every other CuTe DSL module its layers need) at start-up,
without QVAC_GRID_CUTE_DSL_RUNTIME, so NVIDIA's runtime comes from the
installed release; the second run loads them from the cache.

Both runs must log their compiles and answer the same greedy prompts with
the same token ids and logprobs: the pool size changes no arithmetic. The
prompts are sent one at a time, so every decode runs in the 1-request CUDA
graph under both pools (a batch padded to different graph sizes, which the
pools' different running-request caps can cause, legitimately differs in
its last bits). Reports
itself skipped when the sidecar cannot start (no Python with the pinned
Triton).
"""

from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

PROMPTS = [[(7919 * (i + 1) * (j + 3)) % 150000 + 1000 for j in range(40 + 37 * i)]
           for i in range(3)]


def serve(command: list[str], port: int,
          env: dict | None = None) -> tuple[list[dict] | None, list[str]]:
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               text=True, env=env)
    log: list[str] = []
    try:
        for line in process.stdout:
            log.append(line.rstrip())
            if "listening on" in line:
                break
        else:
            process.wait()
            return None, log
        answers = []
        for prompt in PROMPTS:
            request = urllib.request.Request(
                f"http://127.0.0.1:{port}/generate", method="POST",
                headers={"Content-Type": "application/json"},
                data=json.dumps({"input_ids": prompt, "return_logprob": True,
                                 "top_logprobs_num": 2,
                                 "sampling_params": {"temperature": 0,
                                                     "max_new_tokens": 48}}).encode())
            answers.append(json.loads(urllib.request.urlopen(request, timeout=1800).read()))
        # The rest of the log (runtime compiles happen during start-up and the batch).
        return [{"ids": a.get("output_ids"), "logprobs": a["meta_info"]["output_token_logprobs"],
                 "top": a["meta_info"]["output_top_logprobs"]} for a in answers], log
    finally:
        process.send_signal(signal.SIGTERM)
        try:
            rest, _ = process.communicate(timeout=60)
            log += (rest or "").splitlines()
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def main() -> int:
    server, model, artifacts, package = sys.argv[1:5]
    port = int(sys.argv[5]) if len(sys.argv) > 5 else 30188
    serving = json.loads((Path(package) / "serving.json").read_text())
    base = [server, "--model", model, "--artifacts", artifacts, "--port", str(port),
            "--skip-server-warmup", *serving.get("server_args", [])]
    failures, runs = [], []
    with tempfile.TemporaryDirectory() as cache:
        second_pool = None
        for run in range(2):
            extra = [] if run == 0 else ["--max-mamba-cache-size", str(second_pool)]
            env = dict(os.environ)
            if not extra:
                env.pop("QVAC_GRID_CUTE_DSL_RUNTIME", None)
            answers, log = serve(base + ["--triton-compile-cache-dir", cache] + extra, port, env)
            text = "\n".join(log)
            if answers is None:
                if "Triton compile sidecar" in text and ("failed to start" in text or
                                                         "cannot start" in text):
                    print(f"QVAC_GRID_TEST_SKIPPED: the Triton compile sidecar cannot start:\n"
                          f"{text[-800:]}")
                    return 0
                print(text[-2000:])
                print(f"FAIL server did not start with {extra}")
                return 1
            compiled = [l for l in log if l.startswith("Triton runtime compile:")
                        and "(cached)" not in l]
            pool = next((l for l in log if "max_mamba_cache_size=" in l), "")
            print(f"{extra or 'auto-sized pool'}: {pool.strip()} | {len(compiled)} compiled")
            cute = [l for l in log if l.startswith("CuTe DSL runtime compile:")]
            cute_built = [l for l in cute if "(cached)" not in l]
            print(f"  CuTe DSL modules: {len(cute_built)} built, {len(cute) - len(cute_built)} cached")
            # A module several layers or models resolve (the NEXTN draft's
            # norms are the target's) is built once, then found in the cache.
            built_names: set[str] = set()
            cached_before_built = []
            for line in cute:
                name = line.split(":", 1)[1].split("->", 1)[0].strip()
                if "(cached)" not in line:
                    built_names.add(name)
                elif name not in built_names:
                    cached_before_built.append(name)
            if not compiled:
                failures.append(f"{extra or 'auto-sized pool'}: nothing was compiled")
            if not cute:
                failures.append(f"{extra or 'auto-sized pool'}: no CuTe DSL module was resolved")
            elif not extra and cached_before_built:
                failures.append("fresh cache: CuTe DSL module(s) reported cached before this run "
                                f"built them: {sorted(set(cached_before_built))}")
            elif extra and cute_built:
                failures.append("second run rebuilt a CuTe DSL module instead of using the cache")
            if run == 0:
                match = re.search(r"max_mamba_cache_size=(\d+)", pool)
                if not match:
                    print(text[-2000:])
                    print("FAIL the auto-sized pool was not reported")
                    return 1
                auto_pool = int(match.group(1))
                second_pool = auto_pool - 5 if auto_pool > 5 else auto_pool + 5
            elif f"max_mamba_cache_size={second_pool}" not in pool:
                failures.append(f"--max-mamba-cache-size {second_pool} was not applied")
            runs.append(answers)
    for row, (want, got) in enumerate(zip(*runs)):
        for field in ("ids", "logprobs", "top"):
            if want[field] != got[field]:
                failures.append(f"row {row}: {field} differ between the two pools")
    for failure in failures:
        print("FAIL", failure)
    if failures:
        return 1
    print("greedy outputs and logprobs identical across pool sizes")
    print("component=qwen3_5_triton_runtime_compile\nstatus=pass")
    return 0


if __name__ == "__main__":
    sys.exit(main())
