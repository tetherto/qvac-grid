#!/usr/bin/env python3
"""qvac_grid_server flag handling for Qwen3_5 checkpoints (docs/RUNNING.md, "Qwen3.5" flag table).

  server_flags_test.py <qvac_grid_server> <model> <artifacts> <package dir> [port]

1. Every value the runtime does not implement is rejected at startup: a
   non-zero exit, before the weights load, with a message naming the flag.
   These startups skip the model-defaults catalog, whose values (a
   speculative algorithm, for one) would change what the flags mean.
2. One startup with every accepted flag spelled out explicitly: the server
   comes up, resolves the requested recurrent pool and the checkpoint's
   context length, serves
   --served-model-name, and answers a request.
3. For a package whose reference run overrides backends this GPU defaults to
   (serving.json upstream_defaults), one startup without those flags: they
   resolve to the recorded defaults.
"""

from __future__ import annotations

import json
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

# (extra arguments, text the error must contain)
REJECTED = [
    (["--page-size", "16"], "--page-size 16"),
    (["--kv-cache-dtype", "bf16"], "--kv-cache-dtype bf16"),
    (["--attention-backend", "trtllm_mha"], "--attention-backend trtllm_mha"),
    (["--linear-attn-backend", "cutedsl"], "--linear-attn-backend cutedsl"),
    (["--linear-attn-prefill-backend", "cutedsl"], "--linear-attn-prefill-backend cutedsl"),
    (["--mamba-ssm-dtype", "bfloat16"], "--mamba-ssm-dtype bfloat16"),
    # no_buffer rejects overlap scheduling; the shared resolver reports the
    # canonical radix-cache flag even for the scheduler alias.
    (["--mamba-scheduler-strategy", "no_buffer"],
     "no_buffer does not support overlap scheduling; pass --disable-overlap-schedule"),
    (["--mamba-track-interval", "100"], "--mamba-track-interval"),
    (["--fp4-gemm-backend", "flashinfer_trtllm"], "--fp4-gemm-backend flashinfer_trtllm"),
    (["--quantization", "fp8"], "--quantization fp8"),
    (["--sampling-backend", "ascend"], "--sampling-backend ascend"),
    (["--reasoning-parser", "deepseek-r1"], "--reasoning-parser deepseek-r1"),
    (["--tool-call-parser", "llama3"], "--tool-call-parser llama3"),
    (["--sampling-defaults", "custom"], "--sampling-defaults"),
    (["--chat-template", "chatml"], "--chat-template"),
    (["--enable-mixed-chunk"], "--enable-mixed-chunk"),
    (["--speculative-algorithm", "dspark", "--speculative-num-draft-tokens", "4"],
     "--speculative-algorithm dspark"),
    # A draft tree verifies at most its root plus topk + (steps - 1) * topk^2
    # candidates (7 here); more draft tokens would fail top-k mid-serving.
    (["--speculative-algorithm", "NEXTN", "--speculative-num-steps", "2",
      "--speculative-eagle-topk", "2", "--speculative-num-draft-tokens", "8"],
     "--speculative-num-draft-tokens 8"),
    (["--speculative-algorithm", "EAGLE", "--speculative-eagle-topk", "1"],
     "--speculative-num-steps"),
    (["--tp-size", "3"], "TP3"),
]

failures: list[str] = []


def fail(message: str) -> None:
    print("FAIL", message, flush=True)
    failures.append(message)


def main() -> int:
    server, model, artifacts, package = sys.argv[1:5]
    port = int(sys.argv[5]) if len(sys.argv) > 5 else 30187
    serving_path = Path(package) / "serving.json"
    serving = json.loads(serving_path.read_text()) if serving_path.exists() else {}
    # The server arguments of the package's reference run (for example the
    # memory fraction a 32 GB GPU needs); none for a package built on defaults.
    command = [server, "--model", model, "--artifacts", artifacts, "--port", str(port)]
    server_args = serving.get("server_args", [])

    def without(args: list[str], flags: set[str]) -> list[str]:
        # server_args are flag/value pairs; drop the pairs a case re-specifies
        # (the server rejects a flag given twice).
        kept, skip = [], False
        for i, arg in enumerate(args):
            if skip:
                skip = False
            elif arg in flags:
                skip = i + 1 < len(args) and not args[i + 1].startswith("--")
            else:
                kept.append(arg)
        return kept

    for extra, expected in REJECTED:
        args = (command + without(server_args, {a for a in extra if a.startswith("--")})
                + ["--disable-model-defaults"] + extra)
        started = time.monotonic()
        try:
            run = subprocess.run(args, capture_output=True, text=True, timeout=120)
        except subprocess.TimeoutExpired:
            fail(f"{' '.join(extra)}: still running after 120 s (not rejected at startup)")
            continue
        output = run.stdout + run.stderr
        seconds = time.monotonic() - started
        if run.returncode == 0:
            fail(f"{' '.join(extra)}: exited 0")
        elif expected not in output:
            fail(f"{' '.join(extra)}: error does not name it: {output.strip()[-200:]}")
        else:
            print(f"rejected {' '.join(extra):45} {seconds:5.1f}s", flush=True)

    # An explicit recurrent pool (by default it is sized from free memory); its
    # Triton kernels compile at run time. Small enough for a 32 GB GPU (the
    # SM120 package's auto-sized pool is 15 slots).
    slots = 16
    # The quantization flags only for a ModelOpt checkpoint (a BF16 one has
    # no quantization config and BF16 KV).
    config = json.loads((Path(model) / "config.json").read_text())
    quantized = ("quantization_config" in config
                 or (Path(model) / "hf_quant_config.json").exists())
    quantization = (["--kv-cache-dtype", "fp8_e4m3", "--fp4-gemm-backend", "flashinfer_cutlass",
                     "--quantization", "modelopt_mixed"] if quantized
                    else ["--kv-cache-dtype", "auto"])
    accepted = [
        *quantization, "--page-size", "1",
        "--attention-backend", "flashinfer", "--linear-attn-backend", "triton",
        "--linear-attn-prefill-backend", "triton",
        "--mamba-ssm-dtype", "float32", "--mamba-scheduler-strategy", "extra_buffer",
        "--mamba-track-interval", "256", "--mamba-full-memory-ratio", "0.9",
        "--max-mamba-cache-size", str(slots), "--sampling-backend", "flashinfer",
        "--reasoning-parser", "qwen3",
        "--tool-call-parser", "qwen3_coder", "--sampling-defaults", "model",
        "--served-model-name", "qwen3_5-flags-test", "--skip-server-warmup",
        "--cuda-graph-batch-sizes", "1,2",
        # Bound this startup/API test's KV pool and prefill capture workload;
        # the checkpoint context limit is still resolved and checked below.
        "--max-total-tokens", "8192", "--chunked-prefill-size", "1024",
        "--max-running-requests", "16",
        "--disable-custom-all-reduce", "--enforce-disable-flashinfer-allreduce-fusion",
    ]
    def start(args: list[str]) -> tuple[subprocess.Popen, list[str], bool]:
        # The server and its log up to "listening on"; False if it exited first.
        process = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   text=True)
        log: list[str] = []
        for line in process.stdout:
            log.append(line.rstrip())
            print("  server:", line.rstrip(), flush=True)
            if "listening on" in line:
                return process, log, True
        return process, log, False

    def stop(process: subprocess.Popen) -> None:
        process.send_signal(signal.SIGTERM)
        try:
            process.wait(timeout=60)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()

    process, log, listening = start(
        command + without(server_args, {a for a in accepted if a.startswith("--")}) + accepted)
    try:
        if not listening:
            fail(f"accepted flags: server exited with {process.wait()}")
            return 1
        resolved = next((l for l in log if "max_mamba_cache_size=" in l), "")
        if f"max_mamba_cache_size={slots}" not in resolved:
            fail(f"recurrent pool: want {slots} slots, log says {resolved!r}")
        buckets = next((l for l in log if "Qwen3.5 decode graph buckets:" in l), "")
        if buckets.strip() != "Qwen3.5 decode graph buckets: 1 2":
            fail(f"explicit decode graph buckets were not honored: {buckets!r}")
        url = f"http://127.0.0.1:{port}"
        models = json.loads(urllib.request.urlopen(url + "/v1/models", timeout=30).read())
        names = [m.get("id") for m in models.get("data", [])]
        if names != ["qwen3_5-flags-test"]:
            fail(f"--served-model-name: /v1/models lists {names}")
        # Without --context-length the server takes the checkpoint's context
        # length (max_position_embeddings here).
        config = json.loads((Path(model) / "config.json").read_text())
        want_context = config.get("text_config", config)["max_position_embeddings"]
        card = (models.get("data") or [{}])[0]
        if card.get("max_model_len") != want_context:
            fail(f"context length: /v1/models max_model_len={card.get('max_model_len')}, "
                 f"want {want_context}")
        request = urllib.request.Request(
            url + "/generate", method="POST", headers={"Content-Type": "application/json"},
            data=json.dumps({"text": "Hello", "sampling_params": {
                "temperature": 0, "max_new_tokens": 4}}).encode())
        answer = json.loads(urllib.request.urlopen(request, timeout=120).read())
        if not answer.get("output_ids") and not answer.get("text"):
            fail(f"/generate returned {answer}")
    finally:
        stop(process)

    # The backends the package's reference run overrides, left unset: they
    # resolve to this GPU's defaults recorded with the reference run.
    defaults = serving.get("upstream_defaults", {})
    if defaults:
        flags = {"--" + key.replace("_", "-") for key in defaults}
        process, log, listening = start(
            command + without(server_args, flags)
            + ["--disable-model-defaults", "--speculative-algorithm", "none",
               "--skip-server-warmup", "--disable-cuda-graph", "--disable-prefill-cuda-graph",
               "--max-total-tokens", "8192", "--chunked-prefill-size", "1024",
               "--max-running-requests", "4"])
        try:
            if not listening:
                fail(f"default backends: server exited with {process.wait()}")
            else:
                info = json.loads(urllib.request.urlopen(
                    f"http://127.0.0.1:{port}/server_info", timeout=30).read())
                gdn = next((l for l in log if l.startswith("GDN backends:")), "")
                for key, want in defaults.items():
                    # The GDN prefill backend is resolved per rank and logged.
                    got = (gdn.split("prefill=")[1].split()[0] if "prefill=" in gdn else None) \
                        if key == "linear_attn_prefill_backend" else info.get(key)
                    if got != want:
                        fail(f"--{key.replace('_', '-')} unset resolved to {got!r}, want {want!r}")
                    else:
                        print(f"unset --{key.replace('_', '-')} -> {got}", flush=True)
        finally:
            stop(process)

    if failures:
        print(f"{len(failures)} failure(s)")
        return 1
    print("component=qwen3_5_server_flags\nstatus=pass")
    return 0


if __name__ == "__main__":
    sys.exit(main())
