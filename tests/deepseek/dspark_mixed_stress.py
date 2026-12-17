#!/usr/bin/env python3
"""Unflushed, staggered C8 requests exercise mixed-prefill compressor stores."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request


def request(url, path, body=None):
    data = None if body is None else json.dumps(body).encode()
    return urllib.request.urlopen(urllib.request.Request(
        url + path, data, {"Content-Type": "application/json"}), timeout=3600)


def launch(args, root, index, ids):
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    command = [args.server, "--model", args.model, "--artifacts", args.artifacts,
               "--host", "127.0.0.1", "--port", str(port), "--tp-size", "4",
               "--context-length", "16384", "--max-total-tokens", "262144",
               "--max-running-requests", "16", "--max-prefill-tokens", "16384",
               "--chunked-prefill-size", "8192", "--mem-fraction-static", "0.75",
               "--cache-policy", "none", "--cuda-graph-batch-sizes", "1,2,4,8",
               "--random-seed", "1234",
               "--prefill-decode-interval", "0", *args.server_arg]
    if args.mode == "dspark":
        command += ["--speculative-algorithm", "dspark",
                    "--speculative-num-draft-tokens", "6"]
    scratch = root / str(index)
    scratch.mkdir()
    env = dict(os.environ, TMPDIR=str(scratch), CUDA_DISABLE_PTX_JIT="1")
    if args.consensus_replay:
        env["SGLANG_ENABLE_RANK_CONSENSUS_CHECKER"] = "1"
    (scratch / "command.json").write_text(json.dumps(command, indent=2))
    with (scratch / "server.log").open("w") as log:
        process = subprocess.Popen(command, env=env, stdout=log,
                                   stderr=subprocess.STDOUT, start_new_session=True)
    try:
        deadline = time.monotonic() + 1800
        while True:
            if process.poll() is not None:
                raise RuntimeError(f"server exited during startup: {process.returncode}")
            try:
                with request(url, "/health"):
                    break
            except OSError:
                if time.monotonic() >= deadline:
                    raise TimeoutError("server startup")
                time.sleep(1)

        if args.consensus_replay:
            replay_env = dict(env, QVAC_GRID_TEST_DEEPSEEK_GRAPH_URL=url,
                              QVAC_GRID_TEST_PACKED_EXTEND_OUT=str(scratch / "consensus"))
            with (scratch / "consensus.log").open("w") as replay_log:
                subprocess.run([sys.executable, str(Path(__file__).with_name(
                    "deepseek_packed_extend_http_test.py"))], env=replay_env,
                    stdout=replay_log, stderr=subprocess.STDOUT, check=True)

        if args.lifecycle:
            # Exercise both phase owners, uncaptured sizes, row reuse and
            # packed prefill before the unflushed crash-stress campaign.
            lifecycle_env = dict(env, QVAC_GRID_TEST_DEEPSEEK_GRAPH_URL=url)
            with (scratch / "lifecycle.log").open("w") as lifecycle_log:
                subprocess.run([sys.executable, str(Path(__file__).with_name(
                    "deepseek_decode_graph_http_test.py"))], env=lifecycle_env,
                    stdout=lifecycle_log, stderr=subprocess.STDOUT, check=True)
            (scratch / "lifecycle-PASS").write_text("greedy/sampled/eager/rebind\n")

        if args.grammar_logprobs:
            # compute_spec_logprobs clamps to finfo.min: a grammar-masked
            # top-k entry is -FLT_MAX, never -inf (which aborts the request).
            body = dict(input_ids=ids, return_logprob=True, top_logprobs_num=3,
                        sampling_params=dict(temperature=0, max_new_tokens=8,
                                             ebnf='root ::= "yes" | "no"'))
            with request(url, "/generate", body) as response:
                meta = json.load(response)["meta_info"]
            values = [entry[0] for step in meta["output_top_logprobs"] for entry in step]
            if not values or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in values):
                raise AssertionError(meta["output_top_logprobs"])
            (scratch / "grammar-logprobs-PASS").write_text(json.dumps(values) + "\n")

        def generate(row):
            time.sleep(0 if row < 4 else 0.01)
            body = dict(input_ids=ids, sampling_params=dict(
                temperature=0, max_new_tokens=256, ignore_eos=True))
            with request(url, "/generate", body) as response:
                result = json.load(response)
            if len(result["output_ids"]) != 256:
                raise AssertionError(result)

        # No cache flush: request-slot and allocator reuse triggered the crash.
        for step in range(args.rounds):
            with ThreadPoolExecutor(8) as pool:
                list(pool.map(generate, range(8)))
            print(f"launch={index} round={step + 1}", flush=True)
        with request(url, "/health"):
            pass
        if process.poll() is not None:
            raise RuntimeError(f"server exited after requests: {process.returncode}")
        (scratch / "PASS").write_text(f"{args.rounds} rounds\n")
    finally:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=10)
        # Sidecars create their own process groups; only remove this launch's
        # descendants, identified by its unique scratch environment.
        if Path("/proc").is_dir():
            marker = ("TMPDIR=" + str(scratch)).encode()
            for path in Path("/proc").iterdir():
                if path.name.isdigit():
                    try:
                        if marker in (path / "environ").read_bytes().split(b"\0"):
                            os.kill(int(path.name), signal.SIGKILL)
                    except OSError:
                        pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("server")
    parser.add_argument("model")
    parser.add_argument("artifacts")
    parser.add_argument("--lifecycle", action="store_true")
    parser.add_argument("--mode", choices=("ordinary", "dspark"), default="dspark")
    parser.add_argument("--consensus-replay", action="store_true",
                        help="replay run571's exact batched logprob/fast requests before stress")
    parser.add_argument("--grammar-logprobs", action="store_true",
                        help="check finite top logprobs of a grammar request first")
    parser.add_argument("--corpus", type=Path)
    parser.add_argument("--rounds", type=int, default=100)
    parser.add_argument("--launches", type=int, default=1)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--server-arg", action="append", default=[])
    args = parser.parse_args()
    if min(args.rounds, args.launches) < 1:
        parser.error("rounds and launches must be positive")
    vocab = json.loads((Path(args.model) / "config.json").read_text())["vocab_size"]
    ids = json.loads(args.corpus.read_text())[:512] if args.corpus else [
        1 + i % (vocab - 1) for i in range(512)]
    if len(ids) != 512 or any(type(i) is not int or not 0 <= i < vocab for i in ids):
        parser.error("corpus must supply at least 512 valid token IDs")
    root = args.out or Path(tempfile.mkdtemp(prefix="dspark-stress-"))
    root.mkdir(parents=True, exist_ok=True)
    root = root.resolve()
    (root / "input_ids.json").write_text(json.dumps(ids))
    (root / "binary.sha256").write_text(
        hashlib.sha256(Path(args.server).read_bytes()).hexdigest() + "\n")
    print(f"evidence={root}", flush=True)
    for index in range(args.launches):
        launch(args, root, index, ids)
    print(f"PASS {args.launches} launches, {args.rounds} C8 rounds each", flush=True)


if __name__ == "__main__":
    main()
