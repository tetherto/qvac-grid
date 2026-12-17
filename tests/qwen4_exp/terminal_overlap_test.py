#!/usr/bin/env python3
"""Length-finishing rows skip extra decode; unpredictable finishes drain safely.

Uses normal text, both streaming and non-streaming requests, lengths including
one token, and more concurrent requests than resident slots. Diagnostic epoch
ordering checks the scheduling boundary without a flaky wall-clock threshold.
Run with plain decode, or the selected speculative mode, through CTest.
Package serving arguments let the same regression cover other model families.
"""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import tempfile
import time
import urllib.request


PROMPTS = (
    "Explain why the sky looks blue during the day.",
    "Describe how to make a cup of tea, step by step.",
    "What is a prime number? Give three examples.",
)


def request(url, path, body=None):
    data = None if body is None else json.dumps(body).encode()
    return urllib.request.urlopen(urllib.request.Request(
        url + path, data, {"Content-Type": "application/json"}), timeout=180)


def generate(url, text, budget, stream):
    body = dict(text=text, stream=stream, sampling_params=dict(
        temperature=0, max_new_tokens=budget, ignore_eos=True))
    ids, finishes, done = [], 0, 0
    with request(url, "/generate", body) as response:
        if not stream:
            row = json.load(response)
            ids = row["output_ids"]
            finishes = int(row["meta_info"].get("finish_reason") is not None)
        else:
            for line in response:
                if not line.startswith(b"data:"):
                    continue
                payload = line[5:].strip()
                if payload == b"[DONE]":
                    done += 1
                    continue
                row = json.loads(payload)
                current = row["output_ids"]
                assert current[:len(ids)] == ids, "stream rewrote generated tokens"
                ids = current
                finishes += int(row["meta_info"].get("finish_reason") is not None)
    assert len(ids) == budget, (len(ids), budget)
    assert finishes == 1, f"expected one terminal result, got {finishes}"
    assert not stream or done == 1, f"expected one DONE, got {done}"
    return ids


def flush(url):
    # Wait for idle: receipt of terminal output need not mean the discarded
    # GPU step has drained. A successful flush also checks resource cleanup.
    with request(url, "/flush_cache?timeout=30") as response:
        assert response.status == 200
        response.read()


def check_trace(log, mode):
    kind = "decode" if mode == "plain" else "speculative"
    events = re.findall(r"terminal_overlap_(deferred|drained) " + kind +
                        r" epoch=(\d+)", log)
    deferred = Counter(int(epoch) for action, epoch in events if action == "deferred")
    drained = Counter(int(epoch) - 1 for action, epoch in events if action == "drained")
    filtered = re.findall(r"overlap_length_filtered " + kind + r" rows=(\d+) epoch=\d+", log)
    assert filtered or deferred, f"no terminal overlap exercised for {mode}"
    if mode == "plain":
        assert filtered, "plain decode must skip predictable length finishes"
        assert not deferred, "fixed-length plain decode launched a redundant terminal step"
    # Speculation can accept several tokens: a finish with >1 remaining token
    # is not predictable before verify and may still have a discarded step.
    assert deferred == drained, f"overlap not drained in next epoch: {events}"
    print(f"PASS {mode}: {sum(map(int, filtered))} rows skipped; "
          f"{sum(deferred.values())} unpredictable terminal overlaps drained")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("server")
    parser.add_argument("model")
    parser.add_argument("artifacts")
    parser.add_argument("mode", choices=("plain", "mtp"))
    parser.add_argument("--package", type=Path)
    parser.add_argument("--ep-size", type=int, default=1)
    parser.add_argument("--server-arg", action="append", default=[])
    args = parser.parse_args()
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    command = [args.server, "--model", args.model, "--artifacts", args.artifacts,
               "--host", "127.0.0.1", "--port", str(port), "--tp-size", "2", "--ep-size", str(args.ep_size),
               "--context-length", "8192", "--max-total-tokens", "8256",
               "--max-running-requests", "8", "--max-mamba-cache-size",
               # Qwen4Exp MTP with prefill graphs: prefill capture leaves too
               # little memory for 40 slots; 22 (qvac_grid_qwen_mtp_serving)
               # still leaves fewer resident slots than the 12 concurrent
               # requests.
               "22" if args.mode == "mtp" and not args.package else "40",
               "--mem-fraction-static", "0.9",
               "--random-seed", "1234",
               "--cuda-graph-batch-sizes", "1,2,3,4,5,6,7,8"]
    if args.package:
        command += json.loads((args.package / "serving.json").read_text())["server_args"]
    command += args.server_arg
    if args.mode == "mtp":
        command += ["--speculative-algorithm", "NEXTN",
                    "--speculative-num-steps", "3", "--speculative-eagle-topk", "1",
                    "--speculative-num-draft-tokens", "4"]
    else:
        # A model/GPU catalog may enable NEXTN. This case must exercise the
        # ordinary decode owner/result path, independent of that catalog.
        command += ["--disable-model-defaults", "--speculative-algorithm", "none"]
    with tempfile.TemporaryDirectory(prefix="qt-") as scratch:
        log_path = Path(scratch) / "server.log"
        env = dict(os.environ, TMPDIR=scratch, CUDA_DISABLE_PTX_JIT="1",
                   QVAC_GRID_DECODE_TRACE="1",
                   QVAC_GRID_SPECULATIVE_TRACE="1")
        # The retired variable must have no effect on flag-driven serving.
        env["QVAC_GRID_SPECULATIVE_NUM_DRAFT_TOKENS"] = (
            "0" if args.mode == "mtp" else "3")
        with log_path.open("w") as log:
            process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                       env=env, start_new_session=True)
        try:
            deadline = time.monotonic() + 1200
            while True:
                assert process.poll() is None, "server exited during startup"
                try:
                    with request(url, "/health"):
                        break
                except OSError:
                    if time.monotonic() > deadline:
                        raise TimeoutError("server startup")
                    time.sleep(1)
            for budget in (1, 2, 17, 64):
                flush(url)
                first = generate(url, PROMPTS[0], budget, True)
                flush(url)
                assert generate(url, PROMPTS[0], budget, False) == first
            # Immediate reuse, without an idle flush between requests.
            for _ in range(3):
                for text in PROMPTS:
                    generate(url, text, 32, True)
            # A waiting queue, varying terminal lengths, and partial batches.
            def concurrent(index):
                return generate(url, PROMPTS[index % len(PROMPTS)],
                                (1, 17, 32, 64)[index % 4], index % 2 == 0)
            with ThreadPoolExecutor(12) as pool:
                list(pool.map(concurrent, range(12)))
            flush(url)
            assert process.poll() is None, "server died after draining"
            check_trace(log_path.read_text(), args.mode)
        except Exception:
            print(log_path.read_text()[-16000:])
            raise
        finally:
            try:
                os.killpg(process.pid, signal.SIGTERM)
                process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=10)
            except ProcessLookupError:
                pass
            # Compile sidecars have their own process groups. Limit cleanup
            # to this test's unique environment marker, including on startup
            # failure, so they cannot contaminate later performance runs.
            if Path('/proc').is_dir():
                marker = ('TMPDIR=' + scratch).encode()
                for path in Path('/proc').iterdir():
                    if path.name.isdigit():
                        try:
                            if marker in (path/'environ').read_bytes().split(b'\0'):
                                os.kill(int(path.name), signal.SIGKILL)
                        except OSError:
                            pass


if __name__ == "__main__":
    main()
