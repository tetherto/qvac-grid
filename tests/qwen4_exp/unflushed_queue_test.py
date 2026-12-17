"""Retain terminal KV while yielding ready results with queued, cache-hit rows.

Shared scheduler regression: the serving flags come from CTest, so it runs
ordinary decode (Qwen3.5) and pending speculative steps (Qwen4Exp MTP). Each
run must return ready results with a queued prefill at least once: through
the ready-output yield, or after the extend that epoch launched.
"""
import argparse
import concurrent.futures
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.request


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("server")
    parser.add_argument("model")
    parser.add_argument("artifacts")
    parser.add_argument("--tag", default="plain")
    parser.add_argument("--server-arg", action="append", default=[])
    args = parser.parse_args()
    if not Path(args.model).is_dir() or not Path(args.artifacts).is_dir():
        print("QVAC_GRID_TEST_SKIPPED: missing checkpoint or artifacts")
        return
    root = Path(os.environ.get("QVAC_GRID_TEST_OUTPUT_ROOT", os.getcwd()))
    root.mkdir(parents=True, exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix=f"unflushed-queue-{args.tag}-", dir=root))
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    command = [args.server, "--model", args.model, "--artifacts", args.artifacts,
               "--host", "127.0.0.1", "--port", str(port),
               "--max-running-requests", "8", *args.server_arg]
    # The traces only print; they report the ready-output yield path.
    env = dict(os.environ, TMPDIR=str(output), CUDA_DISABLE_PTX_JIT="1",
               QVAC_GRID_DECODE_TRACE="1", QVAC_GRID_SPECULATIVE_TRACE="1")
    # Flags, not a stale internal transport variable, select speculation.
    (output / "command.json").write_text(json.dumps(command) + "\n")
    with (output / "server.log").open("w") as log:
        process = subprocess.Popen(command, env=env, stdout=log,
                                   stderr=subprocess.STDOUT, start_new_session=True)
    results_lock = threading.Lock()

    def generate(index, input_length, output_length):
        body = {"input_ids": [100 + (index * 7 + j) % 5000
                              for j in range(input_length)],
                "sampling_params": {"temperature": 0, "ignore_eos": True,
                                    "max_new_tokens": output_length}}
        request = urllib.request.Request(url + "/generate", json.dumps(body).encode(),
                                         {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=300) as response:
                result = json.load(response)
        except urllib.error.HTTPError as error:
            raise RuntimeError(f"generate HTTP {error.code}: {error.read().decode()}") from error
        with results_lock, (output / "responses.jsonl").open("a") as records:
            records.write(json.dumps({"cycle": cycle, "index": index,
                                      "input_length": input_length,
                                      "output_length": output_length,
                                      "response": result}) + "\n")
        assert len(result["output_ids"]) == output_length, result
        return result

    try:
        deadline = time.monotonic() + 1200
        while True:
            assert process.poll() is None, "server exited during startup"
            try:
                with urllib.request.urlopen(url + "/health", timeout=5):
                    break
            except OSError:
                if time.monotonic() >= deadline:
                    raise TimeoutError("server startup")
                time.sleep(1)
        # No flush between cycles: cached checkpoints change admission capacity
        # until a terminal decode yields to the waiting queue. The old runtime
        # applied that row's release twice, discarding its KV before its rider.
        for cycle in range(3):
            results = []
            for concurrency in (1, 8):
                for group in range(3):
                    with concurrent.futures.ThreadPoolExecutor(concurrency) as pool:
                        results += list(pool.map(
                            lambda i: generate(i + group * 100, 512, 256),
                            range(concurrency)))
                results.append(generate(999, 4096, 1))
            # Staggered arrivals below the running limit: each arrival makes
            # the scheduler collect the pending step and return its ready
            # result around the prefill, while earlier rows finish at
            # different lengths and ride that step.
            def staggered(i):
                time.sleep(0.25 * i)
                return generate(i + 300, 512, 48 + 24 * i)
            with concurrent.futures.ThreadPoolExecutor(8) as pool:
                results += list(pool.map(staggered, range(8)))
            (output / f"cycle-{cycle}.json").write_text(json.dumps(results) + "\n")
        request = urllib.request.Request(url + "/flush_cache", data=b"")
        with urllib.request.urlopen(request, timeout=60) as response:
            assert response.status == 200
        assert process.poll() is None, "server exited after terminal drain"
        log_text = (output / "server.log").read_text(errors="replace")
        # Ready results return either before a non-overlapped batch (the
        # yield) or after an extend launched in their epoch (extend_pending,
        # event_loop_overlap's order for ordinary batches).
        yields = log_text.count("ready_output_yield epoch=")
        overlapped = log_text.count("extend_pending epoch=")
        assert yields + overlapped > 0, "no epoch returned ready results with a queued prefill"
        print(f"unflushed_queue={args.tag} pass ready_output_yields={yields} "
              f"extend_pending={overlapped} evidence={output}")
    finally:
        try:
            os.killpg(process.pid, signal.SIGTERM)
            process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=10)
        except ProcessLookupError:
            pass


if __name__ == "__main__":
    main()
