#!/usr/bin/env python3
"""Public attention-DP serving: --attn-dp-size (or the deprecated --dp-size N
--enable-dp-attention), resolved /server_info fields, routed_dp_rank (and its
deprecated data_parallel_rank alias) on /generate and /v1/completions, the
TokenizerManager range check, unrouted concurrent load and clean shutdown.
Server flags after `--` are passed unchanged."""
import argparse
import concurrent.futures
import json
import math
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request


def call(url, path, body=None, timeout=600):
    request = urllib.request.Request(url + path, headers={"Content-Type": "application/json"},
                                     data=None if body is None else json.dumps(body).encode())
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as error:
        with error:
            return error.code, json.loads(error.read() or b"null")


def check_speculative_response(response, rank, limit, width):
    meta = response["meta_info"]
    assert meta["dp_rank"] == rank, meta
    assert meta["completion_tokens"] == len(response["output_ids"]) == limit, meta
    verifies = meta["spec_verify_ct"]
    correct = meta["spec_num_correct_drafts"]
    proposed = meta["spec_num_proposed_drafts"]
    histogram = meta["spec_correct_drafts_histogram"]
    assert 0 < len(histogram) <= width and all(n >= 0 for n in histogram), meta
    assert verifies == sum(histogram) and proposed == verifies * (width - 1), meta
    assert correct == sum(i * n for i, n in enumerate(histogram)), meta
    # Prefill emits one token. Only the final verify can extend beyond the limit.
    assert 0 <= verifies + correct - (limit - 1) < width, meta
    assert math.isclose(meta["spec_accept_length"], limit / verifies, abs_tol=1e-6), meta
    assert math.isclose(meta["spec_accept_rate"], correct / proposed, abs_tol=1e-6), meta


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("server", type=Path)
    parser.add_argument("worker", type=Path)
    parser.add_argument("artifacts", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("--tp", type=int, required=True)
    parser.add_argument("--attn-dp-size", type=int, required=True)
    parser.add_argument("--deprecated", action="store_true",
                        help="launch with --dp-size N --enable-dp-attention")
    parser.add_argument("--startup-timeout", type=float, default=1800)
    parser.add_argument("--server-timeout", type=int, help="kill the server process group after this many seconds")
    argv = sys.argv[1:]
    split = argv.index("--") if "--" in argv else len(argv)
    args = parser.parse_args(argv[:split])
    flags = argv[split + 1:]
    scratch = os.environ.get("TMPDIR")
    if not scratch or not Path(scratch).is_dir():
        print("QVAC_GRID_TEST_SKIPPED: set TMPDIR to a test scratch directory")
        return 0
    dp = args.attn_dp_size
    output = Path(tempfile.mkdtemp(prefix="dp-attention-serving-", dir=scratch))
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    layout = (["--dp-size", str(dp), "--enable-dp-attention"] if args.deprecated
              else ["--attn-dp-size", str(dp)])
    command = [str(args.server), "--model", str(args.model), "--artifacts", str(args.artifacts),
               "--tp-size", str(args.tp), *layout, "--host", "127.0.0.1", "--port", str(port),
               "--random-seed", "7", *flags]
    (output / "command.json").write_text(json.dumps(command))
    log_path = output / "server.log"
    with log_path.open("w") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                                   env=dict(os.environ, QVAC_GRID_RANK_WORKER=str(args.worker)))
    def expire():
        print(f"Server exceeded {args.server_timeout}s. Log at {log_path}", file=sys.stderr, flush=True)
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass

    timer = threading.Timer(args.server_timeout, expire) if args.server_timeout else None
    if timer:
        timer.start()
    try:
        deadline = time.monotonic() + args.startup_timeout
        while True:
            if process.poll() is not None:
                raise RuntimeError(f"server exited {process.returncode}: {log_path}")
            try:
                status, info = call(url, "/server_info", timeout=10)
                if status == 200:
                    break
            except (urllib.error.URLError, ConnectionError, TimeoutError):
                pass
            if time.monotonic() > deadline:
                raise TimeoutError(f"server did not start: {log_path}")
            time.sleep(5)
        expected = dict(attn_dp_size=dp, dp_size=1, enable_dp_attention=True,
                        load_balance_method="round_robin")
        if "--ep-size" in flags:
            expected["ep_size"] = int(flags[flags.index("--ep-size") + 1])
        got = {key: info.get(key) for key in expected}
        assert got == expected, (got, expected)
        speculative = "--speculative-algorithm" in flags
        if speculative:
            if flags[flags.index("--speculative-algorithm") + 1] == "DFLASH":
                assert info["speculative_algorithm"] == "DFLASH" and info["enable_dp_lm_head"]
                for option in ("--kv-cache-dtype", "--speculative-draft-kv-cache-dtype"):
                    if option in flags:
                        key = option[2:].replace("-", "_")
                        assert info[key] == flags[flags.index(option) + 1], (key, info[key])
            request_limit = int(flags[flags.index("--max-running-requests") + 1]) // dp
            width = int(flags[flags.index("--speculative-num-draft-tokens") + 1])
            for state in info["internal_states"]:
                assert state["effective_max_running_requests_per_dp"] == request_limit, state
        # DP attention runs with the default overlap schedule; it must not be
        # silently disabled.
        overlap = "--disable-overlap-schedule" not in flags
        assert info.get("disable_overlap_schedule") is (not overlap), \
            info.get("disable_overlap_schedule")
        assert abs(info["schedule_conservativeness"] - 0.3) < 1e-9, info["schedule_conservativeness"]
        if "--chunked-prefill-size" in flags:
            chunk = int(flags[flags.index("--chunked-prefill-size") + 1])
            assert info["chunked_prefill_size"] == (chunk // dp if chunk > 0 else chunk), \
                info["chunked_prefill_size"]
        prompt = "The data-parallel attention shards each schedule their own requests."
        sampling = {"temperature": 0, "max_new_tokens": 16}
        if speculative:
            sampling["ignore_eos"] = True
        routed = {}
        for rank in range(dp):
            status, body = call(url, "/generate", {"text": prompt, "sampling_params": sampling,
                                                    "routed_dp_rank": rank})
            assert status == 200 and body["meta_info"]["completion_tokens"] > 0, (rank, status, body)
            assert body["meta_info"]["dp_rank"] == rank, body
            if speculative:
                check_speculative_response(body, rank, 16, width)
            routed[rank] = body["output_ids"] if "output_ids" in body else body["text"]
        if speculative:
            # Fill one shard while every peer is idle. The same real rows
            # run in a padded graph or exceed the capture list and run eagerly.
            texts = [f"{prompt} Local row {i}." for i in range(request_limit)]
            status, batch = call(url, "/generate", {"text": texts, "routed_dp_rank": 0,
                "sampling_params": {"temperature": 0, "max_new_tokens": 64, "ignore_eos": True}})
            assert status == 200 and len(batch) == request_limit, (status, batch)
            for item in batch:
                check_speculative_response(item, 0, 64, width)
            # One prefill token and one emitted verify token, including on a radix hit.
            status, short = call(url, "/generate", {"text": texts[0], "routed_dp_rank": 0,
                "sampling_params": {"temperature": 0, "max_new_tokens": 2, "ignore_eos": True}})
            assert status == 200, short
            check_speculative_response(short, 0, 2, width)
            assert short["meta_info"]["spec_verify_ct"] == 1, short
        status, body = call(url, "/generate", {"text": prompt, "sampling_params": sampling,
                                                "data_parallel_rank": dp - 1})
        assert status == 200, (status, body)
        status, body = call(url, "/generate", {"text": prompt, "sampling_params": sampling,
                                                "routed_dp_rank": dp})
        assert status == 400 and f"routed_dp_rank={dp} out of range [0, {dp})" in json.dumps(body), \
            (status, body)
        model = info.get("served_model_name") or str(args.model)
        status, body = call(url, "/v1/completions", {"model": model, "prompt": prompt,
            "max_tokens": 8, "temperature": 0, "routed_dp_rank": dp - 1})
        assert status == 200 and body["choices"][0]["text"], (status, body)
        # Unrouted concurrent load spreads over every shard (round_robin).
        prompts = [f"{prompt} Request {index} asks for a short answer." for index in range(4 * dp)]
        with concurrent.futures.ThreadPoolExecutor(len(prompts)) as pool:
            results = list(pool.map(lambda text: call(url, "/generate", {
                "text": text, "sampling_params": {"temperature": 0, "max_new_tokens": 24}}), prompts))
        assert all(status == 200 and body["meta_info"]["completion_tokens"] > 0
                   for status, body in results), results
        assert {body["meta_info"]["dp_rank"] for _, body in results} == set(range(dp)), results
        # Prompts longer than a sliding window, of unequal lengths, while
        # other shards decode: extends whose late layers keep fewer rows
        # (DeepSeek V4.1 bounded replay) next to decode and idle shards.
        long_prompts = [" ".join([f"{prompt} Paragraph {index} line {line}." for line in range(12 + 6 * index)])
                        for index in range(dp)]
        with concurrent.futures.ThreadPoolExecutor(2 * dp) as pool:
            futures = [pool.submit(call, url, "/generate", {"text": text, "sampling_params": {
                "temperature": 0, "max_new_tokens": 32}}) for text in prompts[:dp]]
            futures += [pool.submit(call, url, "/generate", {"text": text, "sampling_params": {
                "temperature": 0, "max_new_tokens": 8}}) for text in long_prompts]
            results = [future.result() for future in futures]
        assert all(status == 200 and body["meta_info"]["completion_tokens"] > 0
                   for status, body in results), results
        # Shards serving different batches must keep every rank's collective
        # setup in step (symmetric-memory rendezvous); a timed-out rendezvous
        # stalls the server and silently drops to a fallback path.
        stalls = [line for line in log_path.read_text(errors="replace").splitlines()
                  if "wait timeout" in line]
        assert not stalls, stalls[:4]
        report = dict(status="PASS", attn_dp_size=dp, deprecated=args.deprecated, overlap=overlap,
                      server_info={key: info.get(key) for key in (*expected, "chunked_prefill_size",
                                                                  "schedule_conservativeness")},
                      routed_outputs_identical=len({json.dumps(v) for v in routed.values()}) == 1,
                      output=str(output))
        print(json.dumps(report))
        return 0
    finally:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=120)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
        if timer:
            timer.cancel()
            timer.join()


if __name__ == "__main__":
    raise SystemExit(main())
