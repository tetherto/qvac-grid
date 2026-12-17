#!/usr/bin/env python3
"""Qwen4Exp serving end to end, with MTP or with ordinary decode.

  mtp_serving_test.py <qvac_grid_server> <model> <artifacts> [port] [mtp|plain]
      [chunked] [steps=N] [graph-bs=B1,B2,...] [no-graph] [prefill-result-early]

Starts the server at TP2 with MTP (--speculative-algorithm NEXTN
--speculative-num-steps 3 --speculative-eagle-topk 1
--speculative-num-draft-tokens 4) and CUDA graphs, and sends greedy requests
twice (cold, then with the prefix cached), a radix-cache sequence (with
recurrent state checkpointed only at branching points and request ends, a
repeated 200-token prompt reuses nothing, a follow-up turn reuses the decode
checkpoint at 256 tokens, and the prompt once more reuses the 192-token
checkpoint its repeat branched at), then 12 concurrent requests with
staggered arrivals against --max-running-requests 8 (admission while steps
are in flight, a blocked waiting queue, a one-token request). Every request
must finish with all its tokens; the speculative path must run batched and
accept drafts; the target-verify CUDA graph must be captured; and the target
and draft committed lengths must never diverge (the draft once never
committed its KV length).

`steps=N` serves --speculative-num-steps N (1, 2 or 3; default 3) with
N + 1 draft tokens. `graph-bs=` replaces the CUDA graph batch sizes: a
largest size below the 8 running requests makes the bigger speculative
batches run eagerly, which must happen. `no-graph` serves with
--disable-cuda-graph: every speculative step is eager and no target-verify
graph may be captured.

With `plain` the server runs without speculative decoding (and with
--enable-mixed-chunk) and the same requests must complete through
overlap-scheduled ordinary decode steps, which must run batched.

Ready results and the next launch: by default every batch launches before the
previous batch's result is processed, so ready results return after an
extend launched in their epoch and never ahead of it. `prefill-result-early`
serves --disable-overlap-after-prefill: a prefill's (or mixed batch's) first
tokens return in an epoch of their own, before the next batch launches.
"""

from __future__ import annotations

import concurrent.futures
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile
import time
import urllib.request
import urllib.error

PROMPTS = ["Explain how a hash map works.",
           "List three prime numbers and why they are prime.",
           "What is 17 * 23? Show your steps."]
MAX_NEW_TOKENS = 96


CONCURRENT = 12


def generate(port: int, text: str, max_new_tokens: int = MAX_NEW_TOKENS) -> dict:
    body = json.dumps({"text": text, "sampling_params": {
        "temperature": 0, "max_new_tokens": max_new_tokens, "ignore_eos": True}}).encode()
    request = urllib.request.Request(f"http://127.0.0.1:{port}/generate", body,
                                     {"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(request, timeout=1200).read())


def generate_ids(port: int, token_ids: list[int], max_new_tokens: int) -> dict:
    body = json.dumps({"input_ids": token_ids, "sampling_params": {
        "temperature": 0, "max_new_tokens": max_new_tokens, "ignore_eos": True}}).encode()
    request = urllib.request.Request(f"http://127.0.0.1:{port}/generate", body,
                                     {"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(request, timeout=1200).read())


def generate_batch_ids(port: int, token_ids: list[list[int]],
                       max_new_tokens: int) -> list[dict]:
    body = json.dumps({"input_ids": token_ids, "sampling_params": {
        "temperature": 0, "max_new_tokens": max_new_tokens,
        "ignore_eos": True}}).encode()
    request = urllib.request.Request(f"http://127.0.0.1:{port}/generate", body,
                                     {"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(request, timeout=1200).read())


def server_info(port: int) -> dict:
    return json.loads(urllib.request.urlopen(
        f"http://127.0.0.1:{port}/server_info", timeout=30).read())


def check_sampled_request(port: int) -> str | None:
    body = json.dumps({"text": "sample this", "sampling_params": {
        "temperature": 0.8, "top_p": 0.95, "max_new_tokens": 8,
        "ignore_eos": True}}).encode()
    request = urllib.request.Request(f"http://127.0.0.1:{port}/generate", body,
                                     {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            answer = json.load(response)
        if len(answer.get("output_ids", [])) != 8:
            return "sampled speculative request returned incomplete output"
        if answer.get("meta_info", {}).get("spec_verify_ct", 0) < 1:
            return "sampled request did not retain its speculative session"
    except urllib.error.HTTPError as error:
        return f"sampled speculative request failed: {error.code} {error.read()!r}"
    return None


def token_prompt(length: int, salt: int, tokenizer) -> list[int]:
    topics = ("gardening", "astronomy", "cooking", "programming", "history", "music")
    topic = topics[salt % len(topics)]
    paragraph = (f"This section discusses {topic}. Explain its main ideas for a beginner, "
                 "give a practical example, and describe how someone can learn more. "
                 "Use clear language and connect each explanation to everyday experience. ")
    document = (Path(__file__).resolve().parents[2] / "docs/ARCHITECTURE.md").read_text()
    tokens = tokenizer.encode(paragraph + document, add_special_tokens=False)
    if len(tokens) < length:
        raise ValueError("normal-language fixture is shorter than requested")
    return tokens[:length]


def main() -> int:
    server, model, artifacts = sys.argv[1:4]
    try:
        from transformers import AutoTokenizer
    except ImportError:
        print("QVAC_GRID_TEST_SKIPPED: transformers is needed for normal-language token fixtures")
        return 0
    tokenizer = AutoTokenizer.from_pretrained(model, trust_remote_code=True, local_files_only=True)
    port = int(sys.argv[4]) if len(sys.argv) > 4 else 30196
    mode = sys.argv[5] if len(sys.argv) > 5 else "mtp"
    if mode not in ("mtp", "plain"):
        print(f"FAIL unknown mode {mode}")
        return 1
    options = sys.argv[6:]
    steps = 3
    graph_bs = "1,2,3,4,5,6,7,8"
    no_graph = "no-graph" in options
    for option in options:
        if option.startswith("steps="):
            steps = int(option.split("=", 1)[1])
        elif option.startswith("graph-bs="):
            graph_bs = option.split("=", 1)[1]
        elif option not in ("chunked", "no-graph", "prefill-result-early"):
            raise ValueError(f"unknown option {option}")
    largest_bucket = 0 if no_graph else max(int(b) for b in graph_bs.split(","))
    env = dict(os.environ, QVAC_GRID_SPECULATIVE_TRACE="1",
               QVAC_GRID_TARGET_VERIFY_CAPTURE_DIAGNOSTIC="1",
               QVAC_GRID_DECODE_TRACE="1")
    command = [server, "--model", model, "--artifacts", artifacts,
               "--host", "127.0.0.1", "--port", str(port), "--tp-size", "2", "--ep-size", "2",
               "--context-length", "8192", "--max-total-tokens", "8256",
               "--max-running-requests", "8", "--mem-fraction-static", "0.9"]
    command += (["--disable-cuda-graph"] if no_graph else
                ["--cuda-graph-batch-sizes", graph_bs])
    if mode == "mtp":
        command += ["--speculative-algorithm", "NEXTN",
                    "--speculative-num-steps", str(steps), "--speculative-eagle-topk", "1",
                    "--speculative-num-draft-tokens", str(steps + 1)]
    if "chunked" in options:
        command += ["--chunked-prefill-size", "512", "--max-prefill-tokens", "1024"]
    prefill_result_early = "prefill-result-early" in options
    if prefill_result_early:
        command += ["--disable-overlap-after-prefill"]
    if mode == "plain":
        command += ["--enable-mixed-chunk"]
        if "chunked" not in options:
            command += ["--chunked-prefill-size", "512", "--max-prefill-tokens", "1024"]
    failures = []
    with tempfile.TemporaryFile(mode="w+") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                   env=env, start_new_session=True)
        try:
            deadline = time.time() + 1800
            while True:
                if process.poll() is not None:
                    log.seek(0)
                    print(log.read()[-3000:])
                    print("FAIL server exited during startup")
                    return 1
                try:
                    urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5)
                    break
                except Exception:
                    if time.time() > deadline:
                        print("FAIL server did not become healthy")
                        return 1
                    time.sleep(5)
            if mode == "mtp":
                if sampled_failure := check_sampled_request(port):
                    failures.append(sampled_failure)
            for round_name in ("cold", "cached"):
                for prompt in PROMPTS:
                    try:
                        answer = generate(port, prompt)
                    except Exception as error:  # noqa: BLE001
                        failures.append(f"{round_name} {prompt!r}: request failed: {error}")
                        continue
                    count = len(answer.get("output_ids") or [])
                    if count != MAX_NEW_TOKENS:
                        failures.append(f"{round_name} {prompt!r}: {count} tokens, "
                                        f"expected {MAX_NEW_TOKENS}")

            # Radix cache: (prompt, expected cached_tokens).
            radix_prompt = token_prompt(200, 21, tokenizer)
            try:
                first = generate_ids(port, radix_prompt, 64)
                repeat = generate_ids(port, radix_prompt, 16)
                follow = generate_ids(
                    port, radix_prompt + list(first["output_ids"]) + token_prompt(40, 22, tokenizer), 16)
                again = generate_ids(port, radix_prompt, 16)
                for name, answer, expected in (("first", first, 0), ("repeat", repeat, 0),
                                               ("follow-up", follow, 256),
                                               ("repeat after follow-up", again, 192)):
                    cached = answer.get("meta_info", {}).get("cached_tokens")
                    if cached != expected:
                        failures.append(f"radix {name}: cached_tokens {cached}, "
                                        f"expected {expected}")
            except Exception as error:  # noqa: BLE001
                failures.append(f"radix sequence: request failed: {error}")

            # An explicit frontend batch reaches the scheduler atomically and
            # must run one packed multi-request prefill. In MTP mode this also
            # requires the packed target forward to return the full hidden
            # states used to seed each request's draft sequence.
            try:
                packed = generate_batch_ids(
                    port, [token_prompt(length, 30 + index, tokenizer)
                           for index, length in enumerate((64, 129, 257, 769))], 8)
                if len(packed) != 4:
                    failures.append(
                        f"packed prefill returned {len(packed)} rows, expected 4")
                for index, answer in enumerate(packed):
                    count = len(answer.get("output_ids") or [])
                    if count != 8:
                        failures.append(
                            f"packed prefill #{index}: {count} tokens, expected 8")
            except Exception as error:  # noqa: BLE001
                failures.append(f"packed prefill: request failed: {error}")

            if mode == "mtp":
                # Normal-text extends larger than the former 2K draft split:
                # complete the full draft prefill and reuse its KV in decode.
                # Keep both prompt and output within the declared context.
                for length in (2049, 6144):
                    try:
                        answer = generate_ids(
                            port, token_prompt(length, length, tokenizer), 16)
                        if len(answer.get("output_ids") or []) != 16:
                            failures.append(f"long MTP prefill {length}: incomplete output")
                    except Exception as error:  # noqa: BLE001
                        failures.append(f"long MTP prefill {length}: {error}")

            # Concurrent: more requests than --max-running-requests, arriving
            # while earlier ones decode, with varied budgets including one token.
            def staggered(index: int) -> tuple[int, int]:
                time.sleep(0.05 * index)
                budget = 1 if index == 5 else 24 + 8 * (index % 5)
                answer = generate(port, f"{PROMPTS[index % len(PROMPTS)]} (#{index})",
                                  budget)
                return budget, len(answer.get("output_ids") or [])

            with concurrent.futures.ThreadPoolExecutor(CONCURRENT) as pool:
                futures = [pool.submit(staggered, index) for index in range(CONCURRENT)]
                for index, future in enumerate(futures):
                    try:
                        budget, count = future.result()
                    except Exception as error:  # noqa: BLE001
                        failures.append(f"concurrent #{index}: request failed: {error}")
                        continue
                    if count != budget:
                        failures.append(f"concurrent #{index}: {count} tokens, "
                                        f"expected {budget}")
            try:
                states = server_info(port).get("internal_states") or []
                average = states[0].get("avg_spec_accept_length") if states else None
                if mode == "mtp" and not isinstance(average, (int, float)):
                    failures.append(
                        "server_info has no measured avg_spec_accept_length")
                elif mode == "mtp" and not 1 < average <= steps + 1:
                    failures.append(
                        f"server_info avg_spec_accept_length {average}, "
                        f"expected in (1, {steps + 1}]")
                elif mode == "plain" and average is not None:
                    failures.append(
                        f"plain server_info reported speculative average {average}")
            except Exception as error:  # noqa: BLE001
                failures.append(f"server_info request failed: {error}")
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
        log.seek(0)
        text = log.read()
    # Epoch ordering checks when ready results leave the rank relative to the
    # next launch, without a wall-clock threshold.
    yielded = set(re.findall(r"ready_output_yield epoch=(\d+)", text))
    prefills = set(re.findall(r"prefill_launch epoch=(\d+)", text))
    deferred = set(re.findall(r"extend_pending epoch=(\d+)", text))
    if prefill_result_early:
        # A prefill's tokens return in their own epoch, before the next launch.
        if not yielded:
            failures.append("no prefill result returned before the next launch")
        if yielded & prefills:
            failures.append("ready output was held behind a same-epoch prefill")
        if not any(int(prefill) > int(ready) for prefill in prefills for ready in yielded):
            failures.append("no prefill launched after an early prefill result")
    else:
        # Every launch overlaps the previous result: an extend's result is
        # processed in a later epoch, and no epoch returns results ahead of
        # its launch.
        if not deferred:
            failures.append("no extend result was deferred behind the next launch")
        if yielded:
            failures.append(f"ready output returned ahead of an overlapped launch "
                            f"({len(yielded)} epochs)")
    if failures:
        tail = [line for line in text.splitlines()
                if "runtime compile" not in line and "sidecar: cached" not in line]
        print("\n".join(tail[-60:]))
    if mode == "plain":
        overlapped = [int(b) for b in re.findall(r"overlapped_decode batch=(\d+)", text)]
        if not overlapped:
            failures.append("no overlapped decode step ran")
        elif not any(batch >= 2 for batch in overlapped):
            failures.append("no batched overlapped decode step ran")
        for failure in failures:
            print("FAIL", failure)
        if failures:
            return 1
        print(f"ready_output_yields={len(yielded)} extend_pending={len(deferred)} "
              f"prefill_epochs={len(prefills)}")
        print(f"overlapped_decode_steps={len(overlapped)}")
        print("component=qwen_plain_serving\nstatus=pass")
        return 0
    if "diverged" in text:
        failures.append("target and MTP committed lengths diverged")
    packed_drafts = [int(n) for n in re.findall(
        r"speculative_prefill_batch batch=(\d+)", text)]
    if not packed_drafts or max(packed_drafts) < 2:
        failures.append("no packed draft prefill ran")
    if "chunked" in options:
        chunks = [(int(batch), int(unseeded)) for batch, unseeded in re.findall(
            r"speculative_prefill_batch batch=(\d+) tokens=\d+ unseeded=(\d+)", text)]
        if not any(0 < unseeded < batch for batch, unseeded in chunks):
            failures.append("no packed batch combined middle and final draft chunks")
    accepted = [int(a) for a in re.findall(r"speculative_decode rid=\S+ batch=\d+ "
                                           r"emitted=\d+ accepted=(\d+)", text)]
    if not accepted:
        failures.append("no speculative decode step ran")
    elif any(value > steps for value in accepted):
        failures.append(
            f"speculative accepted-draft count exceeded {steps}: {max(accepted)}")
    elif sum(accepted) == 0:
        failures.append("no draft token was ever accepted")
    batches = [int(b) for b in re.findall(r"speculative_decode rid=\S+ batch=(\d+)", text)]
    if not any(batch >= 2 for batch in batches):
        failures.append("no batched speculative decode step ran")
    if largest_bucket < 8 and not any(batch > largest_bucket for batch in batches):
        failures.append(f"no speculative step above the largest graph batch size "
                        f"({largest_bucket}) ran eagerly")
    captured = "cuda_graph_kind=target_verify capture_begin" in text
    if no_graph and captured:
        failures.append("a target-verify CUDA graph was captured with --disable-cuda-graph")
    elif not no_graph and not captured:
        failures.append("the target-verify CUDA graph was never captured")
    for failure in failures:
        print("FAIL", failure)
    if failures:
        return 1
    rounds = len(accepted)
    print(f"num_steps={steps} largest_graph_bs={largest_bucket} "
          f"speculative_steps={rounds} accepted_drafts={sum(accepted)} "
          f"mean_accepted={sum(accepted) / rounds:.2f} max_batch={max(batches)}")
    print("component=qwen_mtp_serving\nstatus=pass")
    return 0


if __name__ == "__main__":
    sys.exit(main())
