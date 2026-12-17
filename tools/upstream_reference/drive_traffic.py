#!/usr/bin/env python3
"""Exercise a server's whole request surface once, for kernel capture.

Development/CI tool. Run against the SGLang server started by
serve_upstream.sh so its autotune log and loaded FlashInfer modules cover
every code path QVAC Grid must package: prefill lengths across chunk and
divisibility boundaries, decode batches up to the running request limit, radix hits, sampling (temperature, top-k, top-p, min-p,
penalties, seeds), logprobs, grammar-constrained decoding (JSON schema, regex,
EBNF), streaming, chat with tools and reasoning.

The same driver runs against qvac_grid_server; --output records every
response for comparison.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import sys
import time
import urllib.request
from pathlib import Path

TOKEN = 9419


def post(base: str, path: str, payload: dict, timeout: int = 3600):
    req = urllib.request.Request(base + path, json.dumps(payload).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as response:
        body = response.read()
    if payload.get("stream"):
        return [line for line in body.decode().splitlines() if line.startswith("data:")]
    return json.loads(body)


def generate(base, input_ids, **sampling):
    extra = {k: sampling.pop(k) for k in list(sampling)
             if k in ("return_logprob", "top_logprobs_num", "logprob_start_len", "stream")}
    return post(base, "/generate", {"input_ids": input_ids,
                                    "sampling_params": sampling, **extra})


def generate_batch(base: str, size: int, mode: str):
    prompts = [[TOKEN + j] * (32 + j) for j in range(size)]
    if mode == "atomic":
        responses = generate(base, prompts, temperature=0, max_new_tokens=24)
    else:
        with concurrent.futures.ThreadPoolExecutor(size) as pool:
            futures = [pool.submit(generate, base, prompt, temperature=0, max_new_tokens=24)
                       for prompt in prompts]
            responses = [f.result() for f in futures]
    return [response["output_ids"] for response in responses]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", default="http://127.0.0.1:30000")
    parser.add_argument("--model", default="default")
    parser.add_argument("--max-running", type=int, default=43)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--batch-request-mode", choices=("concurrent", "atomic"),
                        default="concurrent", help="atomic submits each ordered batch in one /generate request")
    parser.add_argument("--prompt-token-file", type=Path,
                        help="Shared token IDs of normal prose for token-length cases")
    parser.add_argument("--case", action="append", dest="cases",
                        help="Run only named cases (repeatable)")
    args = parser.parse_args()
    base = args.url.rstrip("/")
    log: list[dict] = []
    prompt_tokens = json.loads(args.prompt_token_file.read_text()) if args.prompt_token_file else None
    if prompt_tokens is not None and (not isinstance(prompt_tokens, list) or
            not prompt_tokens or any(type(t) is not int or t < 0 for t in prompt_tokens)):
        parser.error("prompt-token-file must contain a nonempty array of token IDs")

    def inputs(fallback, offset=0):
        if prompt_tokens is None:
            return fallback
        end = offset + len(fallback)
        if end > len(prompt_tokens):
            raise ValueError("normal-prose token fixture is too short")
        return prompt_tokens[offset:end]


    def record(name, fn):
        if args.cases and name not in args.cases:
            return
        started = time.perf_counter()
        try:
            result = fn()
            ok = True
        except Exception as error:  # keep driving; the log shows the failure
            result, ok = repr(error), False
        log.append({"name": name, "ok": ok, "seconds": time.perf_counter() - started,
                    "result": result})
        print(f"{'ok ' if ok else 'ERR'} {name} {time.perf_counter() - started:.1f}s",
              file=sys.stderr)

    # Prefill lengths: tiny, odd, around 16/64/256 alignment, the 8192 chunk
    # and multi-chunk prompts.
    for length in (1, 2, 3, 15, 16, 17, 63, 64, 65, 255, 256, 257, 1000,
                   4095, 4096, 8191, 8192, 8193, 12289, 20000):
        record(f"greedy_len{length}", lambda n=length: generate(
            base, inputs([TOKEN + (i % 7) for i in range(n)]), temperature=0, max_new_tokens=8))

    # Radix hit: same long prefix twice, then a continuation.
    prefix = [TOKEN + (i % 11) for i in range(3000)]
    for suffix in (0, 1, 300):
        record(f"radix_prefix_plus{suffix}", lambda s=suffix: generate(
            base, inputs(prefix + [TOKEN] * s), temperature=0, max_new_tokens=16))

    # Concurrent decode batches of every size up to the running limit (larger
    # batches would queue, and admission would then depend on arrival timing).
    for batch in sorted(b for b in {1, 2, 3, 4, 5, 8, 12, 16, 24, 32, args.max_running}
                        if b <= args.max_running):
        def run_batch(b=batch):
            return generate_batch(base, b, args.batch_request_mode)
        record(f"batch{batch}", run_batch)

    # Sampling paths.
    sampled = [
        dict(temperature=1.0, top_k=20, top_p=0.95),
        dict(temperature=0.7, top_p=0.8, min_p=0.05),
        dict(temperature=1.0, top_k=1),
        dict(temperature=0.6, repetition_penalty=1.1, frequency_penalty=0.3,
             presence_penalty=0.2),
        dict(temperature=1.0, sampling_seed=1234),
    ]
    for index, params in enumerate(sampled):
        record(f"sample{index}", lambda p=params: generate(
            base, inputs([TOKEN] * 40), max_new_tokens=32, **p))
    record("sample_min_new_tokens", lambda: generate(
        base, inputs([TOKEN] * 40), temperature=0, max_new_tokens=16, min_new_tokens=8))

    # Logprobs, including prompt logprobs.
    record("logprobs", lambda: generate(
        base, inputs([TOKEN + (i % 5) for i in range(100)]), temperature=0, max_new_tokens=8,
        return_logprob=True, top_logprobs_num=5, logprob_start_len=0))

    # Grammar-constrained decoding.
    schema = {"type": "object", "properties": {"name": {"type": "string"},
              "age": {"type": "integer"}}, "required": ["name", "age"]}
    record("json_schema", lambda: generate(
        base, inputs([TOKEN] * 16), temperature=0, max_new_tokens=48,
        json_schema=json.dumps(schema)))
    record("regex", lambda: generate(
        base, inputs([TOKEN] * 16), temperature=0, max_new_tokens=16, regex=r"[0-9]{3}-[a-z]{4}"))
    record("ebnf", lambda: generate(
        base, inputs([TOKEN] * 16), temperature=0, max_new_tokens=16,
        ebnf='root ::= "yes" | "no"'))

    # Streaming and OpenAI endpoints.
    record("stream_generate", lambda: generate(
        base, inputs([TOKEN] * 16), temperature=0, max_new_tokens=16, stream=True))
    chat = {"model": args.model, "messages": [
        {"role": "user", "content": "What is 2+2? Answer briefly."}],
        "max_tokens": 64, "temperature": 0}
    record("chat", lambda: post(base, "/v1/chat/completions", chat))
    record("chat_no_thinking", lambda: post(base, "/v1/chat/completions", {
        **chat, "chat_template_kwargs": {"enable_thinking": False}}))
    record("chat_stream", lambda: post(base, "/v1/chat/completions", {**chat, "stream": True}))
    tools = [{"type": "function", "function": {
        "name": "get_weather", "description": "Weather for a city",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
                       "required": ["city"]}}}]
    record("chat_tools", lambda: post(base, "/v1/chat/completions", {
        **chat, "messages": [{"role": "user", "content": "Weather in Paris?"}],
        "tools": tools, "max_tokens": 256}))
    record("chat_response_format", lambda: post(base, "/v1/chat/completions", {
        **chat, "chat_template_kwargs": {"enable_thinking": False},
        "response_format": {"type": "json_schema",
                            "json_schema": {"name": "person", "schema": schema}}}))
    # In thinking mode the reasoning parser's grammar wrapper applies the
    # schema only after </think> (ReasonerGrammarBackend).
    record("chat_response_format_thinking", lambda: post(base, "/v1/chat/completions", {
        **chat, "max_tokens": 512,
        "response_format": {"type": "json_schema",
                            "json_schema": {"name": "person", "schema": schema}}}))
    # Stop strings: the scheduler finishes at the token completing the match
    # (Req.update_finish_state) and the text is cut there (trim_matched_stop).
    counting = {"model": args.model, "prompt": "1, 2, 3, 4,", "max_tokens": 48,
                "temperature": 0}
    record("completions_stop", lambda: post(base, "/v1/completions", {
        **counting, "stop": [" 9", "never"]}))
    record("completions_stop_stream", lambda: post(base, "/v1/completions", {
        **counting, "stop": [", 1"], "stream": True}))
    record("generate_stop_no_trim", lambda: post(base, "/generate", {
        "text": "1, 2, 3, 4,", "sampling_params": {
            "temperature": 0, "max_new_tokens": 48, "stop": ["7,"], "no_stop_trim": True}}))
    record("chat_stop", lambda: post(base, "/v1/chat/completions", {
        **chat, "chat_template_kwargs": {"enable_thinking": False},
        "messages": [{"role": "user", "content": "Count from 1 to 20, separated by commas."}],
        "stop": [", 7"], "max_tokens": 96}))
    record("completions_n2", lambda: post(base, "/v1/completions", {
        "model": args.model, "prompt": "The capital of France is", "max_tokens": 16,
        "temperature": 0.8, "n": 2, "seed": 7, "logprobs": 3}))

    failures = [entry["name"] for entry in log if not entry["ok"]]
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(log, indent=1) + "\n")
    print(f"{len(log)} cases, {len(failures)} failed: {failures}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
