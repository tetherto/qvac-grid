#!/usr/bin/env python3
"""Black-box integration tests for the QVAC Grid HTTP server.

The serving process remains Python-free.  This Python file is only a test
client/launcher and intentionally uses the standard library so it can run on
the H100 validation host without installing test dependencies.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import http.client
import json
import os
import signal
import socket
import subprocess
import tempfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path

TARGET_HOST = "127.0.0.1"


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind((TARGET_HOST, 0))
        return int(sock.getsockname()[1])


def request(port: int, method: str, path: str, body=None, timeout=120):
    connection = http.client.HTTPConnection(TARGET_HOST, port, timeout=timeout)
    encoded = None if body is None else json.dumps(body).encode()
    headers = {} if encoded is None else {"Content-Type": "application/json"}
    connection.request(method, path, body=encoded, headers=headers)
    response = connection.getresponse()
    payload = response.read()
    status = response.status
    content_type = response.getheader("Content-Type", "")
    connection.close()
    return status, content_type, payload


def json_request(port: int, method: str, path: str, body=None, timeout=120):
    status, _, payload = request(port, method, path, body, timeout)
    return status, json.loads(payload.decode())


def generation_body(tokens=32, output=8, stream=False):
    return {
        "input_ids": [9419] * tokens,
        "stream": stream,
        "sampling_params": {
            "temperature": 0,
            "max_new_tokens": output,
            "ignore_eos": True,
        },
    }


def wait_ready(process: subprocess.Popen, port: int, log_path: Path, timeout=600):
    deadline = time.monotonic() + timeout
    last_error = ""
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise AssertionError(
                f"server exited with {process.returncode}:\n{log_path.read_text()}"
            )
        try:
            status, payload = json_request(port, "GET", "/ready", timeout=2)
            if status == 200 and payload.get("status") == "ready":
                return
        except (OSError, TimeoutError, json.JSONDecodeError) as error:
            last_error = str(error)
        time.sleep(0.2)
    raise AssertionError(f"server readiness timed out: {last_error}\n{log_path.read_text()}")


@contextmanager
def running_server(args, *extra):
    port = free_port()
    log = tempfile.NamedTemporaryFile(
        prefix="qvac-grid-http-integration-", suffix=".log", delete=False,
    )
    log_path = Path(log.name)
    command = [
        str(Path(args.server).resolve()),
        "--model",
        str(Path(args.model).resolve()),
        "--artifacts",
        str(Path(args.artifacts).resolve()),
        "--host",
        TARGET_HOST,
        "--port",
        str(port),
        "--tp-size",
        str(args.tp_size),
        "--ep-size",
        str(args.ep_size),
        "--context-length",
        str(args.context_length),
        "--max-total-tokens",
        str(args.max_total_tokens),
        "--max-prefill-tokens",
        str(args.max_prefill_tokens),
        "--cache-policy",
        "radix",
        # The usage assertions below read prompt_tokens_details.
        "--enable-cache-report",
        # As the other Qwen4Exp serving tests: the default fraction leaves the
        # FP8 TP2 checkpoint no KV memory on 80 GB GPUs.
        "--mem-fraction-static",
        "0.9",
        *extra,
    ]
    environment = os.environ.copy()
    environment.update(
        CUDA_VISIBLE_DEVICES=args.devices,
        CUDA_DISABLE_PTX_JIT="1",
    )
    process = subprocess.Popen(
        command,
        stdout=log,
        stderr=subprocess.STDOUT,
        env=environment,
        start_new_session=True,
    )
    try:
        wait_ready(process, port, log_path, args.startup_timeout)
        yield process, port, log_path
    finally:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=20)
        log.close()


def parse_sse(payload: bytes):
    events = []
    for record in payload.decode().split("\n\n"):
        if not record:
            continue
        assert record.startswith("data: "), record
        data = record[6:]
        events.append(data if data == "[DONE]" else json.loads(data))
    return events


def test_concurrent_clients(port: int):
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
        futures = [
            executor.submit(json_request, port, "POST", "/generate", generation_body())
            for _ in range(2)
        ]
        responses = [future.result(timeout=180) for future in futures]
    assert all(status == 200 for status, _ in responses), responses
    assert all(len(body["output_ids"]) == 8 for _, body in responses), responses
    # tokenizer_manager meta_info for a finished GenerateReqInput.
    for _, body in responses:
        meta = body["meta_info"]
        assert set(meta) == GENERATE_META_KEYS, meta
        assert meta["finish_reason"] == {"type": "length", "length": 8}, meta
        assert meta["completion_tokens"] == 8 and meta["prompt_tokens"] == 32, meta
        assert is_uuid_hex(meta["id"]), meta


# A finished /generate response's meta_info.
GENERATE_META_KEYS = {
    "id", "finish_reason", "prompt_tokens", "weight_version", "weight_versions",
    "num_retractions", "reasoning_tokens", "completion_tokens", "cached_tokens",
    "cached_tokens_details", "e2e_latency", "response_sent_to_client_ts",
}
USAGE_KEYS = {
    "prompt_tokens", "total_tokens", "completion_tokens", "prompt_tokens_details",
    "reasoning_tokens", "completion_tokens_details",
}
CHAT_CHUNK_CHOICE_KEYS = {"index", "delta", "logprobs", "finish_reason", "matched_stop"}


def is_uuid_hex(value) -> bool:
    return isinstance(value, str) and len(value) == 32 and all(
        c in "0123456789abcdef" for c in value
    )


def test_sse_ordering(port: int):
    body = {
        "model": "native",
        "messages": [{"role": "user", "content": "hello"}],
        "temperature": 0,
        "max_tokens": 8,
        "stream": True,
        "enable_thinking": False,
    }
    status, content_type, payload = request(
        port, "POST", "/v1/chat/completions", body, timeout=180
    )
    assert status == 200 and content_type.startswith("text/event-stream")
    events = parse_sse(payload)
    assert events[-1] == "[DONE]", events
    chunks = events[:-1]
    # sse_utils.build_sse_content: the role chunk, content chunks and the
    # separate finish chunk all carry logprobs/finish_reason/matched_stop.
    assert chunks[0]["choices"][0]["delta"] == {
        "role": "assistant", "content": "", "reasoning_content": None
    }, chunks[0]
    for chunk in chunks:
        assert set(chunk) == {"id", "object", "created", "model", "choices"}, chunk
        assert chunk["object"] == "chat.completion.chunk" and is_uuid_hex(chunk["id"]), chunk
        assert set(chunk["choices"][0]) == CHAT_CHUNK_CHOICE_KEYS, chunk
    terminal = [
        index
        for index, event in enumerate(chunks)
        if event.get("choices") and event["choices"][0].get("finish_reason")
    ]
    assert terminal == [len(chunks) - 1], terminal
    finish = chunks[-1]["choices"][0]
    assert finish["delta"] == {"reasoning_content": None}, finish
    assert finish["finish_reason"] in ("stop", "length"), finish
    assert "matched_stop" in finish, finish
    # stream_options.include_usage: a usage chunk with empty choices last.
    status, content_type, payload = request(
        port, "POST", "/v1/chat/completions",
        {**body, "stream_options": {"include_usage": True}}, timeout=180
    )
    assert status == 200 and content_type.startswith("text/event-stream")
    events = parse_sse(payload)
    assert events[-1] == "[DONE]", events
    usage_chunk = events[-2]
    assert usage_chunk["choices"] == [] and set(usage_chunk["usage"]) == USAGE_KEYS, usage_chunk
    usage = usage_chunk["usage"]
    assert usage["completion_tokens"] == usage["total_tokens"] - usage["prompt_tokens"], usage


def test_openai_cache_usage_reporting(port: int):
    content = (
        "Native OpenAI cache accounting probe. "
        + " ".join(f"z{index % 17}" for index in range(320))
    )
    body = {
        "model": "native",
        "messages": [{"role": "user", "content": content}],
        "temperature": 0,
        "max_tokens": 1,
        "enable_thinking": False,
    }
    status, cold = json_request(
        port, "POST", "/v1/chat/completions", body, timeout=180
    )
    assert status == 200, cold
    # The server runs with --enable-cache-report: a miss reports zero.
    assert cold["usage"]["prompt_tokens_details"] == {"cached_tokens": 0}, cold["usage"]

    status, warm = json_request(
        port, "POST", "/v1/chat/completions", body, timeout=180
    )
    assert status == 200, warm
    warm_usage = warm["usage"]
    details = warm_usage["prompt_tokens_details"]
    assert set(details) == {"cached_tokens"} and details["cached_tokens"] > 0, warm_usage
    assert details["cached_tokens"] <= warm_usage["prompt_tokens"], warm_usage

    status, content_type, payload = request(
        port,
        "POST",
        "/v1/chat/completions",
        {**body, "stream": True},
        timeout=180,
    )
    assert status == 200 and content_type.startswith("text/event-stream")
    events = parse_sse(payload)
    usage_chunk = events[-2]
    # OMP's normal stream omits stream_options; a confirmed hit still needs a
    # usage chunk so session persistence and /stats can retain cache telemetry.
    assert events[-1] == "[DONE]" and usage_chunk["choices"] == [], events
    streamed_details = usage_chunk["usage"]["prompt_tokens_details"]
    assert (
        set(streamed_details) == {"cached_tokens"}
        and streamed_details["cached_tokens"] > 0
    ), usage_chunk


def test_multiple_choices(port: int):
    status, response = json_request(
        port,
        "POST",
        "/v1/completions",
        {
            "model": "native",
            "prompt": [9419] * 32,
            "n": 2,
            "temperature": 0,
            "max_tokens": 8,
            "ignore_eos": True,
        },
        timeout=180,
    )
    assert status == 200, response
    choices = response.get("choices", [])
    assert [choice.get("index") for choice in choices] == [0, 1], response
    assert all(choice.get("finish_reason") == "length" for choice in choices), response
    # protocol.CompletionResponse / CompletionResponseChoice.
    assert set(response) == {"id", "object", "created", "model", "choices", "usage", "metadata"}, response
    # The weight-version spans of the first choice's eight tokens.
    assert is_uuid_hex(response["id"]) and response["metadata"] == {
        "weight_version": "default",
        "weight_versions": [{"version": "default", "start": 0, "end": 8}]}, response
    assert set(response["usage"]) == USAGE_KEYS and response["usage"]["completion_tokens"] == 16, response
    for choice in choices:
        assert set(choice) == {"index", "text", "logprobs", "finish_reason", "matched_stop"}, choice
        assert choice["logprobs"] is None and choice["matched_stop"] is None, choice


def test_tool_request(port: int):
    body = {
        "model": "native",
        "messages": [{"role": "user", "content": "What is the weather in Rome?"}],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get current weather",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"],
                    },
                },
            }
        ],
        "tool_choice": "required",
        "temperature": 0,
        "max_tokens": 64,
        "enable_thinking": False,
    }
    status, response = json_request(
        port, "POST", "/v1/chat/completions", body, timeout=180
    )
    assert status == 200, response
    assert response["object"] == "chat.completion" and response["choices"], response
    choice = response["choices"][0]
    assert choice["finish_reason"] == "tool_calls", response
    calls = choice["message"].get("tool_calls", [])
    assert calls and calls[0]["function"]["name"] == "get_weather", response
    # protocol.ChatCompletionResponse: every field present (None when unset),
    # matched_stop cleared by the tool_calls conversion, tool index = the
    # function's position in the request tools.
    assert set(response) == {"id", "object", "created", "model", "choices", "usage", "metadata"}, response
    assert set(choice) == {"index", "message", "logprobs", "finish_reason", "matched_stop"}, choice
    assert set(choice["message"]) == {"role", "content", "reasoning_content", "tool_calls"}, choice
    assert choice["matched_stop"] is None and choice["logprobs"] is None, choice
    assert set(calls[0]) == {"id", "index", "type", "function"} and calls[0]["index"] == 0, calls
    assert calls[0]["id"].startswith("call_") and len(calls[0]["id"]) == 29, calls
    assert set(response["usage"]) == USAGE_KEYS, response


def test_request_validation(port: int, context_length: int):
    """Request validation 400s: the stop-string cap, the max_completion_tokens
    bound, and the logit_bias key check."""
    base = {"model": "native", "messages": [{"role": "user", "content": "hello"}]}
    status, response = json_request(
        port, "POST", "/v1/chat/completions",
        {**base, "stop": [f"s{i}" for i in range(33)]}, timeout=30)
    assert status == 400, response
    # serving_base.create_error_response: flat ErrorResponse body.
    assert response == {
        "object": "error",
        "message": "at most 32 stop strings are allowed, got 33",
        "type": "BadRequestError",
        "param": None,
        "code": 400,
    }, response
    status, response = json_request(
        port, "POST", "/v1/chat/completions",
        {**base, "max_tokens": context_length + 1}, timeout=30)
    assert status == 400, response
    assert response["message"] == (
        f"max_completion_tokens is too large: {context_length + 1}."
        f"This model supports at most {context_length} completion tokens."
    ), response
    status, response = json_request(
        port, "POST", "/v1/chat/completions",
        {**base, "max_tokens": 1, "logit_bias": {"-1": 1.0}}, timeout=30)
    assert status == 400, response
    assert response["message"].startswith("logit_bias must has keys in [0, "), response
    # /generate ValueErrors use http_server._create_error_response.
    status, response = json_request(
        port, "POST", "/generate",
        {"input_ids": [9419] * 4,
         "sampling_params": {"max_new_tokens": 1, "stop": [f"s{i}" for i in range(33)]}},
        timeout=30)
    assert status == 400, response
    assert response == {"error": {"message": "at most 32 stop strings are allowed, got 33"}}, response
    # Native-only caps were removed: 32 stop strings and n=17 are accepted by
    # the parser (the request is rejected later only if it cannot be served).
    status, response = json_request(
        port, "POST", "/v1/chat/completions",
        {**base, "max_tokens": 1, "stop": [f"s{i}" for i in range(32)], "enable_thinking": False},
        timeout=180)
    assert status == 200, response


def test_request_size_limit(port: int):
    status, response = json_request(
        port, "POST", "/generate", {"text": "x" * 5000}, timeout=10
    )
    assert status == 400, response
    # RequestValidationError handler: ErrorResponse(type=HTTPStatus phrase).
    assert "Content-Length" in response["message"] and response["type"] == "Bad Request", response


def test_malformed_http(port: int):
    with socket.create_connection((TARGET_HOST, port), timeout=10) as sock:
        sock.sendall(b"this is not HTTP\r\n\r\n")
        response = sock.recv(4096)
    assert response.startswith(b"HTTP/1.1 400 "), response


def test_overload(port: int, maximum_http_requests: int):
    holders = []
    try:
        for _ in range(maximum_http_requests):
            sock = socket.create_connection((TARGET_HOST, port), timeout=10)
            sock.sendall(
                f"POST /generate HTTP/1.1\r\nHost: {TARGET_HOST}\r\n".encode()
                + b"Content-Type: application/json\r\nContent-Length: 100\r\n\r\n{"
            )
            holders.append(sock)
        time.sleep(0.2)
        status, response = json_request(port, "GET", "/health", timeout=10)
        assert status == 200 and response["status"] == "ok", response
    finally:
        for sock in holders:
            sock.close()


def scheduler_active_requests(port: int) -> int:
    status, _, payload = request(port, "GET", "/v1/loads?include=queues", timeout=10)
    assert status == 200
    return sum(load["num_running_reqs"] + load["num_waiting_reqs"]
               + load.get("queues", {}).get("grammar", 0)
               for load in json.loads(payload)["loads"])


def test_disconnect_cancellation(port: int):
    payload = json.dumps(generation_body(tokens=256, output=1000, stream=True)).encode()
    sock = socket.create_connection((TARGET_HOST, port), timeout=10)
    sock.sendall(
        f"POST /generate HTTP/1.1\r\nHost: {TARGET_HOST}\r\n".encode()
        + b"Content-Type: application/json\r\nContent-Length: "
        + str(len(payload)).encode()
        + b"\r\n\r\n"
        + payload
    )
    sock.recv(4096)
    sock.close()
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        if scheduler_active_requests(port) == 0:
            break
        time.sleep(0.1)
    else:
        raise AssertionError("disconnected request was not cancelled")
    status, response = json_request(
        port, "POST", "/generate", generation_body(output=1), timeout=120
    )
    assert status == 200, response


def test_http_contract(port: int):
    status, body = json_request(port, "GET", "/health?probe=1")
    assert status == 200 and body["status"] == "ok", body
    status, body = json_request(port, "POST", "/health", {})
    assert status == 405 and body["object"] == "error", body

    connection = http.client.HTTPConnection(TARGET_HOST, port, timeout=10)
    connection.request(
        "POST", "/v1/completions",
        body=json.dumps({"model": "native", "prompt": "hi"}).encode(),
        headers={},
    )
    response = connection.getresponse()
    payload = json.loads(response.read())
    connection.close()
    assert response.status == 400 and payload["object"] == "error", payload

    connection = http.client.HTTPConnection(TARGET_HOST, port, timeout=10)
    connection.request(
        "POST", "/generate",
        body=json.dumps(generation_body(output=1)).encode(),
        headers={},
    )
    response = connection.getresponse()
    payload = json.loads(response.read())
    connection.close()
    assert response.status == 400 and payload["object"] == "error", payload

    status, body = json_request(
        port, "POST", "/v1/completions",
        {"model": "native", "prompt": "echo-me", "echo": True, "max_tokens": 1},
        timeout=120,
    )
    assert status == 200 and body["choices"][0]["text"].startswith("echo-me"), body
    status, body = json_request(
        port, "POST", "/v1/completions",
        {"model": "native", "prompt": [9419], "echo": True, "max_tokens": 1},
        timeout=120,
    )
    assert status == 200 and body["choices"][0]["text"], body
    status, body = json_request(
        port, "POST", "/v1/completions",
        {"model": "native", "prompt": [[9419]], "max_tokens": 1},
    )
    assert status == 400 and "batching" in body["message"], body
    status, body = json_request(
        port, "POST", "/v1/chat/completions",
        {
            "model": "native",
            "messages": [{"role": "user", "content": "hi"}],
            "task": "invalid",
            "max_tokens": 1,
        },
    )
    assert status == 400 and "task" in body["message"], body

    status, body = json_request(
        port, "PUT", "/generate", generation_body(output=1), timeout=120
    )
    assert status == 200 and len(body["output_ids"]) == 1, body
    malformed = generation_body(output=1)
    malformed["sampling_params"]["regex"] = "a\u0000b"
    status, body = json_request(port, "POST", "/generate", malformed)
    message = body.get("message", body.get("error", {}).get("message", ""))
    assert status == 400 and "NUL" in message, (status, body)


def test_core(args, *extra):
    maximum_http_requests = 4
    with running_server(
        args,
        "--max-running-requests",
        "2",
        "--max-http-requests",
        str(maximum_http_requests),
        "--max-request-bytes",
        "4096",
        *extra,
    ) as (_, port, _):
        status, body = json_request(port, "GET", "/health")
        assert status == 200 and body["status"] == "ok"
        status, body = json_request(
            port, "GET", "/health_generate", timeout=25
        )
        assert status == 200 and body["status"] == "generated", body
        test_http_contract(port)
        test_concurrent_clients(port)
        test_multiple_choices(port)
        test_sse_ordering(port)
        test_openai_cache_usage_reporting(port)
        test_tool_request(port)
        test_request_validation(port, args.context_length)
        test_request_size_limit(port)
        test_disconnect_cancellation(port)
        test_malformed_http(port)
        test_overload(port, maximum_http_requests)


def test_local_ci(args):
    # Bounded functional serving, independent of deployment model defaults.
    # The caller supplies context/KV/prefill budgets and a supported checkpoint.
    # The recurrent pool holds test_core's two running requests: with the radix
    # cache, the extra-buffer strategy and overlap scheduling, a request takes
    # five state slots (three base slots and two ping-pong tracking slots), so
    # two requests need ten. No tool-call parser is selected by default;
    # test_tool_request needs the checkpoint's (Qwen3.5: qwen3_coder).
    test_core(args, "--disable-model-defaults", "--speculative-algorithm", "none",
              "--disable-cuda-graph", "--disable-prefill-cuda-graph",
              "--max-mamba-cache-size", "10", "--random-seed", "42",
              "--tool-call-parser", "qwen3_coder")


def test_scheduler_refusals(args):
    """A request the scheduler cannot serve fails alone with an abort and
    HTTP 400 (Req.set_finish_with_abort) while the other requests run, and
    max_new_tokens is clipped to the request's length limit
    (Scheduler.init_req_max_new_tokens: max_req_len - input_len - 1, where
    max_req_len = context_length - 1 here). The context is small but above
    the 2048-token minimum some models' attention needs (Qwen4Exp's QSA)."""
    context = 4096
    small = argparse.Namespace(**{**vars(args), "context_length": context,
                                  "max_total_tokens": 8 * context})
    with running_server(small, "--max-running-requests", "4") as (_, port, _):
        def generate(sampling, tokens=32):
            return json_request(port, "POST", "/generate",
                                {"input_ids": [9419] * tokens, "sampling_params": sampling},
                                timeout=300)

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            running = pool.submit(
                generate, {"temperature": 0, "max_new_tokens": 128, "ignore_eos": True})
            status, response = generate(
                {"temperature": 0, "max_new_tokens": 4, "json_schema": "{"})
            assert status == 400, response
            assert response["error"]["message"].startswith(
                "Failed to compile json grammar: "), response
            status, response = generate(
                {"temperature": 0, "max_new_tokens": 4, "stop_token_ids": [10**9]})
            assert status == 400, response
            assert response["error"]["message"] == (
                "stop_token_ids contains an ID outside the model vocabulary"), response
            # Within the context length, at or above max_req_input_len
            # (max_req_len - 5).
            status, response = generate({"temperature": 0, "max_new_tokens": 1},
                                        tokens=context - 4)
            assert status == 400, response
            assert response["error"]["message"] == (
                f"Input length ({context - 4} tokens) exceeds the maximum allowed "
                f"length ({context - 6} tokens). Use a shorter input or enable "
                "--allow-auto-truncate."), response
            status, response = running.result()
            assert status == 200, response
            assert response["meta_info"]["completion_tokens"] == 128, response
        # The whole context requested: clipped by two tokens.
        status, response = generate(
            {"temperature": 0, "max_new_tokens": context - 32, "ignore_eos": True})
        assert status == 200, response
        assert response["meta_info"]["completion_tokens"] == context - 32 - 2, response


def test_flush_cache(args):
    """http_server.py flush_cache through the scheduler's FlushCacheReqInput:
    an idle scheduler flushes (and a cached prefix is gone), a busy one does
    not; with a timeout the flush waits for the running request
    (SchedulerFlushWrapper), refuses a second flush meanwhile, and fails once
    the timeout passes first; a bad timeout fails query validation (400)."""
    flushed = ("Cache flushed.\nPlease check backend logs for more details. "
               "(When there are running or waiting requests, the operation will not be "
               "performed.)\n")
    with running_server(args, "--max-running-requests", "4") as (_, port, _):
        def generate(tokens, output):
            return json_request(port, "POST", "/generate",
                                {"input_ids": tokens, "sampling_params": {
                                    "temperature": 0, "max_new_tokens": output,
                                    "ignore_eos": True}}, timeout=600)

        def flush(query=""):
            status, _, payload = request(port, "POST", "/flush_cache" + query, timeout=600)
            return status, payload.decode()

        # Not a multiple of the recurrent checkpoint grid: the prefill's
        # checkpoint (the last grid-aligned length) lies inside the prefix
        # a repeat of the prompt can match.
        prompt = [9419 + index % 7 for index in range(600)]
        for _ in range(2):
            status, response = generate(prompt, 1)
            assert status == 200, response
        assert response["meta_info"]["cached_tokens"] > 0, response
        assert flush() == (200, flushed)
        status, response = generate(prompt, 1)
        assert status == 200 and response["meta_info"]["cached_tokens"] == 0, response

        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            running = pool.submit(generate, [9419] * 32, 1024)
            time.sleep(1.0)
            assert flush() == (400, "Flush cache failed.\n")
            deferred = pool.submit(flush, "?timeout=600")
            time.sleep(0.5)
            assert flush("?timeout=600") == (
                400, "Another flush_cache is already in progress.")
            status, response = running.result()
            assert status == 200, response
            assert deferred.result() == (200, flushed)

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            running = pool.submit(generate, [9419] * 32, 1024)
            time.sleep(1.0)
            assert flush("?timeout=0.5") == (400, "Timed out waiting for idle state.")
            assert running.result()[0] == 200

        # RequestValidationError: http_server.py answers 400, type "Bad Request".
        for query in ("?timeout=-1", "?timeout=soon"):
            status, payload = flush(query)
            body = json.loads(payload)
            assert status == 400 and body["type"] == "Bad Request" and \
                "'timeout'" in body["message"], (status, payload)


def test_timeouts(args):
    with running_server(
        args,
        "--max-running-requests",
        "1",
        "--max-http-requests",
        "4",
        "--queue-timeout",
        "0.10",
        "--request-timeout",
        "3.0",
    ) as (_, port, _):
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
            first = executor.submit(
                json_request, port, "POST", "/generate", generation_body(output=1000), 30
            )
            time.sleep(0.05)
            second = executor.submit(
                json_request, port, "POST", "/generate", generation_body(output=1000), 30
            )
            responses = [first.result(timeout=30), second.result(timeout=30)]
        assert all(status == 503 for status, _ in responses), responses
        # tokenizer_manager raises HTTPException(503) for timeout aborts; the
        # http_server handler renders ErrorResponse(type=str(status_code)).
        assert all(body["object"] == "error" and body["type"] == "503" and body["code"] == 503
                   for _, body in responses), responses
        messages = {body["message"] for _, body in responses}
        assert "Request waiting timeout reached." in messages, messages
        assert "Request running timeout reached." in messages, messages

    with running_server(
        args,
        "--max-running-requests",
        "1",
        "--max-http-requests",
        "2",
        "--stream-idle-timeout",
        "0.01",
    ) as (_, port, _):
        status, content_type, payload = request(
            port,
            "POST",
            "/generate",
            generation_body(tokens=args.max_prefill_tokens, output=8, stream=True),
            timeout=30,
        )
        assert status == 200 and content_type.startswith("text/event-stream")
        events = parse_sse(payload)
        # A /generate stream yields the aborted output as an ordinary chunk
        # whose finish_reason carries the status (FINISH_ABORT.to_json).
        aborts = [
            event for event in events
            if isinstance(event, dict)
            and (event.get("meta_info") or {}).get("finish_reason")
            and event["meta_info"]["finish_reason"]["type"] == "abort"
        ]
        assert aborts and aborts[-1]["meta_info"]["finish_reason"] == {
            "type": "abort",
            "message": "Request stream idle timeout reached.",
            "status_code": 503,
            "err_type": None,
        }, events
        assert set(aborts[-1]["meta_info"]) >= GENERATE_META_KEYS - {"response_sent_to_client_ts"}, aborts[-1]
        assert events[-1] == "[DONE]", events


# /proc/<pid>/comm keeps only the first 15 characters of qvac_grid_rank_worker.
RANK_WORKER_COMM = "qvac_grid_rank_worker"[:15]


def descendants(root: int):
    children = {}
    for stat in Path("/proc").glob("[0-9]*/stat"):
        try:
            fields = stat.read_text().split()
            children.setdefault(int(fields[3]), []).append(int(fields[0]))
        except (OSError, ValueError, IndexError):
            continue
    result = []
    pending = [root]
    while pending:
        parent = pending.pop()
        for child in children.get(parent, []):
            result.append(child)
            pending.append(child)
    return result


def test_worker_failure(args):
    with running_server(
        args,
        "--max-running-requests",
        "2",
        "--max-http-requests",
        "4",
    ) as (process, port, log_path):
        result = {}

        def generate():
            try:
                result["response"] = json_request(
                    port, "POST", "/generate", generation_body(output=1000), 30
                )
            except Exception as error:  # A process-wide fail-fast is also bounded.
                result["error"] = repr(error)

        thread = threading.Thread(target=generate)
        thread.start()
        deadline = time.monotonic() + 15
        worker = None
        while time.monotonic() < deadline:
            for pid in descendants(process.pid):
                try:
                    command = Path(f"/proc/{pid}/comm").read_text().strip()
                except OSError:
                    continue
                if command.startswith(RANK_WORKER_COMM):
                    worker = pid
                    break
            if worker is not None:
                break
            time.sleep(0.1)
        assert worker is not None, log_path.read_text()
        ranks = []
        for pid in descendants(process.pid):
            try:
                if Path(f"/proc/{pid}/comm").read_text().strip().startswith(RANK_WORKER_COMM):
                    ranks.append(pid)
            except OSError:
                continue
        os.kill(worker, signal.SIGKILL)
        thread.join(timeout=20)
        assert not thread.is_alive(), "HTTP request hung after worker failure"
        if "response" in result:
            status, body = result["response"]
            assert status == 500 and body["object"] == "error" and body["type"] == "500", result
        # A dead scheduler process takes the server down, non-zero, with no
        # scheduler process left behind.
        try:
            exit_code = process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            raise AssertionError("server kept running after a worker failure\n" + log_path.read_text())
        assert exit_code != 0, exit_code
        assert "Received sigquit from a child process" in log_path.read_text(), log_path.read_text()
        assert "terminated by signal 9" in log_path.read_text(), log_path.read_text()
        deadline = time.monotonic() + 30
        while True:
            leftover = []
            for pid in ranks:
                try:
                    if Path(f"/proc/{pid}/comm").read_text().strip().startswith(RANK_WORKER_COMM):
                        leftover.append(pid)
                except OSError:
                    continue
            if not leftover or time.monotonic() > deadline:
                break
            time.sleep(0.05)
        assert not leftover, leftover

    with running_server(
        args, "--max-running-requests", "2", "--max-http-requests", "4"
    ) as (_, port, _):
        status, body = json_request(
            port, "POST", "/generate", generation_body(output=1), timeout=120
        )
        assert status == 200 and len(body["output_ids"]) == 1, body


def test_watchdog(args):
    # Scheduler watchdog: a forward batch that runs longer than
    # --watchdog-timeout takes the server down (the rank's SIGQUIT to the
    # server). A 50 ms timeout makes a long prefill trip it.
    with running_server(
        args, "--max-running-requests", "2", "--max-http-requests", "4",
        "--watchdog-timeout", "0.05", "--skip-server-warmup"
    ) as (process, port, log_path):
        ranks = []
        for pid in descendants(process.pid):
            try:
                if Path(f"/proc/{pid}/comm").read_text().strip().startswith(RANK_WORKER_COMM):
                    ranks.append(pid)
            except OSError:
                continue
        try:
            json_request(port, "POST", "/generate",
                         generation_body(tokens=4096, output=8), timeout=60)
        except Exception:  # the server goes down under the request
            pass
        try:
            exit_code = process.wait(timeout=60)
        except subprocess.TimeoutExpired:
            raise AssertionError("the watchdog did not take the server down\n" + log_path.read_text())
        log = log_path.read_text()
        assert exit_code != 0, exit_code
        assert "Scheduler watchdog timeout" in log and "Received sigquit from a child process" in log, log
        deadline = time.monotonic() + 30
        while True:
            leftover = []
            for pid in ranks:
                try:
                    if Path(f"/proc/{pid}/comm").read_text().strip().startswith(RANK_WORKER_COMM):
                        leftover.append(pid)
                except OSError:
                    continue
            if not leftover or time.monotonic() > deadline:
                break
            time.sleep(0.05)
        assert not leftover, leftover


def test_hicache_prewarm(args):
    goldens = Path(__file__).resolve().parents[1] / "runtime/server-warmup-goldens.json"
    fixture = json.loads(goldens.read_text())["cases"]["Qwen3_5ForConditionalGeneration"]
    first_token = fixture["prompt_token_ids"][0]
    # The real image warmup uses a media namespace. The synthetic text
    # waves must leave the unnamespaced key for the first real text request.
    key = hashlib.sha256(first_token.to_bytes(4, "little")).hexdigest()
    with tempfile.TemporaryDirectory(prefix="qvac-grid-hicache-prewarm-") as directory:
        def flush(port):
            status, _, body = request(port, "POST", "/flush_cache?timeout=60")
            assert status == 200, body

        with running_server(
            args, "--disable-model-defaults", "--max-running-requests", "4",
            "--max-mamba-cache-size", "16", "--hybrid-cache-checkpoints-level", "2",
            "--speculative-algorithm", "NEXTN", "--speculative-num-steps", "3",
            "--speculative-eagle-topk", "1", "--speculative-num-draft-tokens", "4",
            "--enable-hierarchical-cache", "--hicache-ratio", "2",
            "--hicache-storage-backend", "file", "--file-storage-path", directory,
        ) as (_, port, _):
            flush(port)
            assert not list(Path(directory).glob(f"{key}_*.bin")), "prewarm published text KV to L3"
            payload = generation_body(tokens=513, output=8)
            payload["input_ids"][0] = first_token
            for _ in range(2):
                status, result = json_request(port, "POST", "/generate", payload)
                assert status == 200 and len(result["output_ids"]) == 8, result
            flush(port)
            assert list(Path(directory).glob(f"{key}_*.bin")), "text request did not publish KV to L3"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--server", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--artifacts", required=True)
    # The GPUs the caller made visible (a CTest run), else the first four.
    parser.add_argument("--devices", default=os.environ.get("CUDA_VISIBLE_DEVICES") or "0,1,2,3")
    parser.add_argument("--tp-size", type=int, default=4)
    parser.add_argument("--ep-size", type=int, default=1)
    parser.add_argument("--scenario", choices=("local-ci", "core", "refusals", "flush", "timeouts", "worker-failure", "watchdog", "hicache-prewarm", "all"),
                        default="all")
    parser.add_argument("--context-length", type=int, default=65536)
    parser.add_argument("--max-total-tokens", type=int, default=65600)
    parser.add_argument("--max-prefill-tokens", type=int, default=4096)
    parser.add_argument("--startup-timeout", type=float, default=600)
    args = parser.parse_args()

    selected = (
        ("core", "refusals", "flush", "timeouts", "worker-failure", "watchdog")
        if args.scenario == "all"
        else (args.scenario,)
    )
    tests = {
        "local-ci": test_local_ci,
        "core": test_core,
        "refusals": test_scheduler_refusals,
        "flush": test_flush_cache,
        "timeouts": test_timeouts,
        "worker-failure": test_worker_failure,
        "watchdog": test_watchdog,
        "hicache-prewarm": test_hicache_prewarm,
    }
    for name in selected:
        started = time.monotonic()
        tests[name](args)
        print(json.dumps({"scenario": name, "status": "passed", "seconds": time.monotonic() - started}))


if __name__ == "__main__":
    main()
