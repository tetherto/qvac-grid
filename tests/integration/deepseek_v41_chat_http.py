#!/usr/bin/env python3
"""V4.1 chat/parser HTTP contract against an externally launched TP8 server."""
import concurrent.futures
import json
import math
import os
import threading
from pathlib import Path
import urllib.error
import urllib.request


def main():
    url = os.environ.get("QVAC_GRID_TEST_V41_HTTP_URL")
    mode = os.environ.get("QVAC_GRID_TEST_V41_CHAT_PARSERS")
    if not url or mode not in ("default", "both"):
        return 77
    for name in ("QVAC_GRID_TEST_V41_CHAT_TEXT", "QVAC_GRID_TEST_V41_HTTP_RESUME"):
        if os.environ.get(name) and not Path(os.environ[name]).is_file():
            return 77
    destination = os.environ.get("QVAC_GRID_TEST_V41_HTTP_OUTPUT")
    records = []
    lock = threading.Lock()
    resume = os.environ.get("QVAC_GRID_TEST_V41_HTTP_RESUME")
    cached = {row["label"]: row for row in json.loads(Path(resume).read_text())} if resume else {}
    with urllib.request.urlopen(url.rstrip("/") + "/v1/models", timeout=30) as response:
        model_name = json.load(response)["data"][0]["id"]

    def request(label, path, payload, status=200):
        payload = {**payload, "model": model_name}
        req = urllib.request.Request(url.rstrip("/") + path, data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
        if label in cached:
            row = cached[label]
            assert row["payload"] == payload and row["path"] == path, row
            raw, actual_status = row["raw"], row["status"]
        else:
            try:
                response = urllib.request.urlopen(req, timeout=300)
            except urllib.error.HTTPError as error:
                response = error
            raw, actual_status = response.read().decode(), response.status
            row = {"label": label, "path": path, "payload": payload, "status": actual_status, "raw": raw}
        with lock:
            records.append(row)
            if destination:
                Path(destination).write_text(json.dumps(records, indent=2))
        assert actual_status == status, row
        if status != 200:
            error = json.loads(raw)
            assert error.get("object") == "error" and error.get("message"), row
            return
        if payload.get("stream"):
            assert "data: [DONE]" in raw, row
            values = [json.loads(line[6:]) for line in raw.splitlines()
                      if line.startswith("data: ") and line != "data: [DONE]"]
            assert values and any(x.get("choices") for x in values), row
            assert any(c.get("finish_reason") is not None for x in values for c in x.get("choices", [])), row
            return values
        value = json.loads(raw)
        assert value["choices"] and value["usage"]["prompt_tokens"] > 0, row
        assert value["usage"]["completion_tokens"] > 0, row
        assert value["usage"]["total_tokens"] == value["usage"]["prompt_tokens"] + value["usage"]["completion_tokens"], row
        return value

    def chat(**changes):
        # Thinking is the server default; the short requests here opt out.
        return {"model": "default", "messages": [{"role": "user", "content": "Say hello."}],
                "temperature": 0, "max_tokens": 16, "chat_template_kwargs": {"thinking": False}, **changes}

    plain = request("plain-chat", "/v1/chat/completions", chat())
    assert isinstance(plain["choices"][0]["message"]["content"], str)
    # A request that does not choose thinks, as with thinking or its alias
    # enable_thinking set; the thinking prompt carries the effort prefix.
    prompt_tokens = {}
    for label, kwargs in (("default-thinking", None), ("alias-thinking-on", {"enable_thinking": True}),
                          ("alias-thinking-off", {"enable_thinking": False}),
                          ("alias-under-thinking", {"thinking": False, "enable_thinking": True}),
                          ("effort-none", None)):
        payload = chat(max_tokens=4)
        del payload["chat_template_kwargs"]
        if kwargs is not None:
            payload["chat_template_kwargs"] = kwargs
        if label == "effort-none":
            payload["reasoning_effort"] = "none"
        prompt_tokens[label] = request(label, "/v1/chat/completions", payload)["usage"]["prompt_tokens"]
    assert prompt_tokens["default-thinking"] == prompt_tokens["alias-thinking-on"] > plain["usage"]["prompt_tokens"], prompt_tokens
    for label in ("alias-thinking-off", "alias-under-thinking", "effort-none"):
        assert prompt_tokens[label] == plain["usage"]["prompt_tokens"], prompt_tokens
    request("thinking-budget", "/v1/chat/completions", chat(
        chat_template_kwargs={"thinking": True, "reasoning_effort": 25}))
    request("thinking-stream", "/v1/chat/completions", chat(
        stream=True, chat_template_kwargs={"thinking": True}))
    request("chat-stream", "/v1/chat/completions", chat(stream=True))
    request("multiturn-inline-system", "/v1/chat/completions", chat(messages=[
        {"role": "user", "content": "Hello"}, {"role": "assistant", "content": "Hi"},
        {"role": "system", "content": "Be brief."}, {"role": "user", "content": "How are you?"}]))
    n2 = request("chat-n2", "/v1/chat/completions", chat(n=2, max_tokens=4))
    assert len(n2["choices"]) == 2, n2
    lp = request("chat-logprobs", "/v1/chat/completions", chat(logprobs=True, top_logprobs=3))
    content = lp["choices"][0]["logprobs"]["content"]
    assert content and all(math.isfinite(x["logprob"]) and len(x["top_logprobs"]) == 3 for x in content)
    completion = request("text-completion-logprobs", "/v1/completions", {
        "model": "default", "prompt": "A short explanation of a radix cache:",
        "max_tokens": 8, "temperature": 0, "logprobs": 3})
    assert all(math.isfinite(x) for x in completion["choices"][0]["logprobs"]["token_logprobs"])
    request("empty-messages", "/v1/chat/completions", chat(messages=[]), 400)
    request("boolean-budget", "/v1/chat/completions", chat(
        chat_template_kwargs={"thinking": True, "reasoning_effort": True}), 400)
    request("unsupported-media", "/v1/chat/completions", chat(messages=[{
        "role": "user", "content": [{"type": "image_url", "image_url": {"url": "http://invalid/image"}}]}]), 400)
    if source := os.environ.get("QVAC_GRID_TEST_V41_CHAT_TEXT"):
        long_prompt = Path(source).read_text()
        request("chunked-chat", "/v1/chat/completions", chat(messages=[{"role": "user", "content": long_prompt}], max_tokens=8))
    # A named, empty-schema function forces a small, complete DSML call. Its
    # grammar and response parser both run in the serving process here.
    if mode == "both":
        tools = [{"type": "function", "function": {"name": "ping", "strict": True,
                  "parameters": {"type": "object", "properties": {}, "additionalProperties": False}}}]
        named = chat(messages=[{"role": "user", "content": "Call ping now."}], tools=tools,
                     tool_choice={"type": "function", "function": {"name": "ping"}}, max_tokens=64)
        result = request("named-tool", "/v1/chat/completions", named)
        calls = result["choices"][0]["message"]["tool_calls"]
        assert len(calls) == 1 and calls[0]["function"]["name"] == "ping" and json.loads(calls[0]["function"]["arguments"]) == {}, result
        stream = request("named-tool-stream", "/v1/chat/completions", {**named, "stream": True})
        calls = [call for event in stream for choice in event.get("choices", [])
                 for call in choice.get("delta", {}).get("tool_calls", [])]
        assert calls and any(call["function"].get("name") == "ping" for call in calls), stream
        arguments = "".join(call["function"].get("arguments", "") for call in calls)
        assert json.loads(arguments) == {}, stream
        required = request("required-tool", "/v1/chat/completions", {**named, "tool_choice": "required", "parallel_tool_calls": False})
        calls = required["choices"][0]["message"]["tool_calls"]
        assert len(calls) == 1 and calls[0]["function"]["name"] == "ping" and json.loads(calls[0]["function"]["arguments"]) == {}, required
        assert required["choices"][0]["finish_reason"] == "tool_calls", required
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        for future in [pool.submit(request, "concurrent-chat-" + str(i), "/v1/chat/completions",
                                  chat(messages=[{"role": "user", "content": f"Say {i}."}], max_tokens=8)) for i in range(3)]:
            future.result()
    print(json.dumps({"passed": True, "mode": mode, "requests": len(records)}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
