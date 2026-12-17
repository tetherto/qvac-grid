#!/usr/bin/env python3
"""Verify that a normal DeepSeek chat turn ends on the checkpoint EOS."""

from __future__ import annotations

import argparse
import json
import urllib.request


def send(url: str, stream: bool) -> dict:
    payload = json.dumps(
        {
            "model": "DeepSeek-V4-Flash-0731",
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 256,
            "stream": stream,
        }
    ).encode()
    request = urllib.request.Request(
        url, data=payload, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=45) as response:
        if not stream:
            result = json.load(response)
            assert result["choices"][0]["finish_reason"] == "stop", result
            assert result["usage"]["completion_tokens"] < 256, result
            return {"finish_reason": "stop", "usage": result["usage"]}

        finish_reason = None
        chunks = 0
        for line in response:
            if not line.startswith(b"data: "):
                continue
            data = line[6:].strip()
            if data == b"[DONE]":
                break
            event = json.loads(data)
            chunks += 1
            finish_reason = event["choices"][0]["finish_reason"] or finish_reason
        assert finish_reason == "stop", finish_reason
        assert chunks > 1, chunks
        return {"finish_reason": finish_reason, "chunks": chunks}


def send_two_turn_tool_stream(url: str) -> dict:
    payload = json.dumps(
        {
            "model": "DeepSeek-V4-Flash-0731",
            "messages": [
                {"role": "user", "content": "hello"},
                {"role": "assistant", "content": "Hello!"},
                {"role": "user", "content": "Describe how radix cache works."},
            ],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "description": "Get current weather in a city",
                        "parameters": {
                            "type": "object",
                            "properties": {"city": {"type": "string"}},
                            "required": ["city"],
                        },
                    },
                }
            ],
            "max_tokens": 2048,
            "temperature": 0,
            "stream": True,
        }
    ).encode()
    request = urllib.request.Request(
        url, data=payload, headers={"Content-Type": "application/json"}
    )
    visible_before_finish = 0
    reasoning_chars = 0
    content_chars = 0
    finish_reason = None
    with urllib.request.urlopen(request, timeout=90) as response:
        for line in response:
            if not line.startswith(b"data: "):
                continue
            data = line[6:].strip()
            if data == b"[DONE]":
                break
            choice = json.loads(data)["choices"][0]
            reasoning_chars += len(choice["delta"].get("reasoning_content") or "")
            content_chars += len(choice["delta"].get("content") or "")
            if not choice["finish_reason"] and (
                choice["delta"].get("reasoning_content")
                or choice["delta"].get("content")
            ):
                visible_before_finish += 1
            finish_reason = choice["finish_reason"] or finish_reason
    assert visible_before_finish > 0, "tool-enabled response was buffered until finish"
    assert finish_reason in {"stop", "length", "tool_calls"}, finish_reason
    return {
        "visible_chunks_before_finish": visible_before_finish,
        "reasoning_chars": reasoning_chars,
        "content_chars": content_chars,
        "finish_reason": finish_reason,
    }


def send_two_turn_text(url: str) -> dict:
    payload = json.dumps(
        {
            "model": "DeepSeek-V4-Flash-0731",
            "messages": [
                {"role": "user", "content": "hello"},
                {"role": "assistant", "content": "Hello!"},
                {"role": "user", "content": "Describe how radix cache works."},
            ],
            "max_tokens": 2048,
            "temperature": 0,
        }
    ).encode()
    request = urllib.request.Request(
        url, data=payload, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=90) as response:
        result = json.load(response)
    choice = result["choices"][0]
    assert choice["finish_reason"] in {"stop", "length"}, choice["finish_reason"]
    assert choice["message"]["content"], "second chat turn has no answer"
    return {
        "finish_reason": choice["finish_reason"],
        "usage": result["usage"],
    }


def send_named_tool(url: str, stream: bool) -> dict:
    payload = json.dumps(
        {
            "model": "DeepSeek-V4-Flash-0731",
            "messages": [{"role": "user", "content": "Use get_weather for Rome."}],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "description": "Get weather in a city",
                        "parameters": {
                            "type": "object",
                            "properties": {"city": {"type": "string"}},
                            "required": ["city"],
                        },
                    },
                }
            ],
            "tool_choice": {"type": "function", "function": {"name": "get_weather"}},
            "enable_thinking": False,
            "temperature": 0,
            "max_tokens": 256,
            "stream": stream,
        }
    ).encode()
    request = urllib.request.Request(
        url, data=payload, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=90) as response:
        if not stream:
            choice = json.load(response)["choices"][0]
            assert choice["finish_reason"] == "tool_calls", choice
            call = choice["message"]["tool_calls"][0]["function"]
            assert call["name"] == "get_weather", call
            assert json.loads(call["arguments"])["city"] == "Rome", call
            return {"finish_reason": choice["finish_reason"], "name": call["name"]}

        name = None
        arguments = ""
        finish_reason = None
        for line in response:
            if not line.startswith(b"data: "):
                continue
            data = line[6:].strip()
            if data == b"[DONE]":
                break
            choice = json.loads(data)["choices"][0]
            for call in choice["delta"].get("tool_calls") or []:
                function = call["function"]
                name = function.get("name") or name
                arguments += function.get("arguments") or ""
            finish_reason = choice["finish_reason"] or finish_reason
        assert finish_reason == "tool_calls", finish_reason
        assert name == "get_weather", name
        assert json.loads(arguments)["city"] == "Rome", arguments
        return {"finish_reason": finish_reason, "name": name}


def send_auto_tool_default_thinking(url: str, logprobs: bool = False) -> dict:
    payload = json.dumps(
        {
            "model": "DeepSeek-V4-Flash-0731",
            "messages": [
                {"role": "user", "content": "Use get_weather for Rome."}
            ],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "description": "Get weather in a city",
                        "parameters": {
                            "type": "object",
                            "properties": {"city": {"type": "string"}},
                            "required": ["city"],
                        },
                    },
                }
            ],
            "tool_choice": "auto",
            "temperature": 0,
            "max_tokens": 256,
            "logprobs": logprobs,
        }
    ).encode()
    request = urllib.request.Request(
        url, data=payload, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=90) as response:
        result = json.load(response)
    choice = result["choices"][0]
    assert choice["finish_reason"] == "tool_calls", choice
    call = choice["message"]["tool_calls"][0]["function"]
    assert call["name"] == "get_weather", call
    assert json.loads(call["arguments"])["city"] == "Rome", call
    if logprobs:
        # Logprobs disables DSpark and exercises ordinary target decode.
        # The accepted DSpark path produces 45 tokens for this exact prompt.
        assert result["usage"]["completion_tokens"] == 45, result["usage"]
    return {"finish_reason": choice["finish_reason"], "name": call["name"]}


def send_auto_hub_stream(url: str) -> dict:
    """Exercise the non-strict auto-tool path used by OMP without invoking a tool."""
    payload = json.dumps(
        {
            "model": "DeepSeek-V4-Flash-0731",
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Call hub with op wait, for ready, name "
                        "QuantumExplainer, timeout 60."
                    ),
                }
            ],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "hub",
                        "description": "Wait for a named task",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "op": {"type": "string"},
                                "for": {"type": "string"},
                                "name": {"type": "string"},
                                "timeout": {"type": "integer"},
                            },
                            "required": ["op", "for", "name", "timeout"],
                        },
                    },
                }
            ],
            "tool_choice": "auto",
            "temperature": 0,
            "max_tokens": 300,
            "stream": True,
        }
    ).encode()
    request = urllib.request.Request(
        url, data=payload, headers={"Content-Type": "application/json"}
    )
    content = ""
    function_name = None
    arguments = ""
    finish_reason = None
    with urllib.request.urlopen(request, timeout=120) as response:
        for line in response:
            if not line.startswith(b"data: "):
                continue
            data = line[6:].strip()
            if data == b"[DONE]":
                break
            choice = json.loads(data)["choices"][0]
            content += choice["delta"].get("content") or ""
            for call in choice["delta"].get("tool_calls") or []:
                function = call["function"]
                function_name = function.get("name") or function_name
                arguments += function.get("arguments") or ""
            finish_reason = choice["finish_reason"] or finish_reason
    assert "<｜DSML｜" not in content, content
    assert finish_reason == "tool_calls", finish_reason
    assert function_name == "hub", function_name
    assert json.loads(arguments) == {
        "op": "wait",
        "for": "ready",
        "name": "QuantumExplainer",
        "timeout": 60,
    }, arguments
    return {"finish_reason": finish_reason, "name": function_name}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:30000/v1/chat/completions")
    args = parser.parse_args()
    print(
        json.dumps(
            {
                "nonstream": send(args.url, False),
                "stream": send(args.url, True),
                "two_turn_text": send_two_turn_text(args.url),
                "two_turn_tool_stream": send_two_turn_tool_stream(args.url),
                "named_tool": send_named_tool(args.url, False),
                "named_tool_stream": send_named_tool(args.url, True),
                "auto_tool_default_thinking": send_auto_tool_default_thinking(
                    args.url
                ),
                "auto_tool_target_only": [
                    send_auto_tool_default_thinking(args.url, logprobs=True)
                    for _ in range(3)
                ],
                "auto_hub_stream": send_auto_hub_stream(args.url),
            }
        )
    )


if __name__ == "__main__":
    main()
