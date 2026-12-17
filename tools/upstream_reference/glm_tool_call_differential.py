#!/usr/bin/env python3
"""Compare the glm45/glm47 tool-call parsers with SGLang's GLM detectors.

Usage: glm_tool_call_differential.py REFERENCE_SOURCE PROBE [--cases N] [--seed S]

REFERENCE_SOURCE is a checkout of the pinned reference revision; PROBE is
the qvac_grid_glm_tool_call_parser_smoke binary, run with --probe.
The detector modules are loaded unmodified from the checkout; only the
request protocol and environment modules they import are replaced by
minimal stand-ins. Needs pydantic, orjson, partial_json_parser, jsonschema,
referencing and, for the structural-tag cases, xgrammar.

Cases: one-shot and streaming parses of generated GLM tool-call outputs
(random chunk splits, typed and malformed arguments, several calls), the
full-assistant grammar and the strict structural tag.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import random
import subprocess
import sys
import types
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from sglang_commit import SGLANG_COMMIT  # noqa: E402


def load_reference(root: Path):
    head = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    if head != SGLANG_COMMIT:
        raise SystemExit(f"{root} is at {head}, expected {SGLANG_COMMIT}")
    import pydantic

    srt = root / "python/sglang/srt"
    for name in ["sglang", "sglang.srt", "sglang.srt.entrypoints", "sglang.srt.entrypoints.openai",
                 "sglang.srt.function_call"]:
        module = types.ModuleType(name)
        module.__path__ = []
        sys.modules[name] = module

    protocol = types.ModuleType("sglang.srt.entrypoints.openai.protocol")

    class Function(pydantic.BaseModel):
        description: str | None = None
        name: str
        parameters: dict | None = None
        strict: bool = False

    class Tool(pydantic.BaseModel):
        type: str = "function"
        function: Function

    class ToolChoiceFunction(pydantic.BaseModel):
        name: str

    class ToolChoice(pydantic.BaseModel):
        function: ToolChoiceFunction
        type: str = "function"

    protocol.Function, protocol.Tool, protocol.ToolChoice = Function, Tool, ToolChoice
    sys.modules[protocol.__name__] = protocol

    environ = types.ModuleType("sglang.srt.environ")

    class _Flag:
        def get(self):
            return False

    environ.envs = types.SimpleNamespace(SGLANG_FORWARD_UNKNOWN_TOOLS=_Flag())
    sys.modules[environ.__name__] = environ

    def load(name: str, relative: str):
        path = srt / relative
        pinned = subprocess.check_output(["git", "-C", str(root), "show", f"{SGLANG_COMMIT}:python/sglang/srt/{relative}"])
        if path.read_bytes() != pinned:
            raise SystemExit(f"modified reference source: {path}")
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        return module

    load("sglang.srt.function_call.core_types", "function_call/core_types.py")
    load("sglang.srt.function_call.utils", "function_call/utils.py")
    load("sglang.srt.function_call.base_format_detector", "function_call/base_format_detector.py")
    glm45 = load("sglang.srt.function_call.glm4_moe_detector", "function_call/glm4_moe_detector.py")
    glm47 = load("sglang.srt.function_call.glm47_moe_detector", "function_call/glm47_moe_detector.py")
    return protocol, glm45, glm47


TOOL_SETS = [
    [
        {"type": "function", "function": {"name": "get_weather", "parameters": {
            "type": "object", "properties": {
                "city": {"type": "string"}, "days": {"type": "integer"}, "metric": {"type": "boolean"},
                "lat": {"type": "number"}, "tags": {"type": "array", "items": {"type": "string"}},
                "options": {"type": "object"}, "unit": {"enum": ["c", "f"]},
                "note": {"type": ["string", "null"]}},
            "required": ["city"]}}},
        {"type": "function", "function": {"name": "search", "parameters": {
            "type": "object", "properties": {"query": {"type": "string"}, "limit": {"type": "integer"}}}}},
    ],
    [
        {"type": "function", "function": {"name": "act", "parameters": {
            "type": "object", "oneOf": [
                {"properties": {"kind": {"const": "move"}, "x": {"type": "number"}, "y": {"type": "number"}}},
                {"properties": {"kind": {"const": "say"}, "x": {"type": "string"}}}]}}},
        {"type": "function", "function": {"name": "ref", "parameters": {
            "type": "object", "$defs": {"N": {"type": "integer"}},
            "properties": {"n": {"$ref": "#/$defs/N"}, "s": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                           "v": {"allOf": [{"type": "number"}, {"minimum": 0}]}}}}},
        {"type": "function", "function": {"name": "free", "parameters": None}},
        {"type": "function", "function": {"name": "empty", "parameters": {"type": "object", "properties": {}}}},
    ],
    [
        {"type": "function", "function": {"name": "strict_tool", "strict": True, "parameters": {
            "type": "object", "properties": {"a": {"type": "string"}, "b": {"type": "integer"}},
            "required": ["a"], "additionalProperties": False}}},
        {"type": "function", "function": {"name": "loose", "parameters": {
            "type": "object", "properties": {"q": {"type": ["integer", "string"]}}}}},
    ],
]

VALUES = ["Paris", "São Paulo \"centro\"", "3", "-7", "2.5", "1e3", "true", "false", "null", "None", "True",
          "[1, 2]", "[\"a\", \"b\"]", "{\"k\": \"v\"}", "{'k': 'v'}", "'quoted'", "\"dq\"", "  spaced  ",
          "line\nbreak", "tab\there", "x</arg", "<b>", "1_000", "0x1F", "nan", "inf", "", "\\n", "{\"a\": [1, {\"b\": null}]}",
          "(1, 2)", "{1, 2}", "b'x'", "1+2j", "...", "\"unterminated", "{\"a\": 1", "日本語", "😀 ok"]


def random_call(rng: random.Random, tools, glm45: bool) -> str:
    names = [t["function"]["name"] for t in tools] + ["unknown_tool"]
    name = rng.choice(names)
    keys = []
    for tool in tools:
        if tool["function"]["name"] == name:
            params = tool["function"].get("parameters") or {}
            keys = list((params.get("properties") or {}).keys())
            for branch in params.get("oneOf", []):
                keys += [k for k in branch.get("properties", {}) if k not in keys]
    keys += ["extra"]
    sep = "\n" if glm45 else ""
    out = "<tool_call>" + (rng.choice([" ", ""]) if rng.random() < 0.1 else "") + name + sep
    for _ in range(rng.choice([0, 1, 1, 2, 2, 3, 4])):
        key = rng.choice(keys)
        value = rng.choice(VALUES)
        if rng.random() < 0.05:
            key = " " + key + " "
        out += f"<arg_key>{key}</arg_key>{sep}<arg_value>{value}</arg_value>{sep}"
    out += "</tool_call>"
    return out


def mutate(rng: random.Random, text: str) -> str:
    choice = rng.random()
    if choice < 0.06 and len(text) > 4:
        cut = rng.randrange(1, len(text))
        return text[:cut]
    if choice < 0.09:
        return text.replace("</arg_value>", "", 1)
    if choice < 0.12:
        return text.replace("<arg_key>", "<arg_key", 1)
    if choice < 0.14:
        return text.replace("\n", "\\n", 2)
    return text


def random_text(rng: random.Random, tools, glm45: bool) -> str:
    parts = []
    if rng.random() < 0.6:
        parts.append(rng.choice(["I'll check.", "Let me look that up.\n", "  ", "Sure!\n\n", "<tool", "a </tool_call> b"]))
    for _ in range(rng.choice([0, 1, 1, 1, 2, 3])):
        parts.append(random_call(rng, tools, glm45))
        if rng.random() < 0.2:
            parts.append(rng.choice(["\n", " then ", "\n\n"]))
    if rng.random() < 0.2:
        parts.append(rng.choice(["done", "\n", "<tool_ca"]))
    return mutate(rng, "".join(parts))


def random_chunks(rng: random.Random, text: str):
    chunks, at = [], 0
    while at < len(text):
        size = rng.choice([1, 1, 2, 3, 4, 6, 9, 15])
        chunks.append(text[at:at + size])
        at += size
    return chunks


def reference_parse(module, cls, tools, text):
    detector = getattr(module, cls)()
    result = detector.detect_and_parse(text, tools)
    return {"content": result.normal_text, "calls": [[c.name, c.parameters] for c in result.calls]}


def reference_stream(module, cls, tools, chunks):
    detector = getattr(module, cls)()
    deltas = []
    for chunk in chunks:
        result = detector.parse_streaming_increment(chunk, tools)
        deltas.append({"content": result.normal_text,
                       "calls": [[c.tool_index, c.name, c.parameters] for c in result.calls]})
    finish = {"content": "", "calls": []}
    arr, streamed = detector.prev_tool_call_arr, detector.streamed_args_for_tool
    if arr and streamed:
        index = len(arr) - 1
        if index < len(streamed):
            expected = arr[index].get("arguments", {})
            try:
                expected = expected if isinstance(expected, str) else json.dumps(expected, ensure_ascii=False)
            except TypeError:
                # The serving layer raises here; the parser releases nothing.
                return {"deltas": deltas, "finish": finish}
            actual = streamed[index]
            remaining = expected[len(actual):] if expected.startswith(actual) else ""
            if remaining:
                finish["calls"].append([index, None, remaining])
    return {"deltas": deltas, "finish": finish}


def normalize_delta(delta):
    # Calls with neither a name nor argument text carry nothing to a client.
    return {"content": delta["content"],
            "calls": [c for c in delta["calls"] if c[1] is not None or c[2] != ""]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("probe")
    parser.add_argument("--cases", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    logging.disable(logging.CRITICAL)
    protocol, glm45_module, glm47_module = load_reference(args.source)
    rng = random.Random(args.seed)

    requests, expected = [], []
    for case in range(args.cases):
        tools = TOOL_SETS[case % len(TOOL_SETS)]
        parser_name = "glm45" if case % 3 == 0 else "glm47"
        module, cls = (glm45_module, "Glm4MoeDetector") if parser_name == "glm45" else (glm47_module, "Glm47MoeDetector")
        text = random_text(rng, tools, parser_name == "glm45")
        tool_objects = [protocol.Tool(**t) for t in tools]
        requests.append({"op": "parse", "parser": parser_name, "tools": tools, "text": text})
        expected.append(reference_parse(module, cls, tool_objects, text))
        chunks = [text] if case % 10 == 5 else random_chunks(rng, text)
        requests.append({"op": "stream", "parser": parser_name, "tools": tools, "chunks": chunks})
        expected.append(reference_stream(module, cls, tool_objects, chunks))

    # Full-assistant grammar and strict structural tag.
    for tools in TOOL_SETS:
        tool_objects = [protocol.Tool(**t) for t in tools]
        for choice in ("auto", "required", "named"):
            for parallel in (True, False):
                for thinking in (True, False):
                    named = tools[0]["function"]["name"]
                    request = {"op": "grammar", "parser": "glm47", "tools": tools, "choice": choice,
                               "named": named, "parallel": parallel, "thinking": thinking}
                    requests.append(request)
                    if any(t.function.strict for t in tool_objects):
                        expected.append({"applies": False})
                        continue
                    functions = [t.function for t in tool_objects if choice != "named" or t.function.name == named]
                    try:
                        grammar = glm45_module.generate_glm_grammar(
                            enable_thinking=thinking, functions=functions,
                            special_tokens=glm45_module.GlmSpecialTokenConfig(), chat_template_version="glm47",
                            accommodate_chat_template=True, allow_multiple_assistant_turns=False,
                            required=choice != "auto", parallel_tool_calls=parallel)
                        expected.append({"applies": True, "grammar": grammar})
                    except Exception as error:  # noqa: BLE001
                        expected.append({"applies": True, "error": repr(error)})
    try:
        from xgrammar import get_model_structural_tag
    except Exception:  # noqa: BLE001
        get_model_structural_tag = None
        print("structural-tag cases skipped: xgrammar unavailable")
    if get_model_structural_tag is not None:
        tools = TOOL_SETS[2]
        tool_objects = [protocol.Tool(**t) for t in tools]
        for choice in ("auto", "required", "named"):
            for parallel in (True, False):
                for reasoning_tokens in ([], ["<think>", "</think>"]):
                    named = "strict_tool"
                    requests.append({"op": "tag", "parser": "glm47", "tools": tools, "choice": choice,
                                     "named": named, "parallel": parallel, "reasoning_tokens": reasoning_tokens})
                    detector = glm47_module.Glm47MoeDetector()
                    tool_choice = protocol.ToolChoice(function={"name": named}) if choice == "named" else choice
                    tag = detector.get_structural_tag(tools=tool_objects, tool_choice=tool_choice,
                                                      thinking_mode=False, parallel_tool_calls=parallel)
                    tag = json.loads(tag.model_dump_json(by_alias=True))
                    fmt = tag["format"]
                    if "excludes" in fmt:
                        fmt["excludes"] = [t for t in fmt["excludes"] if t not in reasoning_tokens]
                    expected.append({"tag": tag})

    output = subprocess.run([args.probe, "--probe"], input="".join(json.dumps(r, ensure_ascii=False) + "\n" for r in requests),
                            capture_output=True, text=True, check=True).stdout.splitlines()
    mismatches = 0
    for request, want, line in zip(requests, expected, output, strict=True):
        got = json.loads(line)
        if request["op"] == "stream":
            got = {"deltas": [normalize_delta(d) for d in got["deltas"]], "finish": normalize_delta(got["finish"])}
            want = {"deltas": [normalize_delta(d) for d in want["deltas"]], "finish": normalize_delta(want["finish"])}
        if request["op"] == "tag" and "tag" in got:
            got = {"tag": json.loads(got["tag"])}
        if request["op"] == "grammar" and "error" in want:
            ok = "error" in got
        else:
            ok = got == want
        if not ok:
            mismatches += 1
            if mismatches <= 8:
                print("MISMATCH", json.dumps(request, ensure_ascii=False))
                print("  reference:", json.dumps(want, ensure_ascii=False)[:3000])
                print("  grid:     ", json.dumps(got, ensure_ascii=False)[:3000])
    print(f"{len(requests)} cases, {mismatches} mismatches")
    sys.exit(1 if mismatches else 0)


if __name__ == "__main__":
    main()
