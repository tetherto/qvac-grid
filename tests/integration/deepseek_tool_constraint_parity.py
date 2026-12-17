#!/usr/bin/env python3
"""Compare this server's HTTP tool constraints with installed SGLang (no GPU)."""
import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from sglang.srt.entrypoints.openai.protocol import ChatCompletionRequest
from sglang.srt.function_call.function_call_parser import FunctionCallParser
from sglang.srt.function_call.utils import strip_structural_tag_excludes

sys.path.insert(0, str(Path(__file__).resolve().parent))
from deepseek_chat_recipe_golden import Upstream  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--native-dump", required=True)
    parser.add_argument("--model", required=True)
    args = parser.parse_args()
    serving = Upstream(args.model)
    rejected = 0
    payload = {
        "model": "DeepSeek-V4-Flash-0731",
        "messages": [{"role": "user", "content": "Create two explanatory tasks."}],
        "reasoning_effort": "high",
        "tools": [{"type": "function", "function": {
            "name": "task", "strict": False,
            "parameters": {"type": "object", "properties": {
                "i": {"type": "string"}, "context": {"type": "string"},
                "tasks": {"type": "array", "items": {
                    "type": "object", "properties": {
                        "task": {"type": "string"}, "id": {"type": "string"}},
                    "required": ["task", "id"]}}},
                "required": ["i", "context", "tasks"]}}}],
    }
    # A second tool without parameters exercises the strict-level PARAMETER
    # rewrite (strict=True with parameters=None).
    payload["tools"].append({"type": "function", "function": {"name": "ping"}})
    named = {"type": "function", "function": {"name": "task"}}
    cases = [(0, False, "auto"), (0, True, "auto"), (0, True, "required"), (0, True, named),
             (0, False, "required"), (0, False, named),
             (1, False, "auto"), (1, True, "auto"), (1, False, "required"), (1, False, named),
             (2, False, "auto"), (2, True, "auto"), (2, False, "required"), (2, False, named)]
    with tempfile.TemporaryDirectory(prefix="deepseek-tool-parity-") as directory:
        request_path = Path(directory) / "request.json"
        for level, strict, choice in cases:
            payload["tool_choice"] = choice
            payload["tools"][0]["function"]["strict"] = strict
            request_path.write_text(json.dumps(payload))
            os.environ["SGLANG_TOOL_STRICT_LEVEL"] = str(level)
            request = ChatCompletionRequest.model_validate(payload)
            upstream = FunctionCallParser(request.tools, "deepseekv4")
            # The native dump serves with both DeepSeek parsers (the reference
            # parser applies the deepseekv4 tag only with --tool-call-parser
            # deepseekv4), and serving_chat passes thinking_mode=False whenever
            # --reasoning-parser is configured: the ReasonerGrammarBackend owns
            # the <think> prefix.
            constraint = upstream.get_structure_constraint(request.tool_choice, thinking_mode=False)
            expected = constraint[1] if constraint else None
            if hasattr(expected, "model_dump"):
                expected = expected.model_dump()
            if isinstance(expected, str):
                expected = json.loads(expected)
            # Match serving_chat's ownership rule after constructing the tag:
            # the configured reasoning detector owns its think markers.
            strip_structural_tag_excludes(expected, ("<think>", "</think>"))
            result = subprocess.run([args.native_dump, args.model, str(request_path)],
                                    check=True, text=True, capture_output=True,
                                    env={**os.environ, "SGLANG_TOOL_STRICT_LEVEL": str(level),
                                         "QVAC_GRID_REASONING_PARSER": "deepseek-v4",
                                         "QVAC_GRID_TOOL_CALL_PARSER": "deepseekv4"})
            native = json.loads(result.stdout)
            # deepseek-recipe refuses some tool sets (a strict tool next to a
            # non-strict one) before any constraint is built: both must refuse.
            served = serving.render("parsers", {"SGLANG_TOOL_STRICT_LEVEL": str(level)}, payload)
            if "error" in served:
                assert native.get("error") == served["message"], (level, strict, choice, native, served)
                rejected += 1
                continue
            native = native["constraint"]
            assert native == expected, (level, strict, choice, native, expected)
            # Mapping equality alone does not verify property declaration order.
            assert json.dumps(native, ensure_ascii=False) == json.dumps(expected, ensure_ascii=False), (
                "schema/grammar order differs", level, strict, choice)
    print(json.dumps({"passed": True, "cases": len(cases), "rejected_by_both": rejected}))


if __name__ == "__main__":
    main()
