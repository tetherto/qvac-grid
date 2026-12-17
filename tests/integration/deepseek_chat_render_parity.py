#!/usr/bin/env python3
"""Compare DeepSeek V4 chat prompt rendering with SGLang live (no GPU).

Every render case of deepseek_chat_recipe_corpus.py goes through the reference
OpenAIServingChat (deepseek-recipe; see deepseek_chat_recipe_golden.py) and
through this server's HTTP request parser
(``qvac_grid_http_request_prompt_dump``), for the served flags (no parsers) and
with --reasoning-parser deepseek-v4 --tool-call-parser deepseekv4. Prompt ids,
rendered text, require_reasoning, skip_special_tokens and 400 messages must
match. The CTest qvac_grid_deepseek_chat_recipe_parity checks the same cases
against the committed golden file; this tool checks a new corpus case or a
changed reference before the golden file is rewritten.

Usage (in the reference virtualenv): python deepseek_chat_render_parity.py
    --native-dump <build>/qvac_grid_http_request_prompt_dump --model CHECKPOINT
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import deepseek_chat_recipe_corpus as corpus  # noqa: E402
from deepseek_chat_recipe_golden import ENV_KEYS, SERVERS, Upstream  # noqa: E402

# Requests the reference serves that this server refuses on purpose, by
# refusal message prefix.
RECORDED_REFUSALS = (
    "tool_choice 'required' or a named function without --tool-call-parser is not supported",
)


def run_native(native_dump, model, payload, env, server, request_path):
    request_path.write_text(json.dumps(payload, ensure_ascii=False))
    process_env = {k: v for k, v in os.environ.items() if k not in ENV_KEYS}
    process_env.update(env)
    process_env["QVAC_GRID_REASONING_PARSER"] = SERVERS[server].get("reasoning_parser", "")
    process_env["QVAC_GRID_TOOL_CALL_PARSER"] = SERVERS[server].get("tool_call_parser", "")
    result = subprocess.run([native_dump, model, str(request_path)], check=True, text=True,
                            capture_output=True, env=process_env)
    return json.loads(result.stdout)


def compare(native, expected):
    """Problems of a native result against the reference (empty when equal)."""
    if "error" in expected:
        if "error" not in native:
            return [("upstream rejected", expected["message"])]
        if expected["error"] == "request" and native["error"] != expected["message"]:
            return [("400 message", native["error"], expected["message"])]
        return []
    if "error" in native:
        if native["error"].startswith(RECORDED_REFUSALS):
            return []
        return [("native rejected", native["error"])]
    problems = []
    if "input_ids" in expected:
        if native["input_ids"] != expected["input_ids"]:
            problems.append(("input_ids", native["input_ids"][:40], expected["input_ids"][:40]))
        if native["text"] != expected["text"]:
            problems.append(("text", native["text"], expected["text"]))
    elif len(native["input_ids"]) != expected["input_ids_len"]:
        problems.append(("input_ids_len", len(native["input_ids"]), expected["input_ids_len"]))
    for key in ("require_reasoning", "skip_special_tokens"):
        if native[key] != expected[key]:
            problems.append((key, native[key], expected[key]))
    return problems


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--native-dump", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--chat-corpus", help="also check the U0 47-prompt chat corpus")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    upstream = Upstream(args.model)
    cases = corpus.render_cases()
    if args.chat_corpus:
        cases += corpus.corpus_prompt_cases(json.loads(Path(args.chat_corpus).read_text()))
    failures, passed = [], 0
    with tempfile.TemporaryDirectory(prefix="deepseek-render-parity-") as directory:
        request_path = Path(directory) / "request.json"
        for name, env, payload in cases:
            for server in SERVERS:
                expected = upstream.render(server, env, payload)
                native = run_native(args.native_dump, args.model, payload, env, server,
                                    request_path)
                problems = compare(native, expected)
                if problems:
                    failures.append((f"{name}[{server}]", problems))
                else:
                    passed += 1
                    if args.verbose:
                        print(f"[ok] {name}[{server}]")
    for failure in failures:
        print("FAIL", json.dumps(failure, ensure_ascii=False)[:3000])
    print(json.dumps({"passed": passed, "failed": len(failures)}))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
