"""Checkpoint Jinja bytes and native prompt IDs; no model weights or GPU."""
import copy
import hashlib
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
sys.path.append(str(Path(__file__).resolve().parents[2] / "tools"))
from sglang_commit import SGLANG_COMMIT  # noqa: E402

PIN = SGLANG_COMMIT
models = [Path(p) for p in os.environ.get("QVAC_GRID_TEST_CHAT_TEMPLATE_MODELS", "").split(":") if p]
source = Path(os.environ.get("QVAC_GRID_TEST_UPSTREAM_SOURCE", ""))
if not models or not (source / ".git").exists():
    print("QVAC_GRID_TEST_SKIPPED: provide CHAT_TEMPLATE_MODELS and UPSTREAM_SOURCE")
    sys.exit(77)
assert subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip() == PIN
from transformers import AutoTokenizer

histories = [
    [{"role": "user", "content": "Hello 世界 <>& 'quoted'"}],
    [{"role": "system", "content": "  system\u3000"}, {"role": "user", "content": "  hi\t"}],
    [{"role": "system", "content": ""}, {"role": "user", "content": "q"}],
    [{"role": "user", "content": "q"}, {"role": "assistant", "content": "  answer\u3000", "reasoning_content": "  plan  "},
     {"role": "user", "content": "next"}],
    [{"role": "user", "content": [{"type": "text", "text": "before "}, {"type": "image_url", "image_url": {"url": "opaque"}},
                                   {"type": "text", "text": " after"}]}],
    [{"role": "user", "content": [{"type": "image", "image": "opaque"}, {"type": "image", "image": "second"}]}],
    [{"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]}],
]
tools = [{"type": "function", "function": {"name": "weather", "description": "City 世界 <>&",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}}}}]
tool_history = [{"role": "user", "content": "Weather?"}, {"role": "assistant", "content": "checking", "tool_calls": [
    {"id": "call-1", "type": "function", "function": {"name": "weather", "arguments": {"city": "Rome", "days": 2}}}]},
    {"role": "tool", "tool_call_id": "call-1", "content": " sunny "}]
cases = []
for messages, generation, kwargs in itertools.product(histories, [False, True], [
        {}, {"enable_thinking": False}, {"enable_thinking": True, "reasoning_effort": "low"},
        {"enable_thinking": True, "reasoning_effort": "medium", "preserve_thinking": False},
        {"clear_thinking": True, "reasoning_effort": "high"}, {"add_vision_id": True},
        {"enable_thinking": None}, {"enable_thinking": 0}, {"enable_thinking": "yes"}]):
    cases.append(dict(messages=messages, add_generation_prompt=generation, chat_template_kwargs=kwargs))
for messages, kwargs in itertools.product([histories[0], tool_history], [{}, {"enable_thinking": False}, {"clear_thinking": True}]):
    cases.append(dict(messages=messages, tools=tools, chat_template_kwargs=kwargs))
# Template exceptions are part of the contract too.
cases += [dict(messages=[{"role": "user", "content": "a"}, {"role": "system", "content": "late"}])]
for model in models:
    tokenizer = AutoTokenizer.from_pretrained(model, trust_remote_code=True, local_files_only=True)
    payload = "".join(json.dumps(case, ensure_ascii=False) + "\n" for case in cases)
    process = subprocess.run([sys.argv[1], str(model)], input=payload, capture_output=True, text=True, check=True)
    actual = [json.loads(line) for line in process.stdout.splitlines()]
    assert len(actual) == len(cases), (model, len(actual), len(cases), process.stderr)
    passed = errors = 0
    for case, result in zip(cases, actual):
        args = dict(case.get("chat_template_kwargs") or {})
        try:
            expected = tokenizer.apply_chat_template(copy.deepcopy(case["messages"]), tools=case.get("tools"),
                tokenize=False, add_generation_prompt=case.get("add_generation_prompt", True), **args)
        except Exception as error:
            assert "error" in result, (model, case, type(error).__name__, result)
            assert result["error"] == str(error), (model, case, result, str(error))
            errors += 1
            continue
        assert "error" not in result, (model, case, result)
        assert result["text"] == expected, (model, case, repr(result["text"]), repr(expected))
        ids = tokenizer.encode(expected, add_special_tokens=False)
        assert result["ids"] == ids, (model, case, result["ids"], ids)
        passed += 1
    raw = (model / "chat_template.jinja").read_bytes() if (model / "chat_template.jinja").exists() else tokenizer.chat_template.encode()
    print(json.dumps(dict(model=str(model), passed=passed, errors=errors, template_sha256=hashlib.sha256(raw).hexdigest(), pin=PIN)))
