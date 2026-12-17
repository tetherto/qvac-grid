"""Text-template bytes and glm45 detector versus checkpoint/SGLang source, CPU only."""
import ast
import hashlib
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys

probe = sys.argv[1]
model = Path(os.environ.get("QVAC_GRID_TEST_GLM5_NEXT_MODEL", ""))
source = Path(os.environ.get("QVAC_GRID_TEST_UPSTREAM_SOURCE", ""))
if not (model / "chat_template.jinja").is_file() or not (source / ".git").exists():
    print("QVAC_GRID_TEST_SKIPPED: provide checkpoint and pinned SGLang source")
    raise SystemExit(77)
from transformers.utils.chat_template_utils import _compile_jinja_template
sys.path.append(str(Path(__file__).resolve().parents[2] / "tools"))
from sglang_commit import SGLANG_COMMIT  # noqa: E402

raw_template = (model / "chat_template.jinja").read_text()
template = _compile_jinja_template(raw_template)

def native(case):
    return json.loads(subprocess.check_output([probe, str(model), "--template"], input=json.dumps(case), text=True))

histories = [[], [{"role": "user", "content": "Ciao 世界"}],
    [{"role": "system", "content": "You are helpful."}, {"role": "user", "content": None}],
    [{"role": "assistant", "content": "  answer\u3000", "reasoning_content": "private"},
     {"role": "user", "content": [{"type": "text", "text": "next"}, " part"]}],
    [{"role": "user", "content": "q"}, {"role": "assistant", "content": "<think>a</think> b "}],
    [{"role": "assistant", "content": "a</think>b</think>c"}],
    [{"role": "assistant", "reasoning_content": "", "content": "<think>a</think>b"}],
    [{"role": "assistant", "content": "plain"}, {"role": "assistant", "content": "other"}],
    [{"role": "developer", "content": "ignored"}, {"role": "user", "content": "q"}]]
count = 0
for messages, effort, clear, generation in itertools.product(histories,
        ["low", "high", "max", "xhigh", "none", ""], [False, True], [False, True]):
    case = dict(messages=messages, reasoning_effort=effort, clear_thinking=clear,
                add_generation_prompt=generation)
    expected = template.render(**case)
    actual = native(case)
    assert actual == expected, (case, repr(actual), repr(expected))
    count += 1

pin = SGLANG_COMMIT
raw = subprocess.check_output(["git", "-C", str(source), "show",
    pin + ":python/sglang/srt/parser/reasoning_parser.py"], text=True)
tree = ast.parse(raw)
names = {"StreamingParseResult", "BaseReasoningFormatDetector", "Glm45Detector"}
nodes = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name in names]
env = {}
exec("from __future__ import annotations\nfrom typing import *", env)
# Preserve all detector methods from the source; only omit module imports of
# unrelated kernels/parsers. Postponed annotations avoid their type imports.
module = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)] + nodes, type_ignores=[])
exec(compile(ast.fix_missing_locations(module), "pinned-reasoning-parser", "exec"), env)
texts = ["", "plain", "<think>reason</think>answer", "<think><think>x</think>a",
    "reason<tool_call>f</tool_call>", "<think>x", "reason</think>answer",
    "reason<tool_ca", "<think></think>", "<think>x</think>a</think>b"]
parser_count = 0
for text, force, stream, previous, width, nonempty in itertools.product(texts, [False, True],
        [False, True], ["", "<think>earlier", "<think>earlier</think>"], [1, 3, 7, 128], [False, True]):
    kwargs = dict(force_reasoning=force, stream_reasoning=stream,
        continue_final_message=bool(previous), previous_content=previous, force_nonempty_content=nonempty)
    whole = env["Glm45Detector"](**kwargs).detect_and_parse(text)
    detector = env["Glm45Detector"](**kwargs)
    normal, reasoning = "", ""
    for i in range(0, len(text), width):
        delta = detector.parse_streaming_increment(text[i:i + width])
        normal += delta.normal_text
        reasoning += delta.reasoning_text
    delta = detector.finish()
    normal += delta.normal_text
    reasoning += delta.reasoning_text
    actual = native(dict(reasoning_text=text, force_reasoning=force,
        stream_reasoning=stream, previous_content=previous, chunk_size=width, force_nonempty_content=nonempty))
    assert actual == [whole.normal_text, whole.reasoning_text, normal, reasoning], (kwargs,text,width,actual,[whole.normal_text,whole.reasoning_text,normal,reasoning])
    parser_count += 1
print(f"PASS {count} template byte comparisons, {parser_count} pinned glm45 detector cases; template SHA256="
      + hashlib.sha256(raw_template.encode()).hexdigest())

# Run the reference request-normalization method unchanged, then compare both
# template bytes and actual checkpoint token IDs through the native adapter.
from tokenizers import Tokenizer
from types import SimpleNamespace
raw_chat = subprocess.check_output(["git", "-C", str(source), "show",
    pin + ":python/sglang/srt/entrypoints/openai/serving_chat.py"], text=True)
methods = [next(n for n in ast.walk(ast.parse(raw_chat))
                if isinstance(n, ast.FunctionDef) and n.name == name)
           for name in ("_handle_last_assistant_message", "_append_assistant_prefix_to_prompt_ids")]
module = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), *methods], type_ignores=[])
exec(compile(ast.fix_missing_locations(module), "pinned-serving-chat", "exec"), env)
tokenizer = Tokenizer.from_file(str(model / "tokenizer.json"))
from transformers import AutoTokenizer
env["ResponseTemplateReasoningDetector"] = type("ResponseTemplateReasoningDetector", (), {})
serving = SimpleNamespace(_reasoning_detector=None, tokenizer_manager=SimpleNamespace(
    tokenizer=AutoTokenizer.from_pretrained(model, trust_remote_code=True, local_files_only=True)))
request_count = 0
for continuation, effort, clear in itertools.product([False, True], ["low", "high", "max"], [False, True]):
    messages = [dict(role="assistant", content="<think>old</think> done"),
                dict(role="user", content="next"), dict(role="assistant", content="partial")]
    body = dict(messages=messages, continue_final_message=continuation,
        reasoning_effort="low", chat_template_kwargs=dict(reasoning_effort=effort, clear_thinking=clear))
    normalized, prefix = env["_handle_last_assistant_message"](None,
        [dict(message) for message in messages], SimpleNamespace(continue_final_message=continuation))
    expected = template.render(messages=normalized, reasoning_effort=effort,
        clear_thinking=clear, add_generation_prompt=True)
    expected_ids = tokenizer.encode(expected, add_special_tokens=False).ids
    if prefix:
        expected_ids = env["_append_assistant_prefix_to_prompt_ids"](serving, expected_ids, prefix)
    actual = json.loads(subprocess.check_output([probe, str(model)], input=json.dumps(body), text=True))
    assert actual == [expected, expected_ids, prefix or ""], (body, actual)
    request_count += 1
print(f"PASS {request_count} normalized chat prompt/tokenizer/continuation cases")

import random
corpus = ["", "1234567890123456", " 123  4567", "e\u0301 a\u0301b \u0301xy",
    "I'm I'M we're WE'RE isn't", "中文 日文かなカナ 한국어", "a\r\n\r\nb", " \t\n  ",
    "a\u00a0b\u3000c", "ⅣⅥ１２３４٥٦٧٨", "🙂! @test <think>é</think>",
    "[gMASK]<sop><|system|>Reasoning Effort: Max", "space   ", "123\n4567"]
rng = random.Random(61)
alphabet = list("abcXYZ 0123456789!?'\n\r\t中文あ") + ["é", "\u0301", "\u200d", "\u00a0", "🙂"]
corpus += ["".join(rng.choices(alphabet, k=rng.randrange(1, 80))) for _ in range(256)]
models = [model] + [Path(p) for p in os.environ.get("QVAC_GRID_TEST_TOKENIZER_REGRESSION_MODELS", "").split(":") if p]
for checkpoint in models:
    reference = Tokenizer.from_file(str(checkpoint / "tokenizer.json"))
    expected = [reference.encode(text, add_special_tokens=False).ids for text in corpus]
    actual = json.loads(subprocess.check_output([probe, str(checkpoint)],
        input=json.dumps(dict(tokenize_texts=corpus)), text=True))
    for text, got, want in zip(corpus, actual, expected, strict=True):
        assert got == want, (str(checkpoint), repr(text), got, want)
    print(f"PASS {len(corpus)} tokenizer comparisons: {checkpoint}")
