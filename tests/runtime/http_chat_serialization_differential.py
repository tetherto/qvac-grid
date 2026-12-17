#!/usr/bin/env python3
"""Compare production C++ serializers with SGLang's protocol/SSE classes.

Set QVAC_GRID_TEST_UPSTREAM_SOURCE to the reference checkout and pass the native
http_chat_serialization_smoke executable. Requires pydantic v2 and msgspec.
Only the protocol classes and their transitive class dependencies are executed
from the unmodified reference AST, avoiding GPU/model imports on CPU test hosts.
"""
from __future__ import annotations

import ast
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import typing
import types
sys.path.append(str(Path(__file__).resolve().parents[2] / "tools"))
from sglang_commit import SGLANG_COMMIT  # noqa: E402

PIN = SGLANG_COMMIT


def main() -> int:
    root = os.environ.get("QVAC_GRID_TEST_UPSTREAM_SOURCE")
    if not root or not Path(root).is_dir():
        print("QVAC_GRID_TEST_SKIPPED: set QVAC_GRID_TEST_UPSTREAM_SOURCE")
        return 0
    try:
        import msgspec  # noqa: F401
        import pydantic
        from pydantic import model_serializer  # noqa: F401
    except ImportError:
        print("QVAC_GRID_TEST_SKIPPED: pydantic v2 and msgspec required")
        return 0
    revision = subprocess.check_output(
        ["git", "-C", root, "rev-parse", "HEAD"], text=True).strip()
    if revision != PIN:
        raise RuntimeError(f"expected upstream {PIN}, got {revision}")
    relative = "python/sglang/srt/entrypoints/openai/"
    protocol = Path(root) / relative / "protocol.py"
    sse_path = Path(root) / relative / "sse_utils.py"
    for path in (protocol, sse_path):
        pinned = subprocess.check_output(
            ["git", "-C", root, "show", f"{PIN}:{path.relative_to(root)}"])
        if path.read_bytes() != pinned:
            raise RuntimeError(f"modified upstream reference: {path}")

    tree = ast.parse(protocol.read_text())
    # Classes and the module-level helpers they call (the stream-delta
    # serialization context check, for example).
    classes = {node.name: node for node in tree.body
               if isinstance(node, (ast.ClassDef, ast.FunctionDef))}
    selected = {"ChatMessage", "ChatCompletionResponseStreamChoice", "CompletionStreamResponse", "UsageInfo", "Tool"}
    while True:
        dependencies = {n.id for name in selected for n in ast.walk(classes[name])
                        if isinstance(n, ast.Name) and n.id in classes}
        if dependencies <= selected:
            break
        selected |= dependencies
    namespace = dict(vars(typing), **{key: getattr(pydantic, key) for key in
                     ("BaseModel", "Field", "SerializationInfo", "model_serializer",
                      "model_validator")}, time=time)
    protocol_module = types.ModuleType("upstream_protocol_cpu")
    protocol_module.__dict__.update(namespace)
    namespace = protocol_module.__dict__
    sys.modules[protocol_module.__name__] = protocol_module
    module = ast.Module(body=[node for node in tree.body
                            if isinstance(node, (ast.ClassDef, ast.FunctionDef))
                            and node.name in selected],
                        type_ignores=[])
    exec(compile(module, str(protocol), "exec"), namespace)
    spec = importlib.util.spec_from_file_location("upstream_sse_cpu", sse_path)
    sse = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = sse
    spec.loader.exec_module(sse)

    def cls(class_name, **fields):
        return namespace[class_name](**fields)

    expected = {"message": cls("ChatMessage", role="assistant", content="Hello!").model_dump()}
    tool_inputs = [
        {"type":"function","function":{"name":"get_weather","description":"Weather for a city","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}},
        {"function":{"name":"weather"}},
        {"function":{"parameters":{},"name":"weather","description":None,"strict":None}},
        {"function":{"strict":False,"name":"weather","description":"Café"}},
        {"function":{"name":"weather","strict":True,"defer_loading":None},"defer_loading":True},
        {"function":{"defer_loading":False,"name":"weather"},"defer_loading":True},
        {"function":{"unknown":"ignored","name":"weather","parameters":{"z":1,"a":2}}},
        {"defer_loading":False,"function":{"defer_loading":None,"parameters":None,"strict":None,"name":"weather"}},
        {"defer_loading":False,"function":{"defer_loading":True,"name":"weather","strict":False}},
        {"function":{"parameters":{"type":"object","properties":{"z":{"type":"string"},"a":{"type":"integer"}}},"strict":True,"description":"Météo","name":"weather"},"defer_loading":True}]
    for i, payload in enumerate(tool_inputs):
        tool = cls("Tool", **payload)
        expected[f"tool_function_{i}"] = json.dumps(tool.function.model_dump(), ensure_ascii=False)
        expected[f"tool_wrapper_{i}"] = json.dumps(tool.model_dump(), ensure_ascii=False)
    # The finish reasons live in req_types.py; Req stays in schedule_batch.py.
    finish_path = "python/sglang/srt/managers/req_types.py"
    finish_tree = ast.parse(subprocess.check_output(["git", "-C", root, "show", f"{PIN}:{finish_path}"]))
    finish_ns = {}
    exec(compile(ast.Module(body=[n for n in finish_tree.body if isinstance(n, ast.ClassDef)
                                 and n.name in ("BaseFinishReason", "FINISH_ABORT")],
                            type_ignores=[]), finish_path, "exec"), finish_ns)
    expected["grammar_abort"] = finish_ns["FINISH_ABORT"](
        "Grammar accept_token failed: invalid token", 500, "InternalServerError").to_json()
    req_path = "python/sglang/srt/managers/schedule_batch.py"
    req_tree = ast.parse(subprocess.check_output(["git", "-C", root, "show", f"{PIN}:{req_path}"]))
    req_cls = next(n for n in req_tree.body if isinstance(n, ast.ClassDef) and n.name == "Req")
    predicate = next(n for n in req_cls.body if isinstance(n, ast.FunctionDef)
                     and n.name == "check_match_stop_str_prefix")
    stop_ns = {}
    exec(compile(ast.Module(body=[predicate], type_ignores=[]), req_path, "exec"), stop_ns)
    for i, text in enumerate(("", " ", " 5", " 5,", " 5, ", " 5, 6", " 5, 6, 1", "é", "é🙂", "hello")):
        req = types.SimpleNamespace(sampling_params=types.SimpleNamespace(stop_strs=[", 1", "é🙂", ""]),
                                    tail_str=lambda: text)
        for finished in (False, True):
            expected[f"stream_due_{i}_{int(finished)}"] = finished or not stop_ns["check_match_stop_str_prefix"](req)
    calls = [cls("ToolCall", id="CALL", index=i,
                 function=cls("FunctionResponse", name=name, arguments="{}"))
             for i, name in enumerate(("get_weather", "get_weather", "unknown_tool"))]
    expected["message_tools"] = cls("ChatMessage", role="assistant", content="Hello!",
                                     tool_calls=calls).model_dump()
    for index in (0, 2):
        for name, fields in (("role", dict(role="assistant", content="")),
                             ("content", dict(content="Hello!")),
                             ("reasoning", dict(reasoning_content="Let me think.")),
                             ("finish", dict(finish_reason="length"))):
            expected[f"{index}_{name}"] = json.loads(sse.build_sse_content(
                chunk_id="u2-chat", created=1700000000, model="model", index=index,
                **fields)[6:])
        for name, delta in (("tool_content", cls("DeltaMessage", content="Sure.")),
                             ("tool", cls("DeltaMessage", tool_calls=[calls[1]]))):
            choice = cls("ChatCompletionResponseStreamChoice", index=index, delta=delta)
            expected[f"{index}_{name}"] = dict(id="u2-chat", object="chat.completion.chunk",
                created=1700000000, model="model", choices=[choice.model_dump()], usage=None)
    expected["usage"] = dict(id="u2-chat", object="chat.completion.chunk", created=1700000000,
        model="model", choices=[], usage=cls("UsageInfo", prompt_tokens=5, completion_tokens=3,
        total_tokens=8, reasoning_tokens=2,
        completion_tokens_details=cls("CompletionTokensDetails", reasoning_tokens=2)).model_dump())

    for report in (False, True):
        for omit in (False, True):
            for reasoning in (0, 2):
                expected[f"usage_{int(report)}_{int(omit)}_{reasoning}"] = cls(
                    "UsageInfo", prompt_tokens=5, completion_tokens=3, total_tokens=8,
                    reasoning_tokens=reasoning,
                    prompt_tokens_details=cls("PromptTokensDetails", cached_tokens=0) if report else None,
                    completion_tokens_details=cls("CompletionTokensDetails", reasoning_tokens=reasoning)
                    if reasoning else None).model_dump(exclude_none=omit)
    # Execute the reference cache-detail helper and usage processor, rather
    # than restating their policy in the expected JSON.
    usage_path = relative + "usage_processor.py"
    usage_tree = ast.parse(subprocess.check_output(["git", "-C", root, "show", f"{PIN}:{usage_path}"]))
    usage_ns = dict(namespace)
    exec(compile(ast.Module(body=[node for node in usage_tree.body
        if isinstance(node, ast.ClassDef) and node.name == "UsageProcessor"],
        type_ignores=[]), usage_path, "exec"), usage_ns)
    processor = usage_ns["UsageProcessor"]
    chat_path = relative + "serving_chat.py"
    chat_tree = ast.parse(subprocess.check_output(["git", "-C", root, "show", f"{PIN}:{chat_path}"]))
    helper = next(node for node in ast.walk(chat_tree) if isinstance(node, ast.FunctionDef)
                  and node.name == "_continuous_usage_cached_details")
    cache_ns = dict(namespace)
    exec(compile(ast.Module(body=[helper], type_ignores=[]), chat_path, "exec"), cache_ns)
    utils_path = Path(root) / relative / "utils.py"
    for report in (False, True):
        for cached in (0, 2):
            for reasoning in (0, 2):
                name = f"continuous_{int(report)}_{cached}_{reasoning}"
                fields = dict(prompt_tokens=5, completion_tokens=3, total_tokens=8,
                              reasoning_tokens=reasoning,
                              completion_tokens_details=cls("CompletionTokensDetails", reasoning_tokens=reasoning)
                              if reasoning else None)
                cache_ns["get_serving"] = lambda: types.SimpleNamespace(enable_cache_report=report)
                details = cache_ns["_continuous_usage_cached_details"](None,
                    {"meta_info": {"cached_tokens": cached}})
                usage = processor.calculate_token_usage(5, 3, reasoning, details).model_dump()
                expected[name] = json.loads(sse.build_sse_content(
                    chunk_id="u2-chat", created=1700000000, model="model", index=0,
                    content="Hello!", usage=usage)[6:])
                choice = cls("ChatCompletionResponseStreamChoice", index=0,
                             delta=cls("DeltaMessage", content="Hello!"))
                expected[name + "_tool"] = dict(id="u2-chat", object="chat.completion.chunk",
                    created=1700000000, model="model", choices=[choice.model_dump()], usage=usage)
                expected[name + "_completion"] = cls("CompletionStreamResponse",
                    id="u2-chat", created=1700000000, model="model", object="text_completion",
                    choices=[dict(index=0, text="Hello!", logprobs=None, finish_reason=None, matched_stop=None)],
                    usage=cls("UsageInfo", **fields)).model_dump()
    pinned_utils = subprocess.check_output(["git", "-C", root, "show",
                                           f"{PIN}:{utils_path.relative_to(root)}"])
    utils_tree = ast.parse(pinned_utils)
    names = {"_build_byte_decoder", "_is_byte_level_tokenizer", "token_id_to_bytes"}
    functions = ast.Module(body=[n for n in utils_tree.body
                                if isinstance(n, ast.FunctionDef) and n.name in names],
                           type_ignores=[])
    byte_ns = {"_BYTE_DECODER": {}, "_BYTE_LEVEL_TOKENIZERS": set()}
    exec(compile(functions, str(utils_path), "exec"), byte_ns)
    encoder = {v: k for k, v in byte_ns["_build_byte_decoder"]().items()}
    for name, raw in (("fragment", bytes([228, 189])), ("complete", "é".encode())):
        tokenizer = types.SimpleNamespace(is_byte_level=True,
            convert_ids_to_tokens=lambda token_id: "".join(encoder[b] for b in raw))
        expected[name + "_bytes"] = byte_ns["token_id_to_bytes"](tokenizer, 0)
    expected["fragment_text"] = bytes([228, 189]).decode(errors="replace")

    # Execute the reference sampling_seed verification block.
    sampling_path = "python/sglang/srt/sampling/sampling_params.py"
    sampling_tree = ast.parse(subprocess.check_output(
        ["git", "-C", root, "show", f"{PIN}:{sampling_path}"]))
    sampling_class = next(n for n in sampling_tree.body
                          if isinstance(n, ast.ClassDef) and n.name == "SamplingParams")
    verify = next(n for n in sampling_class.body
                  if isinstance(n, ast.FunctionDef) and n.name == "verify")
    seed_check = next(n for n in verify.body if isinstance(n, ast.If)
                      and ast.unparse(n.test) == "self.sampling_seed is not None")
    seed_code = compile(ast.Module(body=[seed_check], type_ignores=[]), sampling_path, "exec")
    for literal in ("null", "0", "42", "-1", "9007199254740993", "-9223372036854775808",
                    "9223372036854775807", "9223372036854775808", "-9223372036854775809",
                    "1.0", "1.5", '\"42\"', "true", "false", "[]", "{}"):
        seed = json.loads(literal)
        try:
            exec(seed_code, {"self": types.SimpleNamespace(sampling_seed=seed)})
            expected["seed_" + literal] = str(seed & ((1 << 64) - 1)) if seed is not None else None
        except ValueError:
            expected["seed_" + literal] = False

    # The immutable-weight path: no update events, one current span.
    weight_path = Path(root) / "python/sglang/srt/utils/weight_versions.py"
    weight_source = subprocess.check_output(["git", "-C", root, "show",
                                            f"{PIN}:{weight_path.relative_to(root)}"])
    if weight_path.read_bytes() != weight_source:
        raise RuntimeError("modified upstream weight_versions reference")
    weight_tree = ast.parse(weight_source)
    weight_names = {"WeightVersionSpan", "compute_weight_version_spans",
                    "add_weight_versions_to_meta_info", "weight_version_spans_to_json",
                    "build_endpoint_weight_version_metadata"}
    weight_ns = dict(vars(typing), msgspec=msgspec, sys=sys)
    exec(compile(ast.Module(body=[n for n in weight_tree.body if getattr(n, "name", None)
                                 in weight_names], type_ignores=[]), str(weight_path), "exec"), weight_ns)
    for count in (0, 1, 3, 19, 1000):
        spans = weight_ns["compute_weight_version_spans"]([], "default", count)
        meta = {}
        weight_ns["add_weight_versions_to_meta_info"](meta, spans, count)
        expected[f"weight_metadata_{count}"] = weight_ns["build_endpoint_weight_version_metadata"](meta)
        expected[f"weight_generate_{count}"] = meta["weight_versions"]

    def normalize(value):
        if isinstance(value, dict):
            return {k: "CALL" if k == "id" and isinstance(v, str) and v.startswith("call_")
                    else normalize(v) for k, v in value.items()}
        if isinstance(value, list):
            return [normalize(v) for v in value]
        return value

    output = subprocess.check_output([sys.argv[1]], text=True)
    actual = {row["name"]: normalize(row["value"])
              for row in map(json.loads, output.splitlines())}
    if len(sys.argv) > 2:
        evidence = Path(sys.argv[2])
        evidence.mkdir(parents=True, exist_ok=True)
        for name, data in (("native", actual), ("upstream", expected)):
            (evidence / f"{name}.json").write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
        (evidence / "reference.json").write_text(json.dumps(dict(
            upstream=PIN, python=sys.version, pydantic=pydantic.__version__,
            msgspec=msgspec.__version__), indent=2) + "\n")
    if actual != expected:
        for name in actual.keys() | expected.keys():
            if actual.get(name) != expected.get(name):
                print(name, "native:", actual.get(name), "upstream:", expected.get(name))
        return 1
    print(f"{len(actual)}/{len(expected)} serializer cases match upstream {PIN}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
