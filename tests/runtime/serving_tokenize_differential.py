"""Replay pinned serving_tokenize methods with a real Rust BPE tokenizer."""
import ast
import asyncio
import hashlib
import json
import logging
import os
import re
from pathlib import Path
import subprocess
import sys
import tempfile
from http import HTTPStatus
from types import ModuleType, SimpleNamespace
from typing import Annotated, Any, Dict, List, Literal, Optional, Tuple, Union, get_args
sys.path.append(str(Path(__file__).resolve().parents[2] / "tools"))
from sglang_commit import SGLANG_COMMIT  # noqa: E402

PIN = SGLANG_COMMIT
# model_config.vocab_size, as serving_tokenize_smoke passes it to the native
# handler: larger than the fixture tokenizer's four entries.
VOCAB_SIZE = 131072


def main():
    root = os.environ.get("QVAC_GRID_TEST_UPSTREAM_SOURCE")
    if not root or not Path(root).is_dir():
        print("QVAC_GRID_TEST_SKIPPED: set QVAC_GRID_TEST_UPSTREAM_SOURCE")
        return 0
    try:
        import tokenizers
        from pydantic import (AfterValidator, BaseModel, ConfigDict, Field, SerializationInfo,
                              field_validator, model_serializer, model_validator)
        from fastapi import FastAPI
        from fastapi.exceptions import RequestValidationError
        from fastapi.responses import ORJSONResponse
        from fastapi.testclient import TestClient
    except ImportError:
        print("QVAC_GRID_TEST_SKIPPED: tokenizers, fastapi and pydantic are required")
        return 0
    relative = "python/sglang/srt/entrypoints/openai/serving_tokenize.py"
    raw = subprocess.check_output(["git", "-C", root, "show", f"{PIN}:{relative}"])
    selected = [node for node in ast.parse(raw).body if isinstance(node, ast.ClassDef)]

    class Base:
        def create_error_response(self, message, **kwargs):
            return dict(object="error", message=message, type=kwargs.get("err_type", "BadRequestError"),
                        param=None, code=int(kwargs.get("status_code", 400)))

    ns = dict(OpenAIServingBase=Base, List=List, Optional=Optional, Union=Union,
              Request=object, OpenAIServingChat=object,
              TokenizeRequest=object, DetokenizeRequest=object, ErrorResponse=dict,
              TokenizeResponse=lambda **values: values, DetokenizeResponse=lambda **values: values,
              logger=logging.getLogger("serving_tokenize"), HTTPStatus=HTTPStatus)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[
        ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0),
        *selected], type_ignores=[])), relative, "exec"), ns)
    protocol = "python/sglang/srt/entrypoints/openai/protocol.py"
    protocol_raw = subprocess.check_output(["git", "-C", root, "show", f"{PIN}:{protocol}"])
    schema_names = {"Function", "Tool", "ToolChoiceFuncName", "ToolChoice", "ReasoningEffortTier",
                    "ReasoningEffortType", "TokenizeRequest", "DetokenizeRequest", "FunctionResponse",
                    "ToolCall", "_GenericMessageRole", "_GENERIC_MESSAGE_ROLES", "_AUDIO_FORMAT_TO_MIME_TYPE",
                    "_to_audio_url_part", "ChatCompletionMessageParam", "ChatCompletionMessageContentPart",
                    "ChatCompletionMessageContentAudioPart", "_is_stream_delta"}
    schema_names.update(node.name for node in ast.parse(protocol_raw).body
                        if isinstance(node, ast.ClassDef) and node.name.startswith("ChatCompletionMessage"))
    schema_nodes = [node for node in ast.parse(protocol_raw).body
                    if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in schema_names
                    or isinstance(node, ast.Assign) and any(isinstance(t, ast.Name)
                        and t.id in schema_names for t in node.targets)
                    or isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name)
                        and node.target.id in schema_names]
    schema_ns = dict(BaseModel=BaseModel, ConfigDict=ConfigDict, Field=Field,
                     SerializationInfo=SerializationInfo,
                     model_validator=model_validator, model_serializer=model_serializer,
                     field_validator=field_validator, AfterValidator=AfterValidator,
                     Optional=Optional, Union=Union, Annotated=Annotated, Any=Any,
                     List=List, Dict=Dict, Literal=Literal, Tuple=Tuple, get_args=get_args,
                     DEFAULT_MODEL_NAME="default",
                     ChatCompletionRequest=object)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[
        ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0),
        *schema_nodes], type_ignores=[])), protocol, "exec"), schema_ns)
    for name in schema_names:
        cls = schema_ns.get(name)
        if isinstance(cls, type) and issubclass(cls, BaseModel):
            cls.model_rebuild(_types_namespace=schema_ns)
    # The content-hash field validator imports the cache helper lazily. Load
    # that helper from the same immutable pin without importing its GPU stack.
    identity = "python/sglang/srt/multimodal/cache/identity.py"
    identity_raw = subprocess.check_output(["git", "-C", root, "show", f"{PIN}:{identity}"])
    cache = ModuleType("sglang.srt.multimodal.cache")
    cache.__dict__.update(Optional=Optional, CONTENT_HASH_PREFIX="sha256:", _SHA256_HEX_LENGTH=64)
    parse_hash = next(node for node in ast.parse(identity_raw).body
                      if isinstance(node, ast.FunctionDef) and node.name == "parse_content_hash")
    exec(compile(ast.fix_missing_locations(ast.Module(body=[parse_hash], type_ignores=[])), identity, "exec"), cache.__dict__)
    sys.modules[cache.__name__] = cache

    with tempfile.TemporaryDirectory(prefix="tokenize-diff-", dir=Path.cwd()) as scratch:
        subprocess.run([sys.argv[1], "--fixture", scratch], check=True)
        backend = tokenizers.Tokenizer.from_file(str(Path(scratch) / "tokenizer.json"))

        class Tokenizer:
            model_max_length = 10**30

            def encode(self, text, add_special_tokens=True):
                return backend.encode(text, add_special_tokens=add_special_tokens).ids

            def decode(self, ids, skip_special_tokens=True):
                return backend.decode(ids, skip_special_tokens=skip_special_tokens)

        manager = SimpleNamespace(tokenizer=Tokenizer(),
                                  model_config=SimpleNamespace(context_len=128, vocab_size=VOCAB_SIZE))
        serving = ns["OpenAIServingTokenize"].__new__(ns["OpenAIServingTokenize"])
        serving.tokenizer_manager = manager
        def chat(request):
            if hasattr(request, "test_chat_error"):
                raise ValueError(request.test_chat_error)
            return [3, 0, 1]
        serving._tokenize_chat_request = chat
        detok = ns["OpenAIServingDetokenize"].__new__(ns["OpenAIServingDetokenize"])
        detok.tokenizer_manager = manager
        cases = []
        for prompt in ["ab", "", [], ["a", "bc", ""], "<s>ab"]:
            for special in [False, True]:
                cases.append(("tokenize", dict(prompt=prompt, add_special_tokens=special)))
        cases.append(("tokenize", dict(messages=[dict(role="user", content="ab")], add_special_tokens=True)))
        for ids in [[], [3, 0, 1], [[3, 0], [], [1, 2]], [99999], [VOCAB_SIZE - 1],
                    [0, VOCAB_SIZE], [[0], [1, VOCAB_SIZE]], [[0], [-1, VOCAB_SIZE]]]:
            for skip in [False, True]:
                cases.append(("detokenize", dict(tokens=ids, skip_special_tokens=skip)))
        for ids in [[True, "2", 0.0], ["+1.0", " 2.00 "], [["0_1", False], []],
                    [-1], [2**32], [2**64 - 1], [-2**63], [str(2**64)],
                    [-(2**63) - 1], [2**63 - 1], [2**63]]:
            cases.append(("detokenize", dict(tokens=ids)))
        for flag in [0, 1, "False", "TRUE", "off", "on", "No", "y", "f", "t"]:
            cases.append(("tokenize", dict(prompt="ab", add_special_tokens=flag)))
            cases.append(("detokenize", dict(tokens=[3, 0], skip_special_tokens=flag)))
        cases.append(("tokenize", dict(messages=[], test_chat_error="Chat template tokenization requires a template manager.")))
        cases.extend(("tokenize", dict(prompt="ab", reasoning_effort=value))
                     for value in [None, "high", "none", "max", 0, .99, False, " 1e-1 ", "0_0.5", "1e-999"])
        cases.extend(("tokenize", dict(prompt="ab", tools=value)) for value in [None, [],
            [{"function":{"name":"f","strict":"true","parameters":[1]}}],
            [{"function":{"name":"f","description":None},"defer_loading":1}]])
        cases.extend(("tokenize", dict(prompt="ab", tool_choice=value)) for value in [None,
            "auto", "required", "none", {"function":{}}, {"function":{"name":"f"},"type":"function"}])
        cases.extend(("tokenize", dict(messages=[dict(role=role, content="ab")]))
                     for role in ["user", "assistant", "SYSTEM", "Tool", "developer", "function", "root", "latest_reminder"])
        valid_parts = [dict(type="text", text="ab"), dict(type="thinking", thinking="ab"),
            dict(type="reasoning", text="ab"), dict(type="image_url", image_url=dict(url="image", detail="default")),
            dict(type="image_url", image_url="image"),
            dict(type="video_url", video_url=dict(url="video", fps="2.5", max_frames=True)),
            dict(type="audio_url", audio_url=dict(url="audio")),
            dict(type="input_audio", input_audio=dict(data="base64", format="mp3")),
            dict(type="tool_reference", name="f")]
        cases.extend(("tokenize", dict(messages=[dict(role="assistant", content=[part])])) for part in valid_parts)
        cases.append(("tokenize", dict(messages=[dict(role="assistant", tool_calls=[
            dict(function=dict(name="f", arguments={"arg":1}), index="1")])])))
        native = subprocess.check_output([sys.argv[1], scratch], text=True, input="".join(
            json.dumps(dict(operation=op, request=request)) + "\n" for op, request in cases))
        actual = [json.loads(line) for line in native.splitlines()]
        assert len(actual) == len(cases)
        for (operation, request), value in zip(cases, actual):
            # Apply the pinned public schemas before entering its serving
            # methods, including Pydantic's default non-strict int/bool coercion.
            schema = schema_ns["TokenizeRequest" if operation == "tokenize" else "DetokenizeRequest"]
            obj = schema.model_validate(request)
            handler = serving if operation == "tokenize" else detok
            expected = asyncio.run(handler._handle_non_streaming_request(obj, obj, None))
            assert value == expected, (operation, request, value, expected)

        # FastAPI's request errors differ from errors raised inside the
        # serving methods. Exercise its actual validation pipeline and the
        # pinned exception handler, including union alternatives/locations.
        relative = "python/sglang/srt/entrypoints/http_server.py"
        http_raw = subprocess.check_output(["git", "-C", root, "show", f"{PIN}:{relative}"])
        handler = next(node for node in ast.parse(http_raw).body
            if isinstance(node, ast.AsyncFunctionDef) and node.name == "validation_exception_handler"
            and any(isinstance(d, ast.Call) and d.args and isinstance(d.args[0], ast.Name)
                    and d.args[0].id == "RequestValidationError" for d in node.decorator_list))
        handler.decorator_list = []
        # The handler gives chat routes their wire's envelope first; other
        # routes keep the stock body.
        chat_route_error = next(node for node in ast.parse(http_raw).body
            if isinstance(node, ast.FunctionDef) and node.name == "_chat_route_error_response")
        error_schema = next(node for node in ast.parse(protocol_raw).body
            if isinstance(node, ast.ClassDef) and node.name == "ErrorResponse")
        validation_ns = dict(BaseModel=BaseModel, Optional=Optional, HTTPStatus=HTTPStatus,
                             ORJSONResponse=ORJSONResponse)
        exec(compile(ast.fix_missing_locations(ast.Module(body=[
            ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0),
            error_schema, chat_route_error, handler], type_ignores=[])), relative, "exec"), validation_ns)
        validation_ns["ErrorResponse"].model_rebuild(_types_namespace=validation_ns)
        app = FastAPI()
        app.add_exception_handler(RequestValidationError, validation_ns["validation_exception_handler"])
        for operation in ["tokenize", "detokenize"]:
            async def endpoint(obj):
                return {}
            endpoint.__annotations__["obj"] = schema_ns[
                "TokenizeRequest" if operation == "tokenize" else "DetokenizeRequest"]
            app.post("/v1/" + operation)(endpoint)
        client = TestClient(app)
        malformed = []
        for operation in ["tokenize", "detokenize"]:
            malformed.extend((operation, request) for request in [None, [], 123, "text", {}, {"model":None}])
        malformed.extend(("tokenize", dict(prompt=value)) for value in [3, True, {}, [1], ["ab", None], [["ab"]]])
        malformed.extend(("tokenize", request) for request in [dict(prompt="ab", messages=[]),
            dict(prompt=None), dict(messages=3), dict(messages="text")])
        malformed.extend(("detokenize", dict(tokens=value)) for value in
            [None, 3, "ab", {}, [1.2, "no", None], [[None]], [[0], 1], ["1e2"], ["+_1"], ["1."]])
        for flag in [None, "abc", 2, -1, 2.0, -1.0, .5, {}, []]:
            malformed.append(("tokenize", dict(prompt="ab", add_special_tokens=flag)))
            malformed.append(("detokenize", dict(tokens=[0], skip_special_tokens=flag)))
        for model in [3, [], {}, False]:
            malformed.append(("tokenize", dict(prompt="ab", model=model)))
            malformed.append(("detokenize", dict(tokens=[], model=model)))
        for flag in ["abc", {}, None]:
            malformed.append(("tokenize", dict(prompt=3, add_special_tokens=flag)))
            malformed.append(("detokenize", dict(tokens=[1.2], skip_special_tokens=flag)))
        malformed.extend(("tokenize", dict(prompt="ab", tools=value)) for value in [
            3, {}, [3], [None], [{}], [{"function":None}], [{"function":{}}],
            [{"type":None,"function":{"name":"f"}}], [{"function":{"name":3}}],
            [{"function":{"name":"f","description":3,"strict":"bad","defer_loading":[]}}],
            [{"function":{"name":"f"},"defer_loading":"bad"}],
            [{"function":{"description":"missing name","strict":True}}],
            [{"function":{"key_order":"replaced","strict":True}}],
            [{"function":{"name":None}}, {"function":{"name":False}}]])
        malformed.extend(("tokenize", dict(prompt="ab", tool_choice=value)) for value in [
            3, [], "unsupported", {}, {"function":None}, {"function":3},
            {"function":{"name":3}}, {"function":{},"type":"other"}])
        malformed.extend(("tokenize", dict(prompt="ab", reasoning_effort=value)) for value in [
            "unsupported", -1, 1, True, "-0.1", "1.0", "nan", "inf", [], {}, "_0.5", "0__1", "1e999"])
        malformed.extend(("tokenize", dict(prompt="ab", chat_template_kwargs=value))
                         for value in [3, [], "text", False])
        malformed.extend(("tokenize", dict(messages=value)) for value in [[3], [None], [{}],
            [dict(role=3)], [dict(role="USER", content="ab")], [dict(role="bad", content="ab")],
            [dict(role="user")], [dict(role="user", content=None)],
            [dict(role="assistant", name=3, prefix="bad", phase="bad", reasoning_content=[])],
            [dict(role="assistant", tool_calls=[{}])],
            [dict(role="assistant", tool_calls=[dict(function=dict(arguments=3), index=1.5, type="bad")])],
            [dict(role="Assistant", tool_calls=[dict(function=dict(name="f")), dict(function=dict(arguments="{}"))])],
            [dict(role="assistant", tool_calls=[dict(function=dict(name="", arguments="{}"))])],
            [dict(role="assistant", tool_calls=[dict(function=dict(name=None))])],
            [dict(role="assistant", tools=[dict(function={})])]])
        bad_parts = [3, None, {}, dict(type="bad"), dict(type="text", text=3),
            dict(type="thinking"), dict(type="thinking", thinking="a", text="b"),
            dict(type="image_url", image_url={}), dict(type="image_url", image_url=dict(url="image", detail="bad")),
            dict(type="video_url", video_url=dict(url="video", fps=0, max_frames=-1)),
            dict(type="audio_url", audio_url=dict(url=3)),
            dict(type="input_audio", input_audio=dict(data=3, format="ogg")), dict(type="tool_reference")]
        bad_parts.extend(dict(type="image_url", image_url=dict(url="image", content_hash=value))
                         for value in [3, "invalid", "sha256:abc", "sha256:" + "z"*64])
        malformed.extend(("tokenize", dict(messages=[dict(role="assistant", content=[part])])) for part in bad_parts)
        malformed.extend(("tokenize", dict(messages=[dict(role=role, content=[dict(type="thinking", text="ab")])]))
                         for role in ["user", "system", "Tool"])
        # Canonical key order keeps Python's input dictionary representation
        # comparable to native JSON objects; list/error ordering stays exact.
        malformed = [(op, json.loads(json.dumps(request, sort_keys=True))) for op, request in malformed]
        actual_errors = subprocess.check_output([sys.argv[1], scratch], text=True, input="".join(
            json.dumps(dict(operation=op, request=request)) + "\n" for op, request in malformed))
        for (operation, request), actual_error in zip(malformed, actual_errors.splitlines(), strict=True):
            response = client.post("/v1/" + operation, json=request)
            assert response.status_code == 400, (operation, request, response.text)
            expected = response.json()
            # FastAPI embeds a Python file/line frame when source is available.
            # The C++ endpoint has no Python frame; retain the same route text.
            expected["message"] = re.sub(r'File "[^"\n]+", line \d+, in endpoint\n    POST',
                                         'Endpoint: POST', expected["message"])
            assert json.loads(actual_error) == expected, (operation, request, json.loads(actual_error), expected)
        raw_cases = []
        for operation in ["tokenize", "detokenize"]:
            for body in ["", " ", "{", "[", "{bad}", '{"prompt" "ab"}',
                         '{"prompt":"ab",}', '{"prompt":"ab"} true',
                         '{"prompt":tru}', '{"prompt":-}', '{"prompt":01}',
                         '{"prompt":1.}', '{"prompt":1e+}',
                         '{"prompt":"abc}', '{"prompt":"abc' + '\\',
                         '{"prompt":"a\\q"}', '{"prompt":"\\u12xz"}',
                         '{"prompt":"a\nb"}', '{"prompt":"é🙂",bad}',
                         '{"tokens":[1 2]}', '{"tokens":[1,]}',
                         '{"prompt":"a","prompt":"ab","tokens":[0],"tokens":[1]}',
                         '{"prompt":"ab","tokens":[0],"add_special_tokens":false}']:
                raw_cases.append((operation, body))
        native_raw = subprocess.check_output([sys.argv[1], scratch], text=True, input="".join(
            json.dumps(dict(operation=operation, raw_body=body)) + "\n" for operation, body in raw_cases))
        assert len(native_raw.splitlines()) == len(raw_cases)
        for (operation, body), actual_raw in zip(raw_cases, native_raw.splitlines()):
            response = client.post("/v1/" + operation, content=body.encode(), headers={"Content-Type":"application/json"})
            expected_raw = response.json()
            if response.status_code == 400:
                expected_raw["message"] = re.sub(r'File "[^"\n]+", line \d+, in endpoint\n    POST',
                    'Endpoint: POST', expected_raw["message"])
                assert json.loads(actual_raw) == expected_raw, (operation, body, json.loads(actual_raw), expected_raw)
            else:
                obj = schema_ns["TokenizeRequest" if operation == "tokenize" else "DetokenizeRequest"].model_validate_json(body)
                handler = serving if operation == "tokenize" else detok
                expected_raw = asyncio.run(handler._handle_non_streaming_request(obj, obj, None))
                assert json.loads(actual_raw) == expected_raw, (operation, body, actual_raw, expected_raw)
        # Tokenizer metadata follows getattr(..., -1), with a context fallback
        # only outside ORJSON's signed-negative / unsigned-positive int range.
        metadata_cases = [None, -1, 4096, -(2**63), 2**63 - 1, 2**63,
                          2**64 - 1, -(2**63) - 1, 2**64, -(10**30), 10**30]
        for maximum in metadata_cases:
            config = {} if maximum is None else dict(model_max_length=maximum)
            (Path(scratch) / "tokenizer_config.json").write_text(json.dumps(config))
            if maximum is None:
                delattr(Tokenizer, "model_max_length")
            else:
                Tokenizer.model_max_length = maximum
            request = dict(prompt="ab")
            obj = schema_ns["TokenizeRequest"].model_validate(request)
            expected = asyncio.run(serving._handle_non_streaming_request(obj, obj, None))
            actual_metadata = json.loads(subprocess.check_output([sys.argv[1], scratch], text=True,
                input=json.dumps(dict(operation="tokenize", request=request)) + "\n"))
            assert actual_metadata == expected, (maximum, actual_metadata, expected)

        relative = "python/sglang/srt/entrypoints/http_server.py"
        http_raw = subprocess.check_output(["git", "-C", root, "show", f"{PIN}:{relative}"])
        model_info = next(node for node in ast.parse(http_raw).body
                          if isinstance(node, ast.AsyncFunctionDef) and node.name == "model_info")
        model_info.decorator_list = []
        # The model fields come from server_utils.build_model_info_fields. Its
        # embedding-plan imports run on every call but are used only for a
        # model with an embedding spec, which these cases do not have.
        utils_relative = "python/sglang/srt/entrypoints/server_utils.py"
        utils_raw = subprocess.check_output(["git", "-C", root, "show", f"{PIN}:{utils_relative}"])
        model_fields = next(node for node in ast.parse(utils_raw).body
                            if isinstance(node, ast.FunctionDef) and node.name == "build_model_info_fields")
        def embedding_only(*args, **kwargs):
            raise AssertionError("embedding plans are outside this differential")
        for module, name in (("sglang.srt.arg_groups.model_override_base", "resolving_view"),
                             ("sglang.srt.configs.embedding_model_spec", "resolved_embedding_plan")):
            sys.modules[module] = ModuleType(module)
            setattr(sys.modules[module], name, embedding_only)
        utils_ns = dict(Dict=Dict, Any=Any)
        exec(compile(ast.fix_missing_locations(ast.Module(body=[model_fields], type_ignores=[])),
                     utils_relative, "exec"), utils_ns)
        http_ns = dict(msgspec_to_builtins=lambda value: value,
                       build_model_info_fields=utils_ns["build_model_info_fields"])
        exec(compile(ast.fix_missing_locations(ast.Module(body=[model_info], type_ignores=[])),
                     relative, "exec"), http_ns)
        model_cases = [dict(), dict(served_model_name="public-model"),
                       dict(reasoning_parser="deepseek-v4", tool_call_parser="deepseekv4")]
        for options in model_cases:
            values = dict(weight_version="default", load_format="auto", reasoning_parser=None,
                          tool_call_parser=None, disaggregation_mode="null")
            values.update({key: value for key, value in options.items() if key in values})
            model_config = SimpleNamespace(is_image_understandable_model=True,
                is_audio_understandable_model=False,
                hf_config=SimpleNamespace(model_type="test", architectures=["TestModel"]))
            http_ns.update(_global_state=SimpleNamespace(tokenizer_manager=SimpleNamespace(
                model_config=model_config, model_path=scratch, is_generation=True,
                served_model_name=options.get("served_model_name", scratch), config_value=values.__getitem__,
                server_args=SimpleNamespace(**values))),
                get_serving=lambda: SimpleNamespace(tokenizer_path=scratch, preferred_sampling_params=None))
            expected = asyncio.run(http_ns["model_info"]())
            actual_info = json.loads(subprocess.check_output([sys.argv[1], scratch], text=True,
                input=json.dumps(dict(operation="model_info", request=options)) + "\n"))
            assert actual_info == expected, (options, actual_info, expected)
        print(json.dumps(dict(cases=len(cases), upstream=PIN,
                              metadata_cases=len(metadata_cases),
                              model_info_cases=len(model_cases),
                              validation_cases=len(malformed),
                              raw_body_cases=len(raw_cases),
                              source_sha256=hashlib.sha256(raw).hexdigest(),
                              protocol_sha256=hashlib.sha256(protocol_raw).hexdigest())))
    return 0


if __name__ == "__main__":
    sys.exit(main())
