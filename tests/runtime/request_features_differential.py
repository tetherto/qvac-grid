"""CPU request/flag matrix; rejection oracles execute SGLang's AST unmodified."""
import ast
import asyncio
from enum import IntEnum
from http import HTTPStatus
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace as Obj
sys.path.append(str(Path(__file__).resolve().parents[2] / "tools"))
from sglang_commit import SGLANG_COMMIT  # noqa: E402

PIN = SGLANG_COMMIT


def main():
    source = os.environ.get("QVAC_GRID_TEST_UPSTREAM_SOURCE")
    if not source:
        print("QVAC_GRID_TEST_SKIPPED: set QVAC_GRID_TEST_UPSTREAM_SOURCE")
        return 77
    if subprocess.run(["git", "-C", source, "cat-file", "-e", f"{PIN}^{{commit}}"],
                      stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode:
        print("QVAC_GRID_TEST_SKIPPED: pinned upstream Git object is missing")
        return 77

    def tree(name):
        return ast.parse(subprocess.check_output([
            "git", "-C", source, "show", f"{PIN}:python/sglang/srt/{name}.py"]))

    def find(module, name):
        return next(n for n in ast.walk(tree(module))
                    if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == name)

    def install(node, scope):
        exec(compile(ast.fix_missing_locations(ast.Module(body=[
            ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0),
            node], type_ignores=[])), "pinned-ar3", "exec"), scope)

    class Mode(IntEnum):
        NULL = 0
        LAST = 1
        FULL = 2

        def need_capture(self):
            return self != Mode.NULL

    scope = dict(CaptureHiddenMode=Mode, get_exec=lambda: Obj(features=Obj(
        enable_custom_logit_processor=False, return_hidden_states_mode="none")),
        get_server_return_hidden_states_mode=lambda: Mode.NULL, GenerateReqInput=Obj)
    for name in ("get_return_hidden_states_mode", "get_request_return_hidden_states_mode"):
        install(find("managers/req_types", name), scope)
    guard = next(n for n in tree("sampling/custom_logit_processor").body if isinstance(n, ast.Assign)
                 and [ast.unparse(t) for t in n.targets] == ["UOCR_PAGE_GUARD_PROCESSOR"])
    install(guard, scope)
    for name in ("_validate_token_ids_logprob", "_validate_top_logprobs_num",
                 "_validate_logprob_start_len"):
        install(find("managers/tokenizer_manager", name), scope)
    install(find("managers/tokenizer_manager", "_validate_and_resolve_lora"), scope)
    node = find("managers/tokenizer_manager", "_validate_one_request")
    # Only the generation-feature branch; unrelated context/embedding preflight
    # needs a model, and is outside this rejection-only change.
    node.body = [next(n for n in node.body if isinstance(n, ast.If)
                     and ast.unparse(n.test) == "isinstance(obj, GenerateReqInput)")]
    install(node, scope)
    beam = find("sampling/sampling_params", "verify")
    # Only the beam_width check; the other sampling-parameter checks are not
    # request features.
    beam.body = [next(n for n in beam.body if isinstance(n, ast.If)
                      and "self.beam_width" in ast.unparse(n.test))]
    install(beam, scope)
    scope.update(WatermarkRequestConfig=Obj, parse_watermark_key=None)
    install(find("sampling/watermarking/config", "parse_watermark_key"), scope)
    for name in ("normalize_watermark_request", "resolve_watermark_request"):
        install(find("sampling/watermarking/core", name), scope)

    class Error:
        def __init__(self, **values):
            self.values = values

        def model_dump(self):
            return self.values

    def response(content, status_code):
        return dict(status=int(status_code), body=content)

    scope.update(ORJSONResponse=response, HTTPStatus=HTTPStatus, ErrorResponse=Error)
    install(find("entrypoints/http_server", "_create_error_response"), scope)
    install(find("entrypoints/openai/serving_base", "create_error_response"), scope)
    manager = Obj(enable_lora=False, model_config=Obj(vocab_size=4))
    for name in ("_validate_token_ids_logprob", "_validate_top_logprobs_num",
                 "_validate_logprob_start_len"):
        setattr(manager, name, lambda obj, name=name: scope[name](manager, obj))

    def oracle(body, path):
        params = body.get("sampling_params", body)
        obj = Obj(token_ids_logprob=body.get("token_ids_logprob"),
                  return_hidden_states=body.get("return_hidden_states", False),
                  custom_logit_processor=body.get("custom_logit_processor"),
                  return_sampling_mask=False, sampling_logprobs_mode=None,
                  lora_path=body.get("lora_path"), return_logprob=body.get("return_logprob", False),
                  top_logprobs_num=body.get("top_logprobs_num"),
                  logprob_start_len=body.get("logprob_start_len"))
        try:
            scope["_validate_one_request"](manager, obj, [0, 1])
            asyncio.run(scope["_validate_and_resolve_lora"](manager, obj))
            scope["verify"](Obj(beam_width=params.get("beam_width")), 4)
            watermark = params.get("watermark", body.get("watermark"))
            if watermark is not None:
                watermark = scope["normalize_watermark_request"](watermark)
                scope["resolve_watermark_request"](watermark, server_enabled=False,
                    default_key=None, default_context_window=4, default_enabled=False, enforce_all=False)
        except ValueError as error:
            return (scope["_create_error_response"](error) if path == "/generate"
                    else scope["create_error_response"](None, str(error)))
        return None

    cases = []
    expected = []
    def add(path, fields, *, sampling=False, rejected=None, compare_pin=True):
        body = dict(input_ids=[0, 1]) if path == "/generate" else (
            dict(prompt=[0, 1]) if path == "/v1/completions" else
            dict(messages=[dict(role="user", content="ab")]))
        if sampling:
            body["sampling_params"] = fields
        else:
            body.update(fields)
        pinned = oracle(body, path) if compare_pin else None
        if rejected is True:
            assert pinned is not None, fields
        cases.append(dict(path=path, body=body))
        expected.append(pinned if pinned else rejected)

    for path in ("/generate", "/v1/completions", "/v1/chat/completions"):
        for fields in ({"return_hidden_states": True}, {"return_hidden_states": "last"},
                       {"custom_logit_processor": "processor"}, {"lora_path": "adapter"},
                       {"lora_path": [None, "adapter"]}, {"token_ids_logprob": [-1]},
                       {"lora_path": [None]}, {"lora_path": [""]},
                       {"token_ids_logprob": [4]}, {"token_ids_logprob": [[1]]},
                       {"token_ids_logprob": [1.5]}):
            # OpenAI has no token_ids_logprob field; it is an explicit native
            # refusal there. /generate exercises the reference ID validator.
            compare_pin = path == "/generate" or "token_ids_logprob" not in fields
            add(path, fields, rejected=True if compare_pin else "named", compare_pin=compare_pin)
        if path == "/generate":
            add(path, {"return_hidden_states": "invalid"}, rejected=True)
            add(path, {"return_hidden_states": ["last"]}, rejected=True)
        for watermark in ({"enabled": True}, {}, True, {"unknown": 1}, {"enabled": 1},
                          {"key": 1}, {"key": ""}, {"key": "zz"}, {"key": "0x"},
                          {"context_window": False}, {"context_window": 0},
                          {"context_window": 5}, {"enabled": False, "key": "ab"}):
            # OpenAI's Dict schema rejects a non-object before feature preflight.
            compare_pin = path == "/generate" or isinstance(watermark, dict)
            add(path, dict(watermark=watermark), sampling=path == "/generate",
                rejected=True if compare_pin else "named", compare_pin=compare_pin)
        add(path, dict(beam_width=0), sampling=path == "/generate",
            rejected=True if path == "/generate" else "named", compare_pin=path == "/generate")
        for fields in ({"token_ids_logprob": [1]}, {"token_ids_logprob": []},
                       {"custom_params": {"x": 1}}, {"spaces_between_special_tokens": False},
                       {"beam_width": 2}, {"watermark": {"enabled": False}}):
            add(path, fields, sampling=path == "/generate" and "token_ids_logprob" not in fields,
                rejected="named")
        add(path, {})
        add(path, dict(return_hidden_states=False, custom_logit_processor="", lora_path=None,
                       token_ids_logprob=None, custom_params=None, spaces_between_special_tokens=None))
        add(path, dict(beam_width=1), sampling=path == "/generate")
        for field in ("token_ids_logprob", "custom_logit_processor",
                      "lora_path", "custom_params", "spaces_between_special_tokens", "beam_width", "watermark"):
            add(path, {field: None}, sampling=path == "/generate" and field in
                {"custom_params", "spaces_between_special_tokens", "beam_width", "watermark"})
    add("/generate", dict(structural_tag="{}"), sampling=True, rejected="named")
    add("/generate", dict(structural_tag="{}"), rejected="named")
    add("/v1/chat/completions", dict(chat_template_kwargs=dict(spaces_between_special_tokens=False)), rejected="named")
    # Batched bodies must reject too, before any partial submission.
    cases.append(dict(path="/generate", body=dict(input_ids=[[0], [1]], custom_params={"x": 1})))
    expected.append("named")
    request_count = len(cases)
    for backend in ("", "auto", "marlin", "flashinfer_cutlass", "triton", "invalid"):
        for fusion in (False, True):
            cases.append(dict(path="glm", backend=backend, fusion=fusion))
            expected.append("named" if fusion or backend not in ("", "auto", "marlin") else None)
    # Qwen3.5 KV dtype: the reference configure_kv_cache_dtype, with torch dtypes
    # as names. modelopt=False is the unquantized MTP draft (quant_config None).
    kv_module = tree("mem_cache/kv_cache_dtype")
    torch_names = Obj(float8_e4m3fn="fp8_e4m3", float8_e4m3fnuz="fp8_e4m3fnuz",
                      float8_e5m2="fp8_e5m2", bfloat16="bf16")
    kv_scope = dict(torch=torch_names, fp8_dtype=torch_names.float8_e4m3fn, _is_hip=False,
                    current_platform=Obj(is_cpu=lambda: False), logger=Obj(info=print))
    install(next(n for n in kv_module.body if isinstance(n, ast.Assign) and
                 [ast.unparse(t) for t in n.targets] == ["TORCH_DTYPE_TO_KV_CACHE_STR"]), kv_scope)
    install(find("mem_cache/kv_cache_dtype", "configure_kv_cache_dtype"), kv_scope)
    for dtype in ("auto", "fp8_e4m3"):
        for algorithm in (None, "FP8", "fp8", "NVFP4", "auto"):
            for modelopt in (False, True):
                cases.append(dict(path="kv", dtype=dtype, algorithm=algorithm, modelopt=modelopt))
                _, pinned = kv_scope["configure_kv_cache_dtype"](
                    server_args_kv_cache_dtype=dtype,
                    quant_config=Obj(kv_cache_quant_algo=algorithm) if modelopt else None,
                    model_dtype=torch_names.bfloat16, is_draft_worker=not modelopt,
                    is_dflash=False, speculative_draft_attention_backend=None)
                expected.append(dict(status=200, body=pinned))
    with tempfile.TemporaryDirectory(prefix="ar3-", dir=Path.cwd()) as scratch:
        subprocess.run([sys.argv[2], "--fixture", scratch], check=True)
        process = subprocess.run([sys.argv[1], scratch], input="".join(json.dumps(x) + "\n" for x in cases),
                                 text=True, capture_output=True, check=True)
        actual = [json.loads(x) for x in process.stdout.splitlines()]
        assert len(actual) == len(cases), process.stdout
        for case, result, wanted in zip(cases, actual, expected):
            if isinstance(wanted, dict):
                assert result == wanted, (case, result, wanted)
            else:
                assert result["status"] == (400 if wanted == "named" else 200), (case, result)
                if wanted == "named":
                    text = json.dumps(result["body"])
                    fields = case.get("body", {}).get("sampling_params", case.get("body", {}))
                    names = set(fields) - {"input_ids", "prompt", "messages"}
                    if "chat_template_kwargs" in fields:
                        names.update(fields["chat_template_kwargs"])
                    assert any(name in text for name in names) or case["path"] in ("glm", "kv"), (case, text)

    command = [sys.argv[3], "--model", "dummy", "--artifacts", "dummy"]
    clean_env = {k: v for k, v in os.environ.items() if not k.startswith("SGLANG_INIT_NEW_TOKEN_RATIO")
                 and k != "SGLANG_RETRACT_DECODE_STEPS"}
    flag_count = 0
    for backend in ("auto", "fa3", "flashinfer", "triton", "invalid"):
        result = subprocess.run(command + ["--mm-attention-backend", backend],
                                env=clean_env, text=True, capture_output=True)
        assert result.returncode == (0 if backend in ("auto", "fa3") else 2), result.stderr
        if result.returncode:
            assert "--mm-attention-backend" in result.stderr
        flag_count += 1
    for name in ("SGLANG_INIT_NEW_TOKEN_RATIO", "SGLANG_INIT_NEW_TOKEN_RATIO_MIN_FACTOR",
                 "SGLANG_INIT_NEW_TOKEN_RATIO_DECAY", "SGLANG_RETRACT_DECODE_STEPS"):
        for value in ("", "0", "0.7", "invalid"):
            result = subprocess.run(command, env=dict(clean_env, **{name: value}),
                                    text=True, capture_output=True)
            assert result.returncode == 2 and name in result.stderr, (name, value, result.stderr)
            flag_count += 1
    print(json.dumps(dict(pin=PIN, requests=request_count, backends=len(cases)-request_count,
                          cli_environment=flag_count, result="PASS")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
