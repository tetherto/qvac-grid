"""Compare admission with upstream's unchanged methods; optional isolated reference interpreter."""
import ast
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace as NS
sys.path.append(str(Path(__file__).resolve().parents[2] / "tools"))
from sglang_commit import SGLANG_COMMIT  # noqa: E402

TARGET = SGLANG_COMMIT


def cases():
    rows = []
    for value in [-1, 0, 1, 127, 128, 129, 4096, 131073, None]:
        rows.append(dict(kind="openai_n", value=value))
    for value in [0, 1, 99, 100, 101, -1, 131073]:
        rows.append(dict(kind="top_logprobs", value=value))
    for value in [{}, {"max_tokens": 7}, {"max_completion_tokens": 0, "max_tokens": 7},
                  {"max_completion_tokens": None, "max_tokens": 7},
                  {"max_completion_tokens": 3, "max_tokens": 7},
                  {"max_completion_tokens": -1}, {"max_completion_tokens": True},
                  {"max_completion_tokens": 0, "max_tokens": -1},
                  {"max_completion_tokens": 2, "max_tokens": False}]:
        rows.append(dict(kind="chat_limit", value=value))
    for token, value in [(0, 0), (99, 1e30), (4, -1e30), (4, 1.00001e30),
                         (4, -1.00001e30), (100, 0), (-1, 0), (4, True),
                         (4, "1"), (4, None), (4, 10**100)]:
        rows.append(dict(kind="bias", value={"logit_bias": {str(token): value}}))
    for enabled in [False, True]:
        for value in [None, -2, -1, 0, 1, 1.0, True, "0"]:
            rows.append(dict(kind="logprob_start", value=value, enabled=enabled))
    return rows


def oracle():
    from sglang.srt.entrypoints.openai.protocol import ChatCompletionRequest
    from sglang.srt.sampling.sampling_params import SamplingParams
    import sglang
    root = Path(sglang.__file__).parent / "srt"
    hashes = {
        "entrypoints/openai/serving_base.py": "0349650039abf2311978482a5740a78492d831ac13838febdb9e0d17540bd302",
        "entrypoints/openai/protocol.py": "eebd86d706b629439c1ed6a8d6caa731ecfe7a8aa562a68c743fd1e20f5561b6",
        "sampling/sampling_params.py": "585d15516a1ac5567fd12f56cead7571589e91b573c5602c4182aab3bfbd4973",
        "managers/tokenizer_manager.py": "edb5490cc635cad957df411b9d663152048ad180d054f707fd68d1c372babdfa",
    }
    for relative, digest in hashes.items():
        assert hashlib.sha256((root / relative).read_bytes()).hexdigest() == digest, "not T source"
    path = root / "entrypoints/openai/serving_base.py"
    raw = path.read_bytes()
    tree = ast.parse(raw)
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "OpenAIServingBase")
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "_top_logprobs_error")
    scope = {"Optional": __import__("typing").Optional}
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), "exec"), scope)
    tokenizer_tree = ast.parse((root / "managers/tokenizer_manager.py").read_bytes())
    manager = next(n for n in tokenizer_tree.body if isinstance(n, ast.ClassDef) and n.name == "TokenizerManager")
    start = next(n for n in manager.body if isinstance(n, ast.FunctionDef) and n.name == "_validate_logprob_start_len")
    exec(compile(ast.fix_missing_locations(ast.Module(body=[ast.ImportFrom(module="__future__",
        names=[ast.alias(name="annotations")], level=0), start], type_ignores=[])), "T_logprob_start", "exec"), scope)
    owner = NS(tokenizer_manager=NS(model_config=NS(vocab_size=100)))
    results = []
    for row in cases():
        try:
            value = row["value"]
            if row["kind"] == "openai_n":
                request = ChatCompletionRequest(messages=[{"role": "user", "content": "hi"}], n=value)
                result = request.n
            elif row["kind"] == "top_logprobs":
                if scope["_top_logprobs_error"](owner, "top_logprobs", value):
                    raise ValueError("range")
                result = value
            elif row["kind"] == "chat_limit":
                request = ChatCompletionRequest(messages=[{"role": "user", "content": "hi"}], **value)
                result = request.effective_max_tokens
            elif row["kind"] == "logprob_start":
                scope["_validate_logprob_start_len"](None, NS(return_logprob=row["enabled"], logprob_start_len=value))
                result = value if row["enabled"] and value is not None else -1
            else:
                SamplingParams(**value).verify(100)
                result = True
            results.append(result)
        except (ValueError, TypeError, OverflowError):
            results.append({"error": True})
    print(json.dumps(dict(results=results, source_sha256=hashlib.sha256(raw).hexdigest())))


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--oracle":
        oracle()
        return
    venv = os.environ.get("QVAC_GRID_TEST_UPSTREAM_VENV")
    python = str(Path(venv, "bin/python")) if venv else None
    if not python or not Path(python).is_file():
        print("QVAC_GRID_TEST_SKIPPED: set QVAC_GRID_TEST_UPSTREAM_VENV to the upstream virtualenv")
        return
    reference = json.loads(subprocess.check_output([python, __file__, "--oracle"], text=True))
    native = [json.loads(line) for line in subprocess.check_output(
        [sys.argv[1]], input="".join(json.dumps(row) + "\n" for row in cases()), text=True).splitlines()]
    assert native == reference["results"], [(row, a, b) for row, a, b in
        zip(cases(), native, reference["results"]) if a != b]
    print(json.dumps(dict(status="pass", cases=len(native), target=TARGET,
                         serving_base_sha256=reference["source_sha256"])))


if __name__ == "__main__":
    main()
