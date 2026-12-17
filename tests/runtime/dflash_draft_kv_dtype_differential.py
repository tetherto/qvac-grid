"""SGLang's DFLASH draft KV dtype resolution versus native admission (CPU only).

The reference configure_kv_cache_dtype runs for the draft worker with
--speculative-draft-kv-cache-dtype, else --kv-cache-dtype. FA3 also supports
per-tensor E4M3. Verify admission and the dtype handed to the draft allocator.
"""
import ast
import hashlib
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
import types
from typing import Optional

KV_DTYPE_SHA = "eec0455fa2c57e35e3579b204390fd7481b4ee3c14ae4f075420c6932e081c09"
KV_CHOICES = ["auto", "fp8_e5m2", "fp8_e4m3", "mxfp8", "bf16", "bfloat16", "nvfp4", "fp4_mx_block16"]
DRAFT_CHOICES = [None, "auto", "fp8_e5m2", "fp8_e4m3", "bf16", "bfloat16"]


def oracle(source):
    path = source / "python/sglang/srt/mem_cache/kv_cache_dtype.py"
    raw = path.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == KV_DTYPE_SHA, path
    tree = ast.parse(raw)
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "configure_kv_cache_dtype"]
    nodes += [n for n in tree.body if isinstance(n, ast.Assign) and
              any(isinstance(t, ast.Name) and t.id == "TORCH_DTYPE_TO_KV_CACHE_STR" for t in n.targets)]
    assert len(nodes) == 2
    torch = types.SimpleNamespace(float8_e4m3fn="float8_e4m3fn", float8_e4m3fnuz="float8_e4m3fnuz",
                                  float8_e5m2="float8_e5m2", bfloat16="bfloat16",
                                  float4_e2m1fn_x2="float4_e2m1fn_x2", dtype=object)
    log = types.SimpleNamespace(info=lambda *a, **k: None, warning=lambda *a, **k: None)
    ns = dict(torch=torch, Optional=Optional, logger=log, _is_hip=False, fp8_dtype="float8_e4m3fn",
              current_platform=types.SimpleNamespace(is_cpu=lambda: False))
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), ns)
    return ns["configure_kv_cache_dtype"]


def main():
    source = Path(os.environ.get("QVAC_GRID_TEST_UPSTREAM_SOURCE", ""))
    if not (source / "python/sglang/srt/mem_cache/kv_cache_dtype.py").is_file():
        print("QVAC_GRID_TEST_SKIPPED: QVAC_GRID_TEST_UPSTREAM_SOURCE required")
        return 77
    configure = oracle(source)
    quant_configs = [None, {"quant_method": "modelopt", "kv_cache_quant_algo": "FP8"},
                     {"quant_method": "modelopt", "kv_cache_quant_algo": "fp8"},
                     {"quant_method": "modelopt"}]
    cases, inputs = [], []
    for kv, draft, backend, quant in itertools.product(
            KV_CHOICES, DRAFT_CHOICES, ["fa3", "fa4", "flashinfer", "triton"], quant_configs):
        cli = ["--speculative-algorithm", "DFLASH", "--speculative-draft-model-path", "draft",
               "--kv-cache-dtype", kv, "--speculative-draft-attention-backend", backend]
        if draft is not None:
            cli += ["--speculative-draft-kv-cache-dtype", draft]
        config = {"architectures": ["DFlashDraftModel"]}
        if quant is not None:
            config["quantization_config"] = quant
        quant_obj = None if quant is None else types.SimpleNamespace(**quant)
        try:
            _, dtype = configure(server_args_kv_cache_dtype=kv, quant_config=quant_obj,
                                 model_dtype="bfloat16", is_draft_worker=True, is_dflash=True,
                                 speculative_draft_attention_backend=backend,
                                 speculative_draft_kv_cache_dtype=draft)
        except ValueError:
            dtype = None
        cases.append((cli, dtype, backend, draft or kv))
        inputs.append(json.dumps({"draft_kv_dtype": True, "cli": cli, "config": config}))
    run = subprocess.run([sys.argv[1]], input="\n".join(inputs) + "\n", text=True,
                         capture_output=True, check=True)
    outputs = [json.loads(line) for line in run.stdout.splitlines()]
    assert len(outputs) == len(cases), (len(outputs), len(cases), run.stderr)
    accepted = 0
    for (cli, dtype, backend, requested), out in zip(cases, outputs):
        if dtype == "bfloat16" or (dtype == "float8_e4m3fn" and backend == "fa3" and requested != "mxfp8"):
            assert out.get("dtype") == ("auto" if dtype == "bfloat16" else "fp8_e4m3"), (cli, dtype, out)
            accepted += 1
        else:
            assert "error" in out, (cli, dtype, out)
    # A flag outside the parser's choices is a CLI error on both sides.
    bad = subprocess.run([sys.argv[1]], input=json.dumps({"draft_kv_dtype": True, "config": {},
        "cli": ["--speculative-draft-kv-cache-dtype", "nvfp4"]}) + "\n", text=True,
        capture_output=True, check=True)
    assert "error" in json.loads(bad.stdout), bad.stdout
    print(f"{len(cases)} upstream draft KV dtype cases match ({accepted} accepted)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
