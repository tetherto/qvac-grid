#!/usr/bin/env python3
"""The sidecar must preserve both BF16 tactic tables."""
import ast
import os
from pathlib import Path
import subprocess
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/aot"))
from cute_dsl_kernels import bf16_splitk_selector, compile_with_tvm_ffi_stream
sys.path.append(str(Path(__file__).resolve().parents[2] / "tools"))
from sglang_commit import SGLANG_COMMIT  # noqa: E402

# Keep the original compiler options and tensors while changing only the host
# ABI and stream transport. Restore the compiler even if compilation fails.
calls = []
def compiler(*args, **kwargs):
    calls.append((args, kwargs))
    return "compiled"
experimental = SimpleNamespace(compile=compiler)
fake_stream = object()
cute = ModuleType("cutlass.cute")
cute.experimental = experimental
runtime = ModuleType("cutlass.cute.runtime")
def stream(**kwargs):
    assert kwargs == {"use_tvm_ffi_env_stream": True}
    return fake_stream
runtime.make_fake_stream = stream
with patch.dict(sys.modules, {"cutlass": ModuleType("cutlass"),
        "cutlass.cute": cute, "cutlass.cute.runtime": runtime}):
    def builder():
        return experimental.compile("kernel", "tensor", "original stream",
                                    options="--ptxas-options -maxrregcount=64")
    assert compile_with_tvm_ffi_stream(builder) == "compiled"
    assert calls == [(("kernel", "tensor", fake_stream),
        {"options": "--ptxas-options -maxrregcount=64 --enable-tvm-ffi"})]
    assert experimental.compile is compiler
    def fail():
        raise RuntimeError("compile failed")
    try:
        compile_with_tvm_ffi_stream(fail)
    except RuntimeError:
        pass
    else:
        raise AssertionError("suppressed compile failure")
    assert experimental.compile is compiler

source = os.environ.get("QVAC_GRID_TEST_UPSTREAM_SOURCE")
if not source or not Path(source).is_dir():
    print("QVAC_GRID_TEST_SKIPPED: set QVAC_GRID_TEST_UPSTREAM_SOURCE")
    raise SystemExit(0)
text = subprocess.check_output(["git", "-C", source, "show",
    f"{SGLANG_COMMIT}:python/sglang/srt/layers/quantization/unquant.py"], text=True)

class Source:
    def __init__(self, text): self.text = text
    def read_text(self): return self.text
    def __str__(self): return "pinned/unquant.py"

scope = bf16_splitk_selector(Source(text))
tables = ["_BF16_SPLITK_TUNED_TACTICS", "_BF16_WARP_SPLITK_TUNED_TACTICS"]
expected = {node.targets[0].id: ast.literal_eval(node.value)
    for node in ast.parse(text).body if isinstance(node, ast.Assign)
    and isinstance(node.targets[0], ast.Name) and node.targets[0].id in tables}
for name in tables:
    assert scope[name] == expected[name]
keys = set().union(*[set(table) for table in expected.values()])
assert all(expected[name] for name in tables)
for key in keys:
    assert scope["use_bf16_splitk_gemm"](*key), key
    assert not scope["use_bf16_splitk_gemm"](key[0], key[1] + 1, key[2]), key
for name in tables:
    # Reproduce the old extractor's omission: never allow a partial selector.
    try:
        bf16_splitk_selector(Source(text.replace(name + " =", "unused_table =", 1)))
    except RuntimeError:
        pass
    else:
        raise AssertionError("accepted missing " + name)
print(f"PASS both pinned BF16 tactic tables, {len(keys)} selected shapes and missing-table rejection")
