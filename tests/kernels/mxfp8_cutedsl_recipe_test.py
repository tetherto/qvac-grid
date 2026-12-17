"""Check DeepSeek V4.1 MXFP8 CuTe DSL recipes without a GPU.

Check recipe registration, SM103 package metadata and tactics, and native
call sites. With QVAC_GRID_TEST_FLASHINFER_SOURCE set to an unpacked
flashinfer_python 0.7.4, also check the pinned FlashInfer functions.
"""
import ast
import hashlib
import json
import os
from pathlib import Path

root = Path(__file__).resolve().parents[2]
tool = ast.parse((root / "tools/aot/cute_dsl_kernels.py").read_text())


def mapping(name):
    node = next(n.value for n in tool.body if isinstance(n, ast.Assign)
                and any(getattr(t, "id", None) == name for t in n.targets))
    return {k.value: v.id for k, v in zip(node.keys, node.values)}


recipes, resolvers = mapping("RECIPES"), mapping("RESOLVERS")
assert recipes.get("flashinfer_mxfp8_quantize") == "recipe_flashinfer_mxfp8_quantize", recipes
assert recipes.get("flashinfer_mm_mxfp8") == "recipe_flashinfer_mm_mxfp8", recipes
assert resolvers.get("flashinfer_mm_mxfp8") == "resolve_flashinfer_mm_mxfp8", resolvers
assert "flashinfer_mxfp8_quantize" not in resolvers
sidecar = (root / "tools/aot/triton_compile_sidecar.py").read_text()
assert '"flashinfer_mm_mxfp8"' in sidecar.split("RESOLVED_CUTE_RECIPES =")[1].splitlines()[0]

functions = {n.name: ast.unparse(n) for n in tool.body if isinstance(n, ast.FunctionDef)}
for needle in ("function_name='mxfp8_quantize'", "_get_compiled_kernel_mxfp8_swizzled",
               "_get_compiled_kernel_mxfp8_linear", "MXFP8_2T_SF_THRESHOLD"):
    assert needle in functions["recipe_flashinfer_mxfp8_quantize"], needle
assert "function_name='mm_mxfp8'" in functions["recipe_flashinfer_mm_mxfp8"]
for needle in ("_cute_dsl_gemm_mxfp8_runner", "_compile_block_scaled_gemm", "weight.t()"):
    assert needle in functions["mm_mxfp8_compile_call"], needle
for needle in ("dense_mxfp8_gemm_warp_splitk", "MxFp8WarpSplitKTactic", "validate_tactic"):
    assert needle in functions["mm_mxfp8_warp_splitk"], needle
assert "warp_splitk" in functions["recipe_flashinfer_mm_mxfp8"]
assert "warp_splitk" in functions["resolve_flashinfer_mm_mxfp8"]

spec = json.loads((root / "kernels/specs/cute_dsl_kernels.json").read_text())["kernels"]
runtime = next(e for e in spec if e["recipe"] == "cute_dsl_runtime")
assert "deepseek_v41_tp4" in runtime["packages"]
for recipe, symbol in (("flashinfer_mxfp8_quantize", "__tvm_ffi_mxfp8_quantize"),
                       ("flashinfer_mm_mxfp8", "__tvm_ffi_mm_mxfp8")):
    entries = [e for e in spec if e["recipe"] == recipe]
    assert len(entries) == 1, entries
    entry = entries[0]
    assert entry["symbols"] == [symbol]
    assert "package" not in entry and "output" not in entry, "runtime compile only, never packaged"
    assert "deepseek_v41_tp4" in entry["packages"] and "sm103" in entry["targets"]
    assert entry["dependencies"]["flashinfer-python"] == "0.7.4"
    assert entry["dependencies"]["nvidia-cutlass-dsl"] == runtime["dependencies"]["nvidia-cutlass-dsl"]

package = root / "kernels/packages/sm103/deepseek_v41_tp4"
manifest = json.loads((package / "manifest.json").read_text())
record = next(f for f in manifest["data_files"] if f["name"] == "kernel_dispatch")
data = (package / record["file"]).read_bytes()
assert hashlib.sha256(data).hexdigest() == record["sha256"] and len(data) == record["bytes"]
assert json.loads(data)["mxfp8_dense_gemm"] == {"backend": "flashinfer_cutedsl"}
tuning = json.loads((package / "tuning.json").read_text())
rows = [r for t in tuning["tables"] for r in t.get("flashinfer", [])
        if r.get("runner") == "CuteDSLMxfp8GemmRunner"]
assert rows and all(r["op"] == "mxfp8_gemm" and len(r["tactic"]) == 5 for r in rows)
assert len({(r["n"], r["k"]) for r in rows}) == 7, sorted({(r["n"], r["k"]) for r in rows})
warp = [r for t in tuning["tables"] for r in t.get("flashinfer", [])
        if r.get("runner") == "CuteDSLMxfp8WarpSplitKRunner"]
assert warp and all(r["op"] == "mxfp8_gemm" and r["m_bucket"] <= 16 for r in warp)

quantize = (root / "src/layers/quantization/mxfp8_quantize.cpp").read_text()
assert '"flashinfer_mxfp8_quantize"' in quantize and '"mxfp8_quantize"' in quantize
linear = (root / "src/layers/linear/mxfp8_linear.cpp").read_text()
for needle in ('"flashinfer_mm_mxfp8"', '"mm_mxfp8"', '"mxfp8_gemm"', '"CuteDSLMxfp8GemmRunner"',
               '"mxfp8_dense_gemm"', '"CuteDSLMxfp8WarpSplitKRunner"'):
    assert needle in linear, needle
print("MXFP8 CuTe DSL recipe registration passed")

source = os.environ.get("QVAC_GRID_TEST_FLASHINFER_SOURCE")
if not source:
    print("FlashInfer drift checks skipped: QVAC_GRID_TEST_FLASHINFER_SOURCE unset")
    raise SystemExit(0)
fi = Path(source) / "flashinfer"
quant = ast.parse((fi / "quantization/kernels/mxfp8_quantize.py").read_text())
names = {n.name for n in quant.body if isinstance(n, ast.FunctionDef)}
assert {"_get_compiled_kernel_mxfp8_swizzled", "_get_compiled_kernel_mxfp8_linear"} <= names, names
gemm = ast.parse((fi / "gemm/gemm_base.py").read_text())
runner = next(n for n in gemm.body if isinstance(n, ast.FunctionDef)
              and n.name == "_cute_dsl_gemm_mxfp8_runner")
text = ast.unparse(runner)
for needle in ("CuteDSLMxfp8GemmRunner", "_compile_block_scaled_gemm", "kernel_a_sf.data_ptr()",
               "out.as_strided(out.shape, (1, out.shape[0]))"):
    assert needle in text, needle
warp = ast.parse((fi / "gemm/kernels/dense_mxfp8_gemm_warp_splitk.py").read_text())
names = {n.name for n in warp.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
assert {"_compile", "validate_tactic", "MxFp8WarpSplitKTactic"} <= names, names
print("FlashInfer MXFP8 drift checks passed")
