#!/usr/bin/env python3
"""Check Gluon extraction and compilation without a GPU.

extract_python_kernels.py resolves relative imports like
decode_attention_sm100.py's `from .kv_layout import KVLayout` and retains
Gluon imports. triton_kernels.py compiles @gluon.jit through GluonASTSource.
Compilation needs Triton with Gluon.
"""
import json
import os
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / "tools/aot"))
import extract_python_kernels as extract  # noqa: E402

FILES = {
    "python/sglang/__init__.py": "",
    "python/sglang/ops/__init__.py": "",
    "python/sglang/ops/attn/__init__.py": "",
    "python/sglang/ops/attn/layouts.py": """
        from triton.experimental.gluon import language as gl

        COPY_WARPS = gl.constexpr(4)
        UNUSED = object()
    """,
    "python/sglang/ops/attn/copy_gluon.py": """
        import torch

        from triton.experimental import gluon
        from triton.experimental.gluon import language as gl

        from .layouts import COPY_WARPS
        from ..attn import layouts


        def host_only(x: torch.Tensor):
            return x


        @gluon.jit
        def copy_kernel(X, Y, N: gl.constexpr):
            layout: gl.constexpr = gl.BlockedLayout([1], [32], [COPY_WARPS], [0])
            offsets = gl.arange(0, N, layout)
            gl.store(Y + offsets, gl.load(X + offsets))
    """,
}

with tempfile.TemporaryDirectory() as tmp:
    tree = Path(tmp) / "sglang"
    for rel, text in FILES.items():
        path = tree / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(textwrap.dedent(text).lstrip())
    spec = Path(tmp) / "spec.json"
    spec.write_text(json.dumps({"modules": [
        {"module": "sglang.ops.attn.copy_gluon", "kernels": ["copy_kernel"]}]}))

    # Resolve relative imports against the importing package.
    module = extract.Extractor(tree, json.loads(spec.read_text())).load(
        "sglang.ops.attn.copy_gluon")
    assert module.bindings["COPY_WARPS"].module == "sglang.ops.attn.layouts"
    assert module.bindings["layouts"].module == "sglang.ops.attn"
    package = extract.Extractor(tree, {}).load("sglang.ops.attn")
    assert package.path.name == "__init__.py"

    out = Path(tmp) / "out"
    subprocess.run([sys.executable, str(root / "tools/aot/extract_python_kernels.py"),
                    "--sglang-root", str(tree), "--output", str(out), "--spec", str(spec)],
                   check=True)
    generated = (out / "qvac_grid_triton_kernels/ops/attn/copy_gluon.py").read_text()
    assert "from qvac_grid_triton_kernels.ops.attn.layouts import COPY_WARPS" in generated
    assert "from triton.experimental import gluon" in generated
    assert "torch" not in generated and "host_only" not in generated
    layouts = (out / "qvac_grid_triton_kernels/ops/attn/layouts.py").read_text()
    assert "COPY_WARPS" in layouts and "UNUSED" not in layouts

    try:
        import triton.experimental.gluon  # noqa: F401
    except ImportError:
        print("QVAC_GRID_TEST_SKIPPED: no triton.experimental.gluon to compile with")
        raise SystemExit(0)
    sys.path.insert(0, str(out))
    os.environ["QVAC_GRID_PY_KERNELS_DIR"] = str(out)
    import triton_kernels  # noqa: E402

    name = "sglang.ops.attn.copy_gluon.copy_kernel"
    fn = triton_kernels.resolve_kernel(name)
    assert fn.is_gluon()
    key = ("[('*fp32', 'D'), ('*fp32', 'D'), ('constexpr', 128)]"
           "{'num_warps': 4, 'debug': False, 'instrumentation_mode': ''}")
    data = triton_kernels.specialization_from_key(name, key, 100)
    kernel, _ = triton_kernels.compile_specialization(data)
    triton_kernels.check_native_launch(name, data["signature"], kernel.metadata)
    assert kernel.metadata.name == "copy_kernel" and kernel.asm["cubin"]
print("ok")
