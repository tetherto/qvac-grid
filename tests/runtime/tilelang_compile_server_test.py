#!/usr/bin/env python3
"""Exercise the real compiler child protocol without a CUDA/toolchain input.

A small TileLang stand-in records import/compile state and exports the
arguments it receives. Real kernel correctness is checked by model gates.
"""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import types

root = Path(__file__).resolve().parents[2]
for name in ("triton_kernels", "deep_gemm_kernels", "extract_python_kernels"):
    sys.modules.setdefault(name, types.ModuleType(name))
sys.path.insert(0, str(root / "tools/aot"))
import triton_compile_sidecar as sidecar

with tempfile.TemporaryDirectory() as scratch:
    work = Path(scratch)
    package = work / "qvac_grid_triton_kernels"
    package.mkdir()
    (package / "__init__.py").write_text("")
    (package / "fixture.py").write_text('''
class Factory:
    pass_configs = {"enable_fast_math": False}
    def get_tir(self, placeholder, rows):
        if rows < 0:
            raise ValueError("invalid rows")
        return {"rows": rows, "placeholder": placeholder}
kernel = Factory()
''')
    fake = work / "tilelang"
    fake.mkdir()
    (fake / "libtvm_runtime.so").write_bytes(b"runtime")
    version = json.loads((root / "kernels/specs/compiler_releases.json").read_text())["tilelang_version"]
    (fake / "__init__.py").write_text(f'__version__ = {version!r}\n' + '''
import json, os
from pathlib import Path
with open(os.environ["IMPORT_LOG"], "a") as f:
    f.write(str(os.getpid()) + "\\n")
def disable_cache(): pass
class Kernel:
    def __init__(self, data): self.data = data
    def export_library(self, output): Path(output).write_text(json.dumps(self.data, sort_keys=True))
def compile(tir, **options):
    print("compiler diagnostic")
    return Kernel({"tir": tir, "options": options})
''')
    nvcc = work / "nvcc"
    nvcc.write_text("#!/bin/sh\nexit 0\n")
    nvcc.chmod(0o755)
    env = dict(os.environ, PYTHONPATH=str(work), QVAC_GRID_PY_KERNELS_DIR=str(work),
               CUDACXX=str(nvcc), IMPORT_LOG=str(work / "imports"), PYTHONDONTWRITEBYTECODE="1")
    compiler = sidecar.TileLangCompiler(90, tuple(sorted(env.items())))
    child = compiler.process.pid
    entry = {"module": "qvac_grid_triton_kernels.fixture", "function": "kernel",
             "tensor_args": 1, "args": [32], "kwargs": {}}
    try:
        first = compiler.compile(entry, work / "first.so")
        bad = dict(entry, args=[-1])
        try:
            compiler.compile(bad, work / "bad.so")
        except RuntimeError as error:
            assert "invalid rows" in str(error)
        else:
            raise AssertionError("failed compile was accepted")
        assert not (work / "bad.so").exists()
        other = dict(entry, args=[64])
        compiler.compile(other, work / "other.so")
        assert compiler.process.pid == child and compiler.process.poll() is None
        assert (work / "imports").read_text().splitlines() == [str(child)]
        expected = json.loads((work / "other.so").read_text())
        assert expected["tir"]["rows"] == 64
        assert expected["options"]["target"] == {"kind": "cuda", "arch": "sm_90a"}
        assert first["tvm_runtime"] == str(fake / "libtvm_runtime.so")
        # The one-shot API must export the same options and specialization.
        subprocess.run([sys.executable, str(root / "tools/aot/tilelang_kernels.py"),
                        "compile-one", "--entry", json.dumps(other), "--arch", "90",
                        "--output", str(work / "one.so")], env=env, check=True,
                       capture_output=True, text=True)
        assert json.loads((work / "one.so").read_text()) == expected
    finally:
        compiler.close()
    assert compiler.process.returncode == 0, "EOF did not close child cleanly"
    compiler.close()  # explicit close and sidecar atexit cleanup may both run
print("reused imports, independent requests, failure recovery, one-shot parity and EOF passed")
