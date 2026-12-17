#!/usr/bin/env python3
"""Spec entries derived from an upstream JIT cache keep its exact build."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/upstream_reference"))
from jit_specs_from_cache import cached_entries, same_build  # noqa: E402

CSRC = "/sgl-workspace/sglang/python/sglang/kernels/jit/csrc"
DEFAULTS = ("-Xcompiler -fPIC -gencode=arch=compute_103a,code=sm_103a -DSGL_CUDA_ARCH=1030 "
            "-std=c++20 -O3 --expt-relaxed-constexpr -I/venv/tvm_ffi/include "
            "-I/sgl-workspace/sglang/python/sglang/kernels/jit/include")


def write_module(root: Path, name: str, header: str, exports: list[tuple[str, str]], extra: str = ""):
    build = root / f"sgl_kernel_jit_{name}" / "build-0" / "deps-0"
    build.mkdir(parents=True)
    lines = ['#include <tvm/ffi/function.h>', f'#include "{CSRC}/{header}"', "namespace sglang {"]
    lines += [f"TVM_FFI_DLL_EXPORT_TYPED_FUNC({e}, ({k}));" for e, k in exports]
    (build / "cuda.cu").write_text("\n".join(lines + ["}"]) + "\n")
    (build / "build.ninja").write_text(f"cxx = c++\ncudaflags = {DEFAULTS} {extra}\n")


class JitSpecsFromCache(unittest.TestCase):
    def test_default_flags_drop_and_extras_classify(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_module(root, "dpsk_v4_c1_decode_512_64_256_V4_true", "deepseek_v4/c1.cuh",
                         [("decode_fusion", "FlashCompress1Kernel<512, 64, 256, V4, true>::run_decode_fusion")])
            write_module(root, "deep_select_topk_x", "deep_select/entry.cuh",
                         [("topk", "Select<1024, 8>::run")],
                         f"--use_fast_math -I{CSRC}/deep_select/vendor "
                         "-I/venv/flashinfer/data/cutlass/include -I/venv/deep_gemm/include")
            c1, select = sorted(cached_entries(root, "sm103", "deepseek_v41_tp4"),
                                key=lambda e: e["id"], reverse=True)
            self.assertEqual(c1["cuda_files"], ["deepseek_v4/c1.cuh"])
            self.assertEqual(c1["extra_cuda_cflags"], [])
            self.assertNotIn("include_dirs", c1)
            self.assertEqual(c1["output"], "libqvac_grid_jit_dpsk_v4_c1_decode_512_64_256_V4_true")
            self.assertEqual(select["extra_cuda_cflags"], ["--use_fast_math"])
            self.assertEqual(select["include_dirs"], ["deep_select/vendor"])
            self.assertEqual(select["include_dependencies"], ["cutlass"])

    def test_unknown_include_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_module(root, "m", "deepseek_v4/c2.cuh", [("run", "K::run")], "-I/opt/elsewhere")
            with self.assertRaisesRegex(ValueError, "unrecognised include path"):
                cached_entries(root, "sm103", "p")

    def test_existing_spec_entry_must_match_upstream(self):
        entry = {"cuda_files": ["deepseek_v4/topk_v2.cuh"], "wrappers": [["plan", "TopKKernel<true>::plan"]]}
        self.assertTrue(same_build(dict(entry, wrappers=[["plan", "TopKKernel< true >::plan"]]), entry))
        self.assertFalse(same_build(dict(entry, cuda_files=["deepseek_v4/topk.cuh"]), entry))

    def test_spec_tree_entries_round_trip(self):
        # Every SM103 V4.1 entry in the checked-in spec has the generator's shape.
        spec = json.loads((Path(__file__).resolve().parents[2] / "kernels/specs/tvm_ffi_modules.json").read_text())
        rows = [m for m in spec["modules"] if "deepseek_v41_tp4" in m["packages"]]
        self.assertEqual(len(rows), 52)
        for row in rows:
            self.assertIn("sm103", row["targets"])
            self.assertTrue(row["cuda_files"] and row["wrappers"], row["id"])


if __name__ == "__main__":
    unittest.main()
