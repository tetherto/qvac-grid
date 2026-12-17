#!/usr/bin/env python3
"""tools/aot/assemble_package.py --only merges spec entries into an existing
package: the new records are added, and every other record, data file,
FlashInfer recipe and top-level field of the manifest is kept."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "aot"))
import assemble_package  # noqa: E402
import refresh_package  # noqa: E402

OPERATION = "per_tensor_quant_fp8_true_fp16_t"  # a qwen3_5 sm90 spec entry


class AssembleOnly(unittest.TestCase):
    def test_only_keeps_existing_manifest(self):
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            built, output = root / "built", root / "package"
            built.mkdir()
            output.mkdir()
            library = built / f"libqvac_grid_jit_{OPERATION}_sm90a.so"
            library.write_bytes(b"module")
            (built / (library.name + ".provenance.json")).write_text("{}")
            kept = {"file": "libkept_sm90a.so", "semantic_operation": "kept"}
            existing = {
                "format_version": 4, "manifest_id": "old-id", "target": "sm90",
                "upstream_sglang_commit": "old", "architectures": ["A"],
                "reference_revision": "r", "qualification_revision": "q",
                "kernels": [kept], "data_files": [{"name": "serving", "file": "serving.json"}],
                "triton_runtime_compile": True, "flashinfer_modules": [{"operation": "sampling"}],
            }
            (output / "manifest.json").write_text(json.dumps(existing))
            data = root / "tuning.json"
            data.write_text("{}")
            argv = ["assemble_package.py", "--package", "qwen3_5", "--target", "sm90",
                    "--manifest-id", "new-id", "--architecture", "A",
                    "--tensor-parallel-size", "1", "--built", str(built), "--output", str(output),
                    "--only", OPERATION, "--data", f"tuning.json={data}"]
            with patch.object(sys, "argv", argv), \
                 patch.object(assemble_package, "tvm_ffi_exports",
                              return_value=["__tvm_ffi_per_tensor_quant_fp8"]), \
                 patch.object(refresh_package, "update_record",
                              side_effect=lambda record, *_: record):
                self.assertEqual(assemble_package.main(), 0)
            manifest = json.loads((output / "manifest.json").read_text())
        self.assertEqual(manifest["manifest_id"], "new-id")
        self.assertEqual((manifest["reference_revision"], manifest["qualification_revision"]),
                         ("r", "q"))
        self.assertEqual(manifest["flashinfer_modules"], existing["flashinfer_modules"])
        operations = [r["semantic_operation"] for r in manifest["kernels"]]
        self.assertEqual(sorted(operations), sorted(["kept", OPERATION]))
        added = next(r for r in manifest["kernels"] if r["semantic_operation"] == OPERATION)
        self.assertEqual(added["selectors"].get("tp_independent"), "true")
        self.assertEqual([d["name"] for d in manifest["data_files"]], ["serving", "tuning"])


if __name__ == "__main__":
    unittest.main()
