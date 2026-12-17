"""The native MQA aliases must select the same legacy ABI as the DeepGEMM wheel."""
import copy
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/aot"))
from deep_gemm_kernels import release_entry, validate


class ReleaseAbiTest(unittest.TestCase):
    def test_identity_epilogue_removed_only_at_target(self):
        entry = dict(header="deep_gemm/impls/sm90_fp8_gemm_1d2d.cuh",
                     function="sm90_fp8_gemm_1d2d_impl",
                     template_arguments=["0"] * 19 + ["epilogue::transform::EpilogueIdentity", "128"])
        original = copy.deepcopy(entry)
        self.assertEqual(release_entry(entry, "0.2.3.post2"), original)
        target = release_entry(entry, "0.2.8")
        self.assertEqual(len(target["template_arguments"]), 20)
        self.assertEqual(target["template_arguments"][-1], "128")
        self.assertEqual(entry, original)
        self.assertEqual(release_entry(target, "0.2.8"), target)

    def test_mqa_aliases_keep_the_selected_upstream_contract(self):
        for name in ("sm90_fp8_mqa_logits", "sm90_fp8_paged_mqa_logits",
                     "sm100_mqa_logits", "sm100_paged_mqa_logits"):
            entry = dict(header=f"deep_gemm/impls/{name}.cuh", function=name,
                         template_arguments=["32", "128", "false"])
            target = release_entry(entry, "0.2.8")
            validate(target)
            self.assertEqual(target["header"], entry["header"].replace("/impls/", "/legacy/impls/"))
            self.assertEqual(target["template_arguments"], entry["template_arguments"])
            self.assertEqual(target["function"], "legacy::" + name)
            self.assertEqual(release_entry(target, "0.2.8"), target)
        # Unified MXFP4/MXFP8 sm100_mqa_logits takes 13 template arguments
        # in 0.2.8; the 0.2.3 name was sm100_bf16_mqa_logits.
        unified = dict(header="deep_gemm/impls/sm100_mqa_logits.cuh", function="sm100_mqa_logits",
                       template_arguments=["0"] * 12 + ["cutlass::float_e2m1_t"])
        self.assertEqual(release_entry(unified, "0.2.8"), unified)
        with self.assertRaises(ValueError):
            validate(dict(header="deep_gemm/legacy/../unsafe.cuh", function="f", template_arguments=["0"]))


if __name__ == "__main__":
    unittest.main()
