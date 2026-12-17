#!/usr/bin/env python3
"""Execute the pinned default resolver and its helpers unchanged, without CUDA."""
import ast
import itertools
import os
from pathlib import Path
import subprocess
import sys
from types import ModuleType, SimpleNamespace as NS
sys.path.append(str(Path(__file__).resolve().parents[2] / "tools"))
from sglang_commit import SGLANG_COMMIT  # noqa: E402

PIN = SGLANG_COMMIT


def main():
    source = os.environ.get("QVAC_GRID_TEST_UPSTREAM_SOURCE")
    if not source or not Path(source).is_dir():
        print("QVAC_GRID_TEST_SKIPPED: set QVAC_GRID_TEST_UPSTREAM_SOURCE")
        return
    scope = {"resolving_view": lambda c: c, "resolved_view": lambda c: c}
    for path, names in (
        ("arg_groups/model_override_base.py", {"get_default_attn_backend", "_forces_eagle_topk_one",
                                               "is_no_spec_infer_or_topk_one"}),
    ):
        text = subprocess.check_output([
            "git", "-C", source, "show", f"{PIN}:python/sglang/srt/{path}"])
        tree = ast.parse(text)
        funcs = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
        assert len(funcs) == len(names)
        module = ast.Module(body=[ast.ImportFrom(module="__future__",
            names=[ast.alias(name="annotations")], level=0), *funcs], type_ignores=[])
        exec(compile(ast.fix_missing_locations(module), path, "exec"), scope)
    # Only the enum imported by the unchanged name predicate is stubbed.
    spec = ModuleType("sglang.srt.speculative.spec_info")
    spec.SpeculativeAlgorithm = NS(DFLASH=NS(name="DFLASH"))
    sys.modules[spec.__name__] = spec
    rows, expected = [], []
    platforms = [(False,) * 5, *[
        tuple(i == j for i in range(5)) for j in range(5)], (True,) * 5]
    for platform, mla, cross, fi, sinks, asymmetric, heads, algorithm, topk, page in itertools.product(
        platforms, (False, True), (False, True), (False, True), (False, True),
        (False, True), (8, 16, 128), (None, "EAGLE", "DFLASH", "dflash", "unknown"),
        (None, 1, 2), (None, 1, 16)):
        sail, hopper, sm100, hip, mps = platform
        scope["current_platform"] = NS(is_out_of_tree=lambda: False)
        scope["get_platform"] = lambda: NS(is_sail=sail, is_hopper_with_cuda_12_3=hopper,
            is_sm100=sm100, is_hip=hip, has_flashinfer=fi)
        scope["is_mps"] = lambda: mps
        cfg = NS(speculative_algorithm=algorithm, speculative_eagle_topk=topk,
                 page_size=page, tp_size=2)
        model = NS(hf_config=NS(architectures=["WhisperForConditionalGeneration"] if cross else None),
            has_asymmetric_kv=asymmetric, has_attention_sinks=sinks,
            get_num_kv_heads=lambda tp: heads)
        expected.append(scope["get_default_attn_backend"](cfg, mla, model))
        rows.append(" ".join(map(str, ["-", int(cross), int(mla), *map(int, platform),
            int(fi), int(sinks), int(asymmetric), heads, algorithm or "-",
            topk if topk is not None else -1, page if page is not None else -1])))
    # An out-of-tree override takes precedence even over the cross-attention override.
    for cross in (False, True):
        scope["current_platform"] = NS(is_out_of_tree=lambda: True,
            get_default_attention_backend=lambda: "external_backend")
        model.hf_config.architectures = ["WhisperForConditionalGeneration"] if cross else []
        expected.append(scope["get_default_attn_backend"](cfg, mla, model))
        fields = rows[-1].split()
        fields[0], fields[1] = "external_backend", str(int(cross))
        rows.append(" ".join(fields))
    actual = subprocess.check_output([sys.argv[1]], input="\n".join(rows) + "\n", text=True).splitlines()
    assert len(actual) == len(expected), (len(actual), len(expected))
    for row, got, want in zip(rows, actual, expected):
        assert got == want, (row, got, want)
    print(f"{len(rows)} pinned default-backend resolutions passed")


if __name__ == "__main__":
    main()
