#!/usr/bin/env python3
"""Run the pinned wrapper with constructor-only CPU stubs, including KDA+MLA."""
import ast
import itertools
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
sys.path.append(str(Path(__file__).resolve().parents[2] / "tools"))
from sglang_commit import SGLANG_COMMIT  # noqa: E402

PIN = SGLANG_COMMIT


class NoImports(ast.NodeTransformer):
    def visit_Import(self, node):
        return ast.copy_location(ast.Pass(), node)

    def visit_ImportFrom(self, node):
        return ast.copy_location(ast.Pass(), node)


def main():
    source = os.environ.get("QVAC_GRID_TEST_UPSTREAM_SOURCE")
    if not source or not Path(source).is_dir():
        print("QVAC_GRID_TEST_SKIPPED: set QVAC_GRID_TEST_UPSTREAM_SOURCE")
        return
    path = "python/sglang/srt/layers/attention/attention_registry.py"
    tree = ast.parse(subprocess.check_output(["git", "-C", source, "show", f"{PIN}:{path}"]))
    pinned_names = {d.args[0].value for n in tree.body if isinstance(n, ast.FunctionDef)
                    for d in n.decorator_list if isinstance(d, ast.Call)
                    and isinstance(d.func, ast.Name) and d.func.id == "register_attention_backend"}
    names = set(subprocess.check_output([sys.argv[1], "--names"], text=True).split())
    assert names - {"gdn", "kda"} == {"flashinfer", "triton", "fa3", "dsa", "dsv4", "qsa"}
    assert names - {"gdn", "kda"} <= pinned_names
    # The wrapper builds each linear backend through the pinned out-of-tree
    # override hook; run both unchanged.
    functions = [NoImports().visit(n) for n in tree.body if isinstance(n, ast.FunctionDef)
                 and n.name in {"attn_backend_wrapper", "_create_linear_attention_backend"}]
    assert len(functions) == 2
    module = ast.fix_missing_locations(ast.Module(body=functions, type_ignores=[]))
    class OtherConfig:
        pass
    for kind, draft, split in itertools.product(("gdn", "qsa", "kda"), (False, True), (False, True)):
        config = SimpleNamespace(full_attention_layer_ids=[1, 3])
        scope = {name: lambda *args: None for name in (
            "hybrid_kda_config", "mamba2_config", "kimi_linear_config", "hybrid_lightning_config")}
        scope.update({name: type(name, (), {}) for name in ("Dots3Config", "InklingModelConfig", "InklingMMConfig")})
        scope.update(
            hybrid_gdn_config=lambda _: config if kind != "kda" else None,
            mambaish_config=lambda _: config,
            glm5_next_config=lambda _: config if kind == "kda" else None,
            is_minimax_sparse=lambda _: False,
            is_npu=lambda: False, is_blackwell=lambda: False,
            current_platform=SimpleNamespace(is_out_of_tree=lambda: False),
            OOT_LINEAR_ATTENTION_BACKENDS={},
            check_environments=lambda: None,
            flashinfer_gdn_prefill_default=lambda _: None,
            resolve_linear_attn_backends=lambda **kw: None,
            GDNAttnBackend=lambda _: "gdn", KDAAttnBackend=lambda _: "kda",
            HybridLinearAttnBackend=lambda full, linear, layers: (full, linear, layers),
            QwenSparseAttnBackend=lambda _: "qsa",
            is_qwen_qsa=lambda _: kind == "qsa",
            logger=SimpleNamespace(info=lambda *args: None),
        )
        exec(compile(module, "pinned-attn-backend-wrapper", "exec"), scope)
        runner = SimpleNamespace(model_config=SimpleNamespace(hf_config=OtherConfig(), hf_text_config=OtherConfig()),
                                 use_mla_backend=kind == "kda", is_draft_worker=draft)
        full = "flashinfer/triton" if split else "flashinfer"
        full, linear, layers = scope["attn_backend_wrapper"](runner, full)
        expected = [full if layer in layers else linear for layer in range(5)]
        actual = subprocess.check_output([sys.argv[1], "--wrapper", kind, str(int(draft)), str(int(split))],
                                         text=True).splitlines()
        assert actual == expected, (kind, draft, split, actual, expected)
    print("attention registry: six pinned registrations; 12 pinned GDN/QSA/KDA wrapper cases pass")


if __name__ == "__main__":
    main()
