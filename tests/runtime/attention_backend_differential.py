#!/usr/bin/env python3
"""CPU resolution checks against SGLang's registry and HybridAttnBackend methods.

Only imports/hardware constructors are replaced; selector method bodies are
compiled unchanged. Native unavailable names must fail by name.
"""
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


def main():
    source = os.environ.get("QVAC_GRID_TEST_UPSTREAM_SOURCE")
    if not source or not Path(source).is_dir():
        print("QVAC_GRID_TEST_SKIPPED: set QVAC_GRID_TEST_UPSTREAM_SOURCE")
        return
    def read(name):
        path = "python/sglang/srt/layers/attention/" + name + ".py"
        return ast.parse(subprocess.check_output(["git", "-C", source, "show", f"{PIN}:{path}"]))
    # Execute the draft selector unchanged with hardware constructors stubbed.
    draft_tree = ast.parse(subprocess.check_output(["git", "-C", source, "show",
        f"{PIN}:python/sglang/srt/speculative/draft_utils.py"]))
    draft_cls = next(n for n in draft_tree.body if isinstance(n, ast.ClassDef)
                     and n.name == "DraftBackendFactory")
    selector = next(n for n in draft_cls.body if isinstance(n, ast.FunctionDef)
                    and n.name == "_create_backend")
    scope = {}
    exec(compile(ast.Module(body=[selector], type_ignores=[]), "pinned-draft-selector", "exec"), scope)
    for prefill, decode, override, steps, mode in itertools.product(
            ("flashinfer", "triton"), ("flashinfer", "triton"),
            ("", "flashinfer", "triton"), (0, 1, 2, 4), ("prefill", "decode")):
        scope["attention_backends"] = lambda: (prefill, decode)
        factories = {name: (lambda name=name: (name, SimpleNamespace()))
                     for name in ("flashinfer", "triton")}
        def select(which):
            return scope["_create_backend"](SimpleNamespace(draft_attn_backend=override),
                which + "_attention_backend", factories, "unsupported {backend_type}").prefill_attention_backend_str
        expected = [select(mode), str(max(0, steps - 1))] + [select("decode")] * max(0, steps - 1)
        actual = subprocess.check_output([sys.argv[1], "--draft-selection", "flashinfer",
            prefill, decode, override, str(steps), mode], text=True).split()
        assert actual == expected, (prefill, decode, override, steps, mode, actual, expected)
    registry = read("attention_registry")
    fields = ast.parse(subprocess.check_output(["git", "-C", source, "show",
        f"{PIN}:python/sglang/srt/arg_groups/fields/spec.py"]))
    default = next(n.value.value for n in ast.walk(fields) if isinstance(n, ast.AnnAssign)
                   and isinstance(n.target, ast.Name) and n.target.id == "speculative_attention_mode")
    actual_default = subprocess.check_output([sys.argv[1], "--default-spec-mode"], text=True).strip()
    assert actual_default == default, (actual_default, default)
    names = [d.args[0].value for n in registry.body if isinstance(n, ast.FunctionDef)
             for d in n.decorator_list if isinstance(d, ast.Call)
             and isinstance(d.func, ast.Name) and d.func.id == "register_attention_backend"]
    assert {"flashinfer", "triton", "fa3", "fa4"} <= set(names)
    for name in names + ["unknown_backend"]:
        actual = subprocess.check_output([sys.argv[1], "--resolve-name", name], text=True).strip()
        if name in {"flashinfer", "triton"}:
            assert actual == name, (name, actual)
        else:
            assert name in actual and "not implemented" in actual, (name, actual)
    cls = next(n for n in read("hybrid_attn_backend").body
               if isinstance(n, ast.ClassDef) and n.name == "HybridAttnBackend")
    methods = [n for n in cls.body if isinstance(n, ast.FunctionDef)
               and n.name in {"_select_backend", "target_verify_backend"}]
    tree = ast.Module(body=[ast.ImportFrom(module="__future__",
        names=[ast.alias(name="annotations")], level=0), *methods], type_ignores=[])
    scope = {}
    exec(compile(ast.fix_missing_locations(tree), "upstream_hybrid_attn_backend", "exec"), scope)
    class Mode:
        def __init__(self, value): self.value = value
        def is_decode_or_idle(self): return self.value in (2, 4)
        def is_target_verify(self): return self.value == 5
    output = subprocess.check_output([sys.argv[1]], text=True).splitlines()
    count = 0
    for line in output:
        if line.endswith("passed"):
            continue
        spec, mode, actual = line.split()
        runner = SimpleNamespace(spec_attn_is_decode=spec == "decode",
                                 prefill_backend="flashinfer", decode_backend="triton")
        runner.target_verify_backend = lambda: scope["target_verify_backend"](runner)
        expected = scope["_select_backend"](runner, Mode(int(mode)))
        assert actual == expected, (spec, mode, actual, expected)
        count += 1
    assert count == 18
    setup = ast.parse(subprocess.check_output(["git", "-C", source, "show",
        f"{PIN}:python/sglang/srt/model_executor/model_runner_components/attention_backend_setup.py"]))
    resolve = next(n for n in setup.body if isinstance(n, ast.FunctionDef)
                   and n.name == "resolve_attention_backend_strs")
    scope = {"ResolvedAttentionBackendStr": lambda **kw: SimpleNamespace(
        **({"is_draft_override": False} | kw)),
        "logger": SimpleNamespace(warning=lambda *args: None)}
    tree = ast.Module(body=[ast.ImportFrom(module="__future__",
        names=[ast.alias(name="annotations")], level=0), resolve], type_ignores=[])
    exec(compile(ast.fix_missing_locations(tree), "upstream_backend_setup", "exec"), scope)
    selections = 0
    for base, prefill, decode, draft_worker, draft in itertools.product(
            ("flashinfer", "triton"), ("", "flashinfer", "triton"),
            ("", "flashinfer", "triton"), (False, True), ("", "flashinfer", "triton")):
        # Platform/server-argument resolution precedes this function.
        scope["attention_backends"] = lambda: (prefill or base, decode or base)
        expected = scope["resolve_attention_backend_strs"](model_runner=SimpleNamespace(
            is_draft_worker=draft_worker, draft_attention_backend=draft))
        actual = subprocess.check_output([sys.argv[1], "--resolve-selection", base,
            prefill, decode, str(int(draft_worker)), draft], text=True).strip()
        wanted = f"{expected.prefill} {expected.decode} {int(expected.is_draft_override)}"
        assert actual == wanted, (base, prefill, decode, draft_worker, draft, actual, wanted)
        selections += 1
    # Execute the lifecycle bodies with trace-only leaves. No CUDA or
    # third-party import is needed, and the branch logic is not reimplemented.
    fb_source = ast.parse(subprocess.check_output(["git", "-C", source, "show",
        f"{PIN}:python/sglang/srt/model_executor/forward_mode.py"]))
    mode_cls = next(n for n in fb_source.body if isinstance(n, ast.ClassDef)
                    and n.name == "ForwardMode")
    linear_cls = next(n for n in read("hybrid_linear_attn_backend").body
                      if isinstance(n, ast.ClassDef) and n.name == "HybridLinearAttnBackend")
    lifecycle_names = {"_is_plain_extend",
        "init_forward_metadata_for_breakable_cuda_graph_capture",
        "prepare_forward_metadata_for_breakable_cuda_graph_replay"}
    methods = [n for n in linear_cls.body if isinstance(n, ast.FunctionDef)
               and n.name in lifecycle_names]
    for method in methods:
        method.decorator_list = []
    recapture = next(n for n in cls.body if isinstance(n, ast.FunctionDef)
                     and n.name == "validate_elastic_cuda_graph_recapture")
    import enum
    scope = {"IntEnum": enum.IntEnum, "auto": enum.auto}
    tree = ast.Module(body=[ast.ImportFrom(module="__future__",
        names=[ast.alias(name="annotations")], level=0), mode_cls, *methods, recapture],
        type_ignores=[])
    exec(compile(ast.fix_missing_locations(tree), "upstream_attention_lifecycle", "exec"), scope)
    class TraceLeaf:
        def __init__(self): self.trace = ""
        def init_forward_metadata(self, batch): self.trace += "out,in,"
        def init_prefill_graph_metadata(self, batch):
            self.trace += "capture_meta,"
            return object()
        def refresh_prefill_graph_metadata(self, metadata, batch): self.trace += "refresh_meta,"
        def validate_elastic_cuda_graph_recapture(self): self.trace += "recapture,"
    # Native retains the SPLIT_PREFILL wire value; compare modes by name, so
    # DLLM_EXTEND (8 in the reference, 9 native) is not confused with it.
    def native_mode(mode):
        return 9 if mode.name == "DLLM_EXTEND" else int(mode)
    lifecycle_count = 0
    for mode, (action, captured) in itertools.product(scope["ForwardMode"],
            (("capture", False), ("replay", False), ("replay", True))):
        full, linear = TraceLeaf(), TraceLeaf()
        wrapper = SimpleNamespace(full_attn_backend=full, linear_attn_backend=linear,
            _is_plain_extend=scope["_is_plain_extend"])
        batch = SimpleNamespace(forward_mode=mode)
        if action == "capture":
            scope["init_forward_metadata_for_breakable_cuda_graph_capture"](wrapper, batch)
        else:
            scope["prepare_forward_metadata_for_breakable_cuda_graph_replay"](
                wrapper, object() if captured else None, batch)
        actual = subprocess.check_output([sys.argv[1], "--lifecycle", str(native_mode(mode)),
            action, str(int(captured))], text=True).strip()
        expected = full.trace + "|" + linear.trace
        assert actual == expected, (mode, action, captured, actual, expected)
        lifecycle_count += 1
    for dllm in (False, True):
        prefill, decode = TraceLeaf(), TraceLeaf()
        scope["get_exec"] = lambda: SimpleNamespace(
            dllm=SimpleNamespace(dllm_algorithm="test" if dllm else None))
        scope["validate_elastic_cuda_graph_recapture"](SimpleNamespace(
            prefill_backend=prefill, decode_backend=decode))
        actual = subprocess.check_output([sys.argv[1], "--lifecycle", "2",
            "recapture", str(int(dllm))], text=True).strip()
        assert actual == prefill.trace + "|" + decode.trace, (dllm, actual)
        lifecycle_count += 1
    print(f"PASS: {len(names)} upstream registry names; {count} mode resolutions; "
          f"{selections} target/draft resolutions; {lifecycle_count} lifecycle cases")


if __name__ == "__main__":
    main()
