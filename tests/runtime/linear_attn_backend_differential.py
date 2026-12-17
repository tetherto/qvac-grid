#!/usr/bin/env python3
"""Execute unchanged selector bodies in upstream with hardware/kernel leaves stubbed."""
import ast
from enum import Enum
import itertools
import os
from pathlib import Path
import subprocess
import sys
from types import ModuleType, SimpleNamespace
sys.path.append(str(Path(__file__).resolve().parents[2] / "tools"))
from sglang_commit import SGLANG_COMMIT  # noqa: E402

PIN = SGLANG_COMMIT


def main():
    source = os.environ.get("QVAC_GRID_TEST_UPSTREAM_SOURCE")
    if not source or not Path(source).is_dir():
        print("QVAC_GRID_TEST_SKIPPED: set QVAC_GRID_TEST_UPSTREAM_SOURCE")
        return

    def load(path, names, scope):
        text = subprocess.check_output(["git", "-C", source, "show",
            f"{PIN}:python/sglang/srt/layers/attention/linear/{path}.py"])
        nodes = [n for n in ast.parse(text).body
                 if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in names]
        assert len(nodes) == len(names)
        tree = ast.Module(body=[ast.ImportFrom(module="__future__",
            names=[ast.alias(name="annotations")], level=0), *nodes], type_ignores=[])
        exec(compile(ast.fix_missing_locations(tree), path, "exec"), scope)

    context = SimpleNamespace(mamba=None, deterministic=SimpleNamespace(enable_deterministic_inference=False))
    hardware = SimpleNamespace(cuda=True, xpu=False, cp=False, verify=False, major=9, available=True)
    schedule = SimpleNamespace(chunked_prefill_size=8192, enable_dynamic_chunking=False)
    dtype = SimpleNamespace(float32=0, bfloat16=1)
    torch = SimpleNamespace(cuda=SimpleNamespace(get_device_capability=lambda: (hardware.major, 0)),
                            version=SimpleNamespace(cuda="13.0"), **vars(dtype))
    scope = {"Enum": Enum, "LinearAttnBackends": lambda **kw: SimpleNamespace(**kw),
             "get_exec": lambda: context, "rank0_log": lambda *a: None,
             "get_schedule": lambda: schedule, "torch": torch, "STATE_PART": "state",
             "hybrid_gdn_config": lambda x: x,
             "is_cuda": lambda: hardware.cuda, "is_xpu": lambda: hardware.xpu}
    load("utils", {"LinearAttnKernelBackend", "resolve_linear_attn_backends"}, scope)
    class Triton:
        pass
    class FlashInfer:
        def __init__(self): self.supports_target_verify = hardware.verify
    class CuteDSL:
        def __init__(self): self.supports_prefill = hardware.cp
    class Xpu:
        pass
    scope["TritonGDNKernel"] = Triton
    for name, cls, attr in (("gdn_flashinfer", FlashInfer, "FlashInferGDNKernel"),
                            ("gdn_cutedsl", CuteDSL, "CuteDSLGDNKernel"),
                            ("gdn_xpu", Xpu, "XpuGDNKernel")):
        module = ModuleType("sglang.srt.layers.attention.linear.kernels." + name)
        setattr(module, attr, cls)
        module.is_flashinfer_gdn_prefill_available = lambda: hardware.available
        sys.modules[module.__name__] = module
    load("gdn_backend", {"GDNKernelDispatcher", "flashinfer_gdn_prefill_default",
                          "_validate_gdn_linear_attn_backends"}, scope)
    enum = scope["LinearAttnKernelBackend"]
    def native(*args):
        return subprocess.check_output([sys.argv[1], *map(str, args)], text=True).strip()
    count = 0
    for base, decode, prefill, verify, default in itertools.product(
            ("triton", "flashinfer", "cutedsl"), ("", "triton", "flashinfer"),
            ("", "triton", "flashinfer"), ("", "triton", "flashinfer"), ("", "flashinfer")):
        context.mamba = SimpleNamespace(linear_attn_backend=base,
            linear_attn_decode_backend=decode or None, linear_attn_prefill_backend=prefill or None,
            linear_attn_verify_backend=verify or None)
        b = scope["resolve_linear_attn_backends"](default or None)
        expected = f"{b.decode.value} {b.prefill.value} {b.verify.value}"
        assert native("resolve", base, decode, prefill, verify, default) == expected
        count += 1
    names = {Triton: "triton", FlashInfer: "flashinfer", CuteDSL: "cutedsl", Xpu: "intel_xpu"}
    for decode, prefill, verify, cuda, xpu, cp, mtp in itertools.product(
            ("triton", "flashinfer", "cutedsl", "intel_xpu", "helion", "unknown"),
            ("triton", "flashinfer", "cutedsl"), ("", "triton", "flashinfer"),
            (0, 1), (0, 1), (0, 1), (0, 1)):
        hardware.cuda, hardware.xpu, hardware.cp, hardware.verify = cuda, xpu, cp, mtp
        actual = native("kernels", decode, prefill, verify, cuda, xpu, cp, mtp)
        try:
            d = scope["GDNKernelDispatcher"](enum(decode), enum(prefill), enum(verify) if verify else None)
        except ValueError:
            assert actual.startswith("ERROR"), actual
        else:
            expected = " ".join(names[type(k)] for k in (
                d.decode_kernel, d.extend_kernel, d.verify_kernel, d._get_target_verify_kernel(object())))
            assert actual == expected, (decode, prefill, verify, actual, expected)
        count += 1
    # Boundary values and each auto-default predicate, including no CUDA version.
    domain_cases = [dict(major=9, cuda=13, deterministic=0, dynamic=0, chunk=8192,
                        key=128, value=128, dtype=0, available=1, base="triton", prefill="")]
    for field, values in {"major": [0, 8, 10, 12], "cuda": [0, 12], "deterministic": [1],
            "dynamic": [1], "chunk": [0, 1, 32768, 32769], "key": [64, 256],
            "value": [64, 256], "dtype": [1, 2], "available": [0],
            "base": ["flashinfer"], "prefill": ["triton", "flashinfer"]}.items():
        domain_cases.extend(domain_cases[0] | {field: value} for value in values)
    domain_cases.extend(domain_cases[0] | dict(major=10, dtype=1, cuda=cuda, chunk=chunk)
                        for cuda, chunk in itertools.product((0, 12, 13), (0, 1, 8192, 8193)))
    for p in domain_cases:
        hardware.cuda = p["major"] > 0; hardware.major = p["major"]; hardware.available = p["available"]
        torch.version.cuda = f'{p["cuda"]}.0' if p["cuda"] else None
        context.mamba = SimpleNamespace(linear_attn_backend=p["base"], linear_attn_prefill_backend=p["prefill"] or None)
        context.deterministic.enable_deterministic_inference = p["deterministic"]
        schedule.chunked_prefill_size = p["chunk"]; schedule.enable_dynamic_chunking = p["dynamic"]
        runner = SimpleNamespace(model_config=SimpleNamespace(linear_key_head_dim=p["key"],
            linear_value_head_dim=p["value"]), token_to_kv_pool=SimpleNamespace(layer_router=SimpleNamespace(
                part_view=lambda _: SimpleNamespace(mamba_cache=SimpleNamespace(temporal=SimpleNamespace(dtype=p["dtype"]))))))
        for selected in ("triton", "flashinfer"):
            actual = native("default", p["base"], p["prefill"], *(p[k] for k in
                ("major", "cuda", "deterministic", "dynamic", "chunk", "key", "value", "dtype", "available")), selected)
            try:
                expected = scope["flashinfer_gdn_prefill_default"](runner) or ""
                scope["_validate_gdn_linear_attn_backends"](SimpleNamespace(prefill=enum(selected)))
            except ValueError:
                assert actual.startswith("ERROR"), actual
            else:
                assert actual == expected, (p, actual, expected)
            count += 1
    # KDA has a different default domain; execute its unchanged policy bodies.
    class BailingHybridConfig:
        pass
    module = ModuleType("sglang.srt.configs.bailing_hybrid")
    module.BailingHybridConfig = BailingHybridConfig
    sys.modules[module.__name__] = module
    module = ModuleType("sglang.srt.configs.hybrid_arch")
    module.hybrid_kda_config = lambda value: value
    sys.modules[module.__name__] = module
    scope["CudaGraphBackend"] = SimpleNamespace(FULL="full")
    torch.cuda.get_device_capability = lambda: (hardware.major, hardware.minor)
    load("kda_backend", {"flashinfer_kda_prefill_default", "_validate_flashinfer_kda_prefill"}, scope)
    for (major, minor), cuda, safe, deterministic, overlap, full, base in itertools.product(
            ((9, 0), (10, 0), (10, 3), (10, 1), (12, 0)), (0, 1), (0, 1),
            (0, 1), (0, 1), (0, 1), ("triton", "flashinfer")):
        hardware.major, hardware.minor, hardware.cuda = major, minor, cuda
        context.mamba = SimpleNamespace(linear_attn_backend=base)
        context.deterministic.enable_deterministic_inference = deterministic
        context.overlap = SimpleNamespace(enable_two_batch_overlap=overlap)
        context.graph = SimpleNamespace(cuda_graph_config=SimpleNamespace(
            prefill=SimpleNamespace(backend="full" if full else "breakable")))
        runner = SimpleNamespace(model_config=SimpleNamespace(
            linear_attn_config={"gate_lower_bound": -5. if safe else None}))
        expected = scope["flashinfer_kda_prefill_default"](runner) or ""
        actual = native("kda-default", base, major, minor, cuda, safe, deterministic,
                        overlap, full, 64, 0)
        assert actual == expected, (major, minor, cuda, safe, deterministic, overlap, full, base, actual, expected)
        count += 1
    for chunk, overlap, full in itertools.product((0, 1, 32, 64, 256, 33), (0, 1), (0, 1)):
        actual = native("kda-default", "triton", 10, 3, 1, 1, 0, overlap, full, chunk, 1)
        try:
            scope["_validate_flashinfer_kda_prefill"](chunk_size=chunk,
                enable_two_batch_overlap=overlap,
                prefill_cuda_graph_backend="full" if full else "breakable")
        except ValueError:
            assert actual.startswith("ERROR"), actual
        else:
            assert actual == "flashinfer", actual
        count += 1
    print(f"GDN/KDA backend resolution: {count} pinned upstream differential cases passed")


if __name__ == "__main__":
    main()
