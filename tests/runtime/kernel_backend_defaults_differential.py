#!/usr/bin/env python3
"""Execute SGLang's FP4/BF16 and ordinary CUDA DSA selectors without CUDA."""
import ast
from enum import Enum
import itertools
import logging
import os
from pathlib import Path
import subprocess
import sys
from types import ModuleType, SimpleNamespace as NS
sys.path.append(str(Path(__file__).resolve().parents[2] / "tools"))
from sglang_commit import SGLANG_COMMIT  # noqa: E402

PIN = SGLANG_COMMIT


def load_functions(source, path, names, scope):
    text = subprocess.check_output([
        "git", "-C", source, "show", f"{PIN}:python/sglang/srt/{path}"], text=True)
    functions = [node for node in ast.parse(text).body
                 if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names
                 or isinstance(node, ast.Assign) and any(
                     isinstance(t, ast.Name) and t.id in names for t in node.targets)]
    assert len(functions) == len(names), (path, names)
    for function in functions:
        if not isinstance(function, ast.Assign):
            function.decorator_list = []
    tree = ast.Module(body=[ast.ImportFrom(module="__future__",
        names=[ast.alias(name="annotations")], level=0), *functions], type_ignores=[])
    exec(compile(ast.fix_missing_locations(tree), path, "exec"), scope)


def main():
    source = os.environ.get("QVAC_GRID_TEST_UPSTREAM_SOURCE")
    if not source or not Path(source).is_dir():
        print("QVAC_GRID_TEST_SKIPPED: set QVAC_GRID_TEST_UPSTREAM_SOURCE")
        return
    model_module = ModuleType("sglang.srt.configs.model_config")
    model_module.is_deepseek_dsa = lambda _: True
    # The Kimi-K3.1 predicate runs unchanged; the DSA fixture is not that family.
    text = subprocess.check_output([
        "git", "-C", source, "show", f"{PIN}:python/sglang/srt/configs/model_config.py"], text=True)
    nodes = [node for node in ast.parse(text).body
             if isinstance(node, ast.FunctionDef) and node.name in {"is_kimi_k31", "_hf_arch", "_hf_attr"}
             or isinstance(node, ast.Assign) and any(
                 isinstance(t, ast.Name) and t.id == "_KIMI_K31_ARCHS" for t in node.targets)]
    assert len(nodes) == 4
    exec(compile(ast.fix_missing_locations(ast.Module(body=[ast.ImportFrom(module="__future__",
        names=[ast.alias(name="annotations")], level=0), *nodes], type_ignores=[])),
        "configs/model_config.py", "exec"), model_module.__dict__)
    sys.modules[model_module.__name__] = model_module
    torch = ModuleType("torch")
    sys.modules["torch"] = torch
    logging.disable(logging.CRITICAL)
    model = NS(architectures=["fixture_dsa"])
    scope = dict(Fp4GemmRunnerBackend=lambda value: value, is_cuda=lambda: True,
        model_config_of=lambda _: NS(hf_config=model),
        _DEEPSEEK_FAMILY_ARCHS={"fixture_dsa"}, logger=logging.getLogger(__name__))
    load_functions(source, "layers/quantization/fp4_utils.py",
                   {"initialize_fp4_gemm_config"}, scope)
    load_functions(source, "arg_groups/overrides.py", {
        "_dsa_kv_cache_dtype_default", "_dsa_split_backend_resolution",
        "_check_dsa_backend_constraints", "_deepseek_moe_quant_resolution",
        "_moe_runner_fusion_disable"}, scope)
    scope["get_quantization_config"] = lambda _: "modelopt_fp4"
    scope["Enum"] = Enum
    # The fixture platform is CUDA, so the module's gfx95 flag evaluates False.
    scope["is_hip"] = lambda: False
    load_functions(source, "layers/quantization/unquant.py",
                   {"Bf16GemmBackend", "initialize_bf16_gemm_config", "_is_hip", "_is_gfx95",
                    "_BF16_WARP_SPLITK_TUNED_TACTICS", "_BF16_SM107_WARP_SPLITK_TUNED_TACTICS"}, scope)
    # The selector imports kernels when enabled; CPU checks record only the
    # choice, leaving actual kernels to the separately registered GPU replay.
    leaves = {
        "sglang.kernels.ops.gemm.cutedsl_bf16_gemm": ("cutedsl_bf16_gemm", "use_cutedsl_bf16_gemm"),
        "flashinfer": (), "flashinfer.gemm": ("mm_bf16",), "flashinfer.gemm.kernels": (),
        "flashinfer.gemm.kernels.dense_bf16_gemm_direct": (
            "default_tactic", "prefer_direct_bf16_gemm_sm100", "run_direct_dense"),
        "flashinfer.gemm.kernels.dense_bf16_gemm_sm100_splitk": ("SplitKTactic", "run_splitk_dense"),
        "flashinfer.gemm.kernels.dense_bf16_gemm_warp_splitk": ("WarpSplitKTactic", "run_warp_splitk_dense"),
        "flashinfer.autotuner": ("AutoTuner",)}
    for name, attributes in leaves.items():
        module = ModuleType(name)
        for attribute in attributes:
            setattr(module, attribute, NS(get=lambda: None) if attribute == "AutoTuner" else lambda *args: None)
        sys.modules[name] = module
    # The only model-name use in this family resolution is the reference's
    # architecture registration. Native receives DSA/NVFP4 capabilities from
    # the adapter.
    rows, expected = [], []
    for (major, minor), cuda_version, requested, kv in itertools.product(
        [(8, 0), (8, 9), (9, 0), (10, 0), (10, 3), (10, 7), (11, 0), (12, 0)],
        # Native builds require CUDA >= 12.8, so is_sm100 is every SM10x device.
        [12080, 13020],
        ["auto", "marlin", "flashinfer_cutedsl", "flashinfer_cutlass"],
        ["auto", "bf16", "bfloat16", "fp8_e4m3"]):
        platform = NS(is_sm100=major == 10 and cuda_version >= 12080,
                      is_hip=False, is_npu=False, is_xpu=False, device_sm=major * 10 + minor)
        scope["get_platform"] = lambda: platform
        scope["get_device_capability"] = lambda: (major, minor)
        torch.cuda = NS(get_device_capability=lambda: (major, minor))
        scope["get_exec"] = lambda: NS(kernel=NS(fp4_gemm_runner_backend=requested))
        scope["initialize_fp4_gemm_config"]()
        view = NS(kv_cache_dtype=kv, dsa_prefill_backend=None, dsa_decode_backend=None,
                  enable_hisparse=False, quantization="modelopt_fp4",
                  moe_a2a_backend="none", moe_runner_backend="auto")
        dtype = scope["_dsa_kv_cache_dtype_default"](view).get("kv_cache_dtype", kv)
        view.kv_cache_dtype = dtype
        dsa = scope["_dsa_split_backend_resolution"](view)
        moe = scope["_deepseek_moe_quant_resolution"](view).get("moe_runner_backend", "auto")
        # The method's ordinary CUDA auto fallback is Marlin on SM80/SM90;
        # other devices are resolved by the ModelOpt quantization override.
        if moe == "auto":
            moe = "marlin" if 8 <= major < 10 else "flashinfer_cutlass"
        for bf16, deterministic in itertools.product(["auto", "torch", "cutedsl"], [False, True]):
            scope["get_exec"] = lambda: NS(kernel=NS(bf16_gemm_backend=bf16,
                                                     disable_flashinfer_autotune=False),
                deterministic=NS(enable_deterministic_inference=deterministic))
            try:
                scope["initialize_bf16_gemm_config"]()
                selected_bf16 = scope["_BF16_GEMM_BACKEND"].value
            except ValueError:
                selected_bf16 = "rejected"
            rows.append(f"{major} {minor} {cuda_version} {requested} auto {kv} {bf16} {int(deterministic)}")
            expected.append(" ".join([scope["FP4_GEMM_RUNNER_BACKEND"], moe, dtype,
                dsa["dsa_prefill_backend"], dsa["dsa_decode_backend"], selected_bf16]))
    runners = ["auto", "marlin", "triton", "flashinfer_cutlass", "flashinfer_cutedsl",
               "flashinfer_trtllm", "experimental_sgl_trtllm", "flashinfer_trtllm_routed"]
    fusion = [str(int(scope["_moe_runner_fusion_disable"](NS(moe_runner_backend=runner))
                     .get("disable_shared_experts_fusion", False))) for runner in runners]
    if sys.argv[1:] == ["--reference-only"]:
        print(f"Prepared {len(rows)} pinned reference cases; native replay still required")
        return
    actual = subprocess.check_output([sys.argv[1]], input="\n".join(rows) + "\n", text=True).splitlines()
    assert len(actual) == len(expected), (len(actual), len(expected))
    for row, got, want in zip(rows, actual, expected):
        assert got == want, (row, got, want)
    actual_fusion = subprocess.check_output([sys.argv[1], "--fusion"],
        input="\n".join(runners) + "\n", text=True).splitlines()
    assert actual_fusion == fusion, (actual_fusion, fusion)
    print(f"{len(rows)} pinned FP4/MoE/DSA/BF16 resolutions and {len(fusion)} fusion policies passed")


if __name__ == "__main__":
    main()
