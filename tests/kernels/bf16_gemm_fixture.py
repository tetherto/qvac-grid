#!/usr/bin/env python3
"""Record the pinned ordinary unquantized BF16 linear dispatch on SM10x."""
import argparse
import hashlib
import importlib.metadata
import inspect
import json
from pathlib import Path
import subprocess

import torch
from safetensors.torch import save_file
import sys
sys.path.append(str(Path(__file__).resolve().parents[2] / "tools"))
from sglang_commit import SGLANG_COMMIT  # noqa: E402

PIN = SGLANG_COMMIT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    import sglang
    from sglang.kernels.ops.gemm import cutedsl_bf16_gemm as gemm
    from sglang.srt.layers.quantization import unquant
    from flashinfer.gemm.kernels import dense_bf16_gemm_direct as direct
    from flashinfer.gemm.kernels import dense_bf16_gemm_sm100_splitk as split
    from flashinfer.gemm.kernels import dense_bf16_gemm_warp_splitk as warp
    assert importlib.metadata.version("flashinfer-python") == "0.7.4"
    root = Path(sglang.__file__).resolve().parents[2]
    assert subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"],
                                   text=True).strip() == PIN
    sources = {}
    for module in (gemm, unquant):
        path = Path(inspect.getfile(module))
        expected = subprocess.check_output(["git", "-C", str(root), "show",
                                            f"{PIN}:{path.relative_to(root)}"])
        assert path.read_bytes() == expected, f"modified pinned source: {path}"
        sources[str(path.relative_to(root))] = hashlib.sha256(expected).hexdigest()
    # initialize_bf16_gemm_config's ordinary SM10x auto resolution: the CuTe
    # backend always enables Split-K, and SM107 adds its own warp Split-K table.
    # Avoid initializing unrelated server context; invoke its unchanged dispatcher.
    unquant._use_cutedsl_bf16_gemm = gemm.use_cutedsl_bf16_gemm
    unquant._cutedsl_bf16_gemm = gemm.cutedsl_bf16_gemm
    unquant._enable_bf16_splitk_gemm = True
    if torch.cuda.get_device_capability() == (10, 7):
        unquant._active_warp_splitk_tactics = {**unquant._BF16_WARP_SPLITK_TUNED_TACTICS,
                                               **unquant._BF16_SM107_WARP_SPLITK_TUNED_TACTICS}
        unquant._use_sm107_splitk_tactics = True
    unquant._splitk_tactic, unquant._run_splitk_dense = split.SplitKTactic, split.run_splitk_dense
    unquant._direct_default_tactic = direct.default_tactic
    unquant._prefer_direct, unquant._run_direct_dense = direct.prefer_direct_bf16_gemm_sm100, direct.run_direct_dense
    unquant._warp_splitk_tactic, unquant._run_warp_splitk_dense = warp.WarpSplitKTactic, warp.run_warp_splitk_dense
    torch.manual_seed(106)
    data, selected = {}, []
    shapes = [(2048, 4096), (4096, 4096), (6144, 4096), (1024, 512), (512, 4096),
              (256, 8192), (2560, 2560)]
    for shape, (n, k) in enumerate(shapes):
        prefix = f"shape{shape}."
        weight = torch.randn((n, k), device="cuda", dtype=torch.bfloat16) * .01
        bias = torch.randn((n,), device="cuda", dtype=torch.bfloat16)
        data[prefix + "weight"] = weight.cpu()
        data[prefix + "bias"] = bias.cpu()
        for row, m in enumerate((0, 1, 8, 33, 128, 512, 513)):
            key = prefix + f"row{row}."
            warp_selected = (m, n, k) in unquant._active_warp_splitk_tactics
            selected.append(dict(M=m, N=n, K=k, tgv=gemm.use_cutedsl_bf16_gemm(m, n, k),
                splitk=unquant.use_bf16_splitk_gemm(m, n, k),
                warp_splitk=warp_selected,
                direct=not warp_selected and unquant.use_bf16_splitk_gemm(m, n, k) and direct.prefer_direct_bf16_gemm_sm100(m, n, k)))
            for repeat in (0, 1):
                x = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
                data[key + ("input2" if repeat else "input")] = x.cpu()
                for has_bias in (False, True):
                    y = unquant._bf16_gemm_dispatch_impl(x, weight, bias if has_bias else None)
                    data[key + f"bias{int(has_bias)}." + ("output2" if repeat else "output")] = y.cpu().contiguous()
                    # Explicit --bf16-gemm-backend torch leaves the CuTe
                    # callback unbound; retain that independent control too.
                    unquant._use_cutedsl_bf16_gemm = None
                    unquant._enable_bf16_splitk_gemm = False
                    try:
                        y = unquant._bf16_gemm_dispatch_impl(x, weight, bias if has_bias else None)
                    finally:
                        unquant._use_cutedsl_bf16_gemm = gemm.use_cutedsl_bf16_gemm
                        unquant._enable_bf16_splitk_gemm = True
                    data[key + f"bias{int(has_bias)}.torch_" + ("output2" if repeat else "output")] = y.cpu().contiguous()
    args.output.mkdir(parents=True, exist_ok=True)
    save_file(data, str(args.output / "model.safetensors"))
    (args.output / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": {name: "model.safetensors" for name in data}}))
    (args.output / "source.json").write_text(json.dumps(dict(
        upstream=PIN, sources=sources, gpu=torch.cuda.get_device_name(),
        flashinfer_version=importlib.metadata.version("flashinfer-python"),
        flashinfer_sources={Path(inspect.getfile(module)).name:
            hashlib.sha256(Path(inspect.getfile(module)).read_bytes()).hexdigest()
            for module in (direct, split, warp)},
        capability=torch.cuda.get_device_capability(), shapes=shapes, selection=selected,
        cases=len(selected) * 2 * 3, backends=["auto", "cutedsl", "torch"],
        sha256=hashlib.sha256((args.output / "model.safetensors").read_bytes()).hexdigest()), indent=2))


if __name__ == "__main__":
    main()
