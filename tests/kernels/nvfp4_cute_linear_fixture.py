#!/usr/bin/env python3
"""Record SGLang's ModelOpt W4A4 CuTe dispatch on the measured GPU."""
import argparse
import hashlib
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
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--tuning", type=Path, help="Replay the packaged CuTe winners")
    args = p.parse_args()
    import sglang
    from sglang.srt.layers.quantization import fp4_utils, modelopt_quant
    root = Path(sglang.__file__).resolve().parents[2]
    assert subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"],
                                   text=True).strip() == PIN
    for module in (fp4_utils, modelopt_quant):
        path = Path(inspect.getfile(module))
        expected = subprocess.check_output(["git", "-C", str(root), "show",
                                            f"{PIN}:{path.relative_to(root)}"])
        assert path.read_bytes() == expected, f"modified pinned source: {path}"
    fp4_utils.FP4_GEMM_RUNNER_BACKEND = fp4_utils.Fp4GemmRunnerBackend.FLASHINFER_CUTEDSL
    from flashinfer import fp4_quantize
    from flashinfer.quantization import block_scale_interleave
    torch.manual_seed(91)
    data = {}
    tuning = json.loads(args.tuning.read_text()) if args.tuning else {}
    if "tables" in tuning:
        gpu = torch.cuda.get_device_name()
        matches = [t for t in tuning["tables"] if t.get("_metadata", {}).get("gpu") in (gpu, "*")]
        if len(matches) != 1:
            raise ValueError(f"expected one autotune table for {gpu}, found {len(matches)}")
        tuning = matches[0]
    rows = [r for r in tuning.get("flashinfer", [])
            if r["op"] == "fp4_gemm" and r["runner"] == "CuteDSLFp4GemmRunner"]
    def bucket(m):
        if m <= 256 or m > 4096:
            return 1 << (m - 1).bit_length()
        step = 256 if m <= 2048 else 512
        return (m + step - 1) // step * step
    def tuple_tactic(value):
        return tuple(map(tuple_tactic, value)) if isinstance(value, list) else value
    # Dense FFN local TP2/TP4 geometry and an unrelated synthetic geometry.
    shapes = [(4096, 12288), (6144, 4096), (4096, 6144), (3072, 4096), (512, 256)]
    if args.tuning:
        shapes = sorted(set(shapes) | {(r["k"], r["n"]) for r in rows})
    from flashinfer.gemm import gemm_base
    major, minor = torch.cuda.get_device_capability()
    runner = gemm_base._cute_dsl_gemm_fp4_runner(major, minor, True, torch.bfloat16, True)
    replayed = set()
    for shape, (k, n) in enumerate(shapes):
        prefix = f"shape{shape}."
        weight = torch.randint(0, 256, (n, k // 2), device="cuda", dtype=torch.uint8)
        scales = (torch.rand((n, k // 16), device="cuda") * .1 + .01).to(torch.float8_e4m3fn)
        # ModelOpt takes the maximum across fused logical shards.
        global_scale = torch.tensor([.5, .75], device="cuda")
        input_scale = torch.tensor([.75, 1.25], device="cuda")
        swizzled = block_scale_interleave(scales.view(torch.uint8)).reshape(n, k // 16)
        for name, tensor in dict(weight=weight, weight_scale=scales, weight_scale_2=global_scale,
                                 input_scale=input_scale, swizzled_scales=swizzled).items():
            data[prefix + name] = tensor.cpu().contiguous()
        ms = {1, 2, 8, 33, 512, 4096}
        ms.update(r["m_bucket"] for r in rows if (r["k"], r["n"]) == (k, n))
        for row, m in enumerate(sorted(ms)):
            key = prefix + f"row{row}."
            for repeat in (0, 1):
                x = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
                values, sf = fp4_quantize(x, input_scale.max().reciprocal().reshape(1),
                                          backend="cute-dsl")
                alpha = input_scale.max() * global_scale.max()
                if args.tuning:
                    winner = next((r for r in rows if (r["m_bucket"], r["n"], r["k"])
                                   == (bucket(m), n, k)), None)
                    tactic = tuple_tactic(winner["tactic"]) if winner else -1
                    y = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
                    runner.forward([values, weight.T, sf, swizzled.T, alpha, None,
                                    y, None, None, None], tactic=tactic)
                    if winner:
                        replayed.add((winner["m_bucket"], n, k))
                else:
                    y = modelopt_quant.fp4_gemm(values, weight.T, sf, swizzled.T,
                                              alpha, torch.bfloat16, n)
                data[key + ("input2" if repeat else "input")] = x.cpu()
                data[key + ("output2" if repeat else "output")] = y.cpu()
                if not repeat:
                    data[key + "values"] = values.cpu()
                    data[key + "scales"] = sf.cpu()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.tuning:
        assert len(replayed) == len(rows), (len(replayed), len(rows))
        (args.output / "tuning.json").write_text(json.dumps(tuning))
    save_file(data, str(args.output / "model.safetensors"))
    (args.output / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": {name: "model.safetensors" for name in data}}))
    (args.output / "source.json").write_text(json.dumps(dict(
        upstream=PIN, gpu=torch.cuda.get_device_name(), capability=torch.cuda.get_device_capability(),
        shapes=shapes, cases=sum(name.endswith(".input") for name in data),
        replayed_tactics=len(replayed),
        sha256=hashlib.sha256((args.output / "model.safetensors").read_bytes()).hexdigest()), indent=2))


if __name__ == "__main__":
    main()
