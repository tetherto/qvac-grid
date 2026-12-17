#!/usr/bin/env python3
"""Record the pinned TRT-LLM MoE activation quantizer, including graph inputs."""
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
    args = p.parse_args()
    import sglang
    from sglang.srt.layers.quantization import fp4_utils
    from sglang.srt.layers.moe.moe_runner import flashinfer_trtllm
    root = Path(sglang.__file__).resolve().parents[2]
    sources = {}
    for module in (fp4_utils, flashinfer_trtllm):
        path = Path(inspect.getfile(module))
        rel = str(path.relative_to(root))
        expected = subprocess.check_output(["git", "-C", str(root), "show", f"{PIN}:{rel}"])
        assert path.read_bytes() == expected, f"modified pinned source: {path}"
        sources[rel] = hashlib.sha256(expected).hexdigest()
    assert fp4_utils._flashinfer_fp4_quantize_backend == "cute-dsl"
    torch.manual_seed(92)
    data = {}
    cases = 0
    # Checkpoint hidden width, a wider projection and non-tile-aligned K.
    for k in (4096, 6144, 272):
        for m in (0, 1, 2, 8, 33, 512, 4096):
            key = f"case{cases}."
            for repeat in (0, 1):
                suffix = "2" if repeat else ""
                x = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
                scale = torch.tensor([.8 if repeat else 1.25], device="cuda")
                values, scales = flashinfer_trtllm.quantize_hidden_states_fp4(x, scale)
                for name, tensor in dict(input=x, scale=scale, values=values, scales=scales).items():
                    data[key + name + suffix] = tensor.cpu().contiguous()
            cases += 1
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "model.safetensors"
    save_file(data, str(path))
    (args.output / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": {name: path.name for name in data}}))
    (args.output / "source.json").write_text(json.dumps(dict(
        upstream=PIN, gpu=torch.cuda.get_device_name(), sources=sources, cases=cases,
        sha256=hashlib.sha256(path.read_bytes()).hexdigest()), indent=2))


if __name__ == "__main__":
    main()
