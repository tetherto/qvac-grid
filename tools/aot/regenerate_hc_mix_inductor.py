#!/usr/bin/env python3
"""Reproduce the Inductor kernels copied into kernels/build/python_kernels/qvac_grid/hyperconnection_mix.py.

SGLang runs torch.compile(_mix_compute) for the hyperconnection mix above
hc_mix._FUSED_MIX_MAX_ROWS rows. This script compiles the same function (copied
verbatim below) with a dynamic row count, as the CUDA graph capture of several
batch sizes makes it do, and prints each generated Triton kernel and its
autotuned configuration. Run it on a GPU host with the reference
environment's torch and Triton:

  TORCHINDUCTOR_CACHE_DIR=<scratch dir> python tools/aot/regenerate_hc_mix_inductor.py \
      --hc 4 --hidden 2560 --lowrank 320
"""

import argparse
import json
import os
from pathlib import Path

import torch
import torch.nn.functional as F


def _mix_compute(
    hyper_input_normed: torch.Tensor,
    input_mix_weight_down: torch.Tensor,
    input_mix_weight_up: torch.Tensor,
    hc: int,
    hs: int,
) -> torch.Tensor:
    input_mix_weight = F.silu(
        F.linear(hyper_input_normed, input_mix_weight_down) / hc
    )
    input_mix_weight = F.linear(input_mix_weight, input_mix_weight_up)
    input_mix_weight = torch.sigmoid(input_mix_weight)
    input_mix_weight = input_mix_weight.unflatten(-1, (hc, hs))
    output = (
        input_mix_weight * hyper_input_normed.unflatten(-1, (hc, hs))
    ).mean(dim=-2)
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--hc", type=int, required=True)
    parser.add_argument("--hidden", type=int, required=True)
    parser.add_argument("--lowrank", type=int, required=True)
    parser.add_argument("--upstream-source", type=Path, help="regenerate the selected oracle's actual function body")
    args = parser.parse_args()
    cache = os.environ.get("TORCHINDUCTOR_CACHE_DIR")
    if not cache:
        parser.error("set TORCHINDUCTOR_CACHE_DIR to an empty scratch directory")

    eager = _mix_compute
    if args.upstream_source:
        from inductor_reference import source_function, provenance
        source = args.upstream_source/'python/sglang/srt/layers/hyperconnection.py'
        eager = source_function(source, '_mix_compute', dict(torch=torch, F=F))
    compiled = torch.compile(eager)
    device, dtype = torch.device("cuda"), torch.bfloat16
    width = args.hc * args.hidden
    down = torch.randn(args.lowrank, width, device=device, dtype=dtype)
    up = torch.randn(width, args.lowrank, device=device, dtype=dtype)
    # The first call compiles a static graph; the second shape recompiles it
    # with a dynamic row count, which is what serving replays.
    for rows in (32, 24, 20):
        compiled(torch.randn(rows, width, device=device, dtype=dtype), down, up,
                 args.hc, args.hidden)

    if args.upstream_source:
        provenance(cache, source, '_mix_compute', dict(rows=[32, 24, 20], hc=args.hc,
                   hidden=args.hidden, lowrank=args.lowrank))

    for source in sorted(Path(cache).rglob("*.py")):
        text = source.read_text()
        if "def triton_poi_fused" not in text or "def call(" in text:
            continue
        if "xnumel = " in text.split("@triton.jit", 1)[1].split("\n", 3)[2]:
            continue  # static-shape variant
        tuned = [json.loads(p.read_text()) for p in source.parent.glob("*.best_config")]
        print(f"# {source}")
        for config in tuned:
            print(f"# autotuned: XBLOCK {config.get('XBLOCK')}, num_warps "
                  f"{config['num_warps']}, num_stages {config['num_stages']}")
        print(text.split("@triton.jit", 1)[1])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
