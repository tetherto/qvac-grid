#!/usr/bin/env python3
"""Reproduce the Inductor kernel copied into kernels/build/python_kernels/qvac_grid/scaling_penalties.py.

SGLang runs apply_scaling_penalties under torch.compile(dynamic=True). This
script compiles the same function (copied verbatim below) for two batch
shapes, as serving does, and prints each generated Triton kernel and its
autotuned configuration. Run it on a GPU host with the reference
environment's torch and Triton:

  TORCHINDUCTOR_CACHE_DIR=<scratch dir> python tools/aot/regenerate_scaling_penalties_inductor.py
"""

import argparse
import json
import os
from pathlib import Path

import torch


@torch.compile(dynamic=True)
def apply_scaling_penalties(logits, scaling_penalties):
    logits[:] = torch.where(
        logits < 0,
        logits * scaling_penalties,
        logits / scaling_penalties,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--vocab", type=int, default=151936)
    parser.add_argument("--upstream-source", type=Path, help="regenerate the selected oracle's actual function body")
    args = parser.parse_args()
    cache = os.environ.get("TORCHINDUCTOR_CACHE_DIR")
    if not cache:
        parser.error("set TORCHINDUCTOR_CACHE_DIR to an empty scratch directory")

    compiled = apply_scaling_penalties
    if args.upstream_source:
        from inductor_reference import source_function, provenance
        source = args.upstream_source/'python/sglang/srt/sampling/penaltylib/repetition_penalty.py'
        eager = source_function(source, 'apply_scaling_penalties', dict(torch=torch))
        compiled = torch.compile(eager, dynamic=True)
    for rows in (3, 5):
        logits = torch.randn(rows, args.vocab, device="cuda") * 8
        scaling = torch.rand(rows, args.vocab, device="cuda") + 0.5
        compiled(logits, scaling)

    if args.upstream_source:
        provenance(cache, source, 'apply_scaling_penalties', dict(rows=[3, 5], vocab=args.vocab))

    for source in sorted(Path(cache).rglob("*.py")):
        text = source.read_text()
        if "def triton_poi_fused" not in text or "def call(" in text:
            continue
        tuned = [json.loads(p.read_text()) for p in source.parent.glob("*.best_config")]
        print(f"# {source}")
        for config in tuned:
            print(f"# autotuned: XBLOCK {config.get('XBLOCK')}, num_warps "
                  f"{config['num_warps']}, num_stages {config['num_stages']}")
        print(text.split("@triton.jit", 1)[1])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
