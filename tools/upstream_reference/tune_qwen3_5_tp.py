#!/usr/bin/env python3
"""Record SGLang GDN KKT autotuning for every valid local TP head layout.

Build/reference tool, using the checkpoint dimensions and the reference
kernel. This writes choices, not compiled DSL kernels, to the package data.
"""
import argparse
import json
from pathlib import Path

import torch
from sglang.kernels.ops.attention.fla.chunk_fwd import (
    chunk_gated_delta_rule_fwd_kkt_solve_kernel as kernel,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--flashinfer", type=Path)
    args = parser.parse_args()
    root = json.loads((args.model / "config.json").read_text())
    config = root.get("text_config", root)
    qh, kh, vh = (config[k] for k in (
        "num_attention_heads", "linear_num_key_heads", "linear_num_value_heads"))
    kvh, intermediate = config["num_key_value_heads"], config["intermediate_size"]
    dim = config["linear_key_head_dim"]
    rows = []
    for tp in range(1, min(qh, kh, vh) + 1):
        if any(value % tp for value in (qh, kh, vh, intermediate)):
            continue
        if (kvh >= tp and kvh % tp) or (kvh < tp and tp % kvh):
            continue
        h, hg = vh // tp, kh // tp
        k = torch.randn(1, 64, hg, dim, device="cuda", dtype=torch.bfloat16)
        g = torch.randn(1, 64, h, device="cuda", dtype=torch.float32)
        beta = torch.sigmoid(torch.randn_like(g))
        out = torch.zeros(1, 64, h, 64, device="cuda", dtype=torch.bfloat16)
        starts = torch.tensor([0, 64], device="cuda", dtype=torch.int32)
        chunks = torch.tensor([[0, 0]], device="cuda", dtype=torch.int32)
        kernel[(1, h)](k, g, beta, out, starts, chunks, 64,
                       H=h, Hg=hg, K=dim, BT=64, BC=16)
        torch.cuda.synchronize()
        tuner = kernel
        while not hasattr(tuner, "best_config"):
            tuner = tuner.fn
        best = tuner.best_config
        rows.append({"kernel": "chunk_gated_delta_rule_fwd_kkt_solve_kernel",
                     "key": [h, hg, dim, 16],
                     "config": {**best.kwargs, "num_warps": best.num_warps,
                                "num_stages": best.num_stages, "num_ctas": best.num_ctas}})
        print(f"TP{tp}: heads={h}/{hg}, {best}", flush=True)
    flashinfer = []
    if args.flashinfer:
        from normalize_autotune import flashinfer_rows
        flashinfer = flashinfer_rows(args.flashinfer)
    from sglang.kernels.ops.attention.extend_attention import _get_block_sizes_for_extend_attention
    hd = config["head_dim"]
    _, _, _, bm, bn, nw = _get_block_sizes_for_extend_attention(hd, hd)
    geometry = {str(hd): {"block_m": bm, "block_n": bn, "num_warps": nw, "max_kv_splits": 8}}
    args.output.write_text(json.dumps({"flashinfer": flashinfer, "triton": rows,
                                       "triton_attention": geometry}, indent=2) + "\n")


if __name__ == "__main__":
    main()
