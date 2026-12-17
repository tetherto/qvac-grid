#!/usr/bin/env python3
"""Python FlashInfer comparison for qvac_grid_fp8_block_trtllm_moe_replay.

Runs FlashInfer's block-FP8 MoE (DeepSeekFp8, fused DeepSeekV3 router) from
Python on the inputs the native replay dumps, with the same checkpoint layer
and TP rank, and compares the native outputs with it (pass: mean relative
error < 0.02; observed bitwise equal). Also reports both against a w8a8
block-FP8 MoE with DeepSeekV3 routing computed with plain tensor operations.

Usage: fp8_block_trtllm_moe_upstream.py REPLAY MANIFEST CHECKPOINT [LAYER] [TP] [RANK]
       fp8_block_trtllm_moe_upstream.py --dump DUMP_DIR CHECKPOINT [LAYER] [TP] [RANK]
REPLAY is qvac_grid_fp8_block_trtllm_moe_replay; it runs first (with
CUDA_DISABLE_PTX_JIT=1) and dumps into a temporary directory.
Needs torch, safetensors and the build's FlashInfer. The activations are
quantized with the SGLang kernel when it is importable (PYTHONPATH), else
with an equivalent in plain tensor operations.
"""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
from safetensors import safe_open


def group_quant(x, group=128):
    m, k = x.shape
    g = x.float().view(m, k // group, group)
    s = g.abs().amax(-1, keepdim=True).clamp_min(1e-10) / 448.0
    q = (g / s).clamp(-448, 448).to(torch.float8_e4m3fn)
    return q.view(m, k), s.squeeze(-1)


def block_dequant(w, s):
    n, k = w.shape
    return (w.float().view(n // 128, 128, k // 128, 128) * s.view(n // 128, 1, k // 128, 1)).view(n, k)


def main():
    args = sys.argv[1:]
    if args[0] == "--dump":
        dump, model, rest = Path(args[1]), Path(args[2]), args[3:]
    else:
        replay, manifest, model, rest = args[0], args[1], Path(args[2]), args[3:]
        dump = Path(tempfile.mkdtemp(prefix="fp8_trtllm_moe_"))
    layer = int(rest[0]) if len(rest) > 0 else 3
    tp = int(rest[1]) if len(rest) > 1 else 4
    rank = int(rest[2]) if len(rest) > 2 else 0
    if args[0] != "--dump":
        env = dict(os.environ, CUDA_DISABLE_PTX_JIT="1")
        code = subprocess.call([replay, manifest, str(model), str(layer), str(tp), str(rank),
                                "0", str(dump)], env=env)
        if code == 77:
            print("QVAC_GRID_TEST_SKIPPED: native replay skipped")
            return 77
        if code != 0:
            return code
    # CTest sets CUDA_DISABLE_PTX_JIT for every test; the Python side
    # needs it unset before CUDA initializes in this process.
    os.environ.pop("CUDA_DISABLE_PTX_JIT", None)
    cfg = json.loads((model / "config.json").read_text())
    E, top_k, H = cfg["n_routed_experts"], cfg["num_experts_per_tok"], cfg["hidden_size"]
    I = cfg["moe_intermediate_size"] // tp
    scale = cfg["routed_scaling_factor"]
    dev = torch.device("cuda")
    index = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    prefix = f"model.layers.{layer}.mlp."
    handles = {}

    def get(name):
        f = index[name]
        if f not in handles:
            handles[f] = safe_open(str(model / f), framework="pt", device="cpu")
        return handles[f].get_tensor(name)

    gate, up, down, gs, us, ds = [], [], [], [], [], []
    for e in range(E):
        b = f"{prefix}experts.{e}."
        gate.append(get(b + "gate_proj.weight")[rank * I:(rank + 1) * I])
        up.append(get(b + "up_proj.weight")[rank * I:(rank + 1) * I])
        down.append(get(b + "down_proj.weight")[:, rank * I:(rank + 1) * I])
        gs.append(get(b + "gate_proj.weight_scale_inv")[rank * I // 128:(rank + 1) * I // 128])
        us.append(get(b + "up_proj.weight_scale_inv")[rank * I // 128:(rank + 1) * I // 128])
        ds.append(get(b + "down_proj.weight_scale_inv")[:, rank * I // 128:(rank + 1) * I // 128])
    st = lambda xs: torch.stack(xs).contiguous().to(dev)
    gate, up, down, gs, us, ds = map(st, (gate, up, down, gs, us, ds))
    # FusedMoE weight_loader on flashinfer_trtllm: w31 ([up; gate]) order.
    w13 = torch.cat([up, gate], 1).contiguous()
    s13 = torch.cat([us, gs], 1).contiguous().float()
    w2, s2 = down, ds.float()
    bias = get(prefix + "gate.e_score_correction_bias").to(dev).float()

    try:
        from sglang.kernels.ops.quantization.fp8_kernel import per_token_group_quant_fp8
        quant_name = "sglang per_token_group_quant_fp8"
    except Exception as error:  # noqa: BLE001
        per_token_group_quant_fp8 = None
        quant_name = f"torch-native group quant ({type(error).__name__})"
    from flashinfer.fused_moe import trtllm_fp8_block_scale_moe
    print("activation quantizer:", quant_name)

    ok = True
    for t in (1, 16, 128):
        x = torch.frombuffer(bytearray((dump / f"x_{t}.bf16").read_bytes()), dtype=torch.bfloat16).view(t, H).to(dev)
        logits = torch.frombuffer(bytearray((dump / f"logits_{t}.f32").read_bytes()), dtype=torch.float32).view(t, E).to(dev)
        native = torch.frombuffer(bytearray((dump / f"out_{t}.bf16").read_bytes()), dtype=torch.bfloat16).view(t, H).to(dev)
        if per_token_group_quant_fp8 is not None:
            a_q, a_sf = per_token_group_quant_fp8(x, 128, column_major_scales=True)
        else:
            a_q, a_sf = group_quant(x)
            a_sf = a_sf.t().contiguous().t()
        out = torch.empty_like(x)
        trtllm_fp8_block_scale_moe(
            routing_logits=logits, routing_bias=bias, hidden_states=a_q,
            hidden_states_scale=a_sf.t(), gemm1_weights=w13, gemm1_weights_scale=s13,
            gemm2_weights=w2, gemm2_weights_scale=s2, num_experts=E, top_k=top_k,
            n_group=cfg["n_group"], topk_group=cfg["topk_group"], intermediate_size=I,
            local_expert_offset=0, local_num_experts=E, routed_scaling_factor=scale,
            routing_method_type=2, use_shuffled_weight=False,
            tune_max_num_tokens=1 << (t - 1).bit_length(), output=out)
        # w8a8 reference with DeepSeekV3 routing.
        scores = logits.sigmoid()
        sel = (scores + bias).topk(top_k, -1).indices
        w = scores.gather(1, sel)
        w = w / w.sum(-1, keepdim=True) * scale
        xq, xs = group_quant(x)
        xa = (xq.float().view(t, -1, 128) * xs.unsqueeze(-1)).view(t, H)
        ref = torch.zeros(t, H, device=dev)
        for e in sel.unique().tolist():
            tok, k = (sel == e).nonzero(as_tuple=True)
            r = xa[tok]
            h = torch.nn.functional.silu(r @ block_dequant(gate[e], gs[e]).t()) * (r @ block_dequant(up[e], us[e]).t())
            hq, hs = group_quant(h)
            h = (hq.float().view(len(tok), -1, 128) * hs.unsqueeze(-1)).view(len(tok), I)
            ref.index_add_(0, tok, (h @ block_dequant(down[e], ds[e]).t()) * w[tok, k].unsqueeze(1))
        rel = lambda a, b: ((a.float() - b.float()).abs().mean() / b.float().abs().mean()).item()
        exact = torch.equal(native, out)
        r_nu, r_ur, r_nr = rel(native, out), rel(out, ref), rel(native, ref)
        passed = r_nu < 0.02
        ok &= passed
        print(f"tokens={t:<4d} native_vs_upstream mean_rel={r_nu:.6f} bitwise={exact} "
              f"max_abs={(native.float() - out.float()).abs().max().item():.4g} | "
              f"upstream_vs_w8a8ref={r_ur:.5f} native_vs_w8a8ref={r_nr:.5f}  {'PASS' if passed else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
