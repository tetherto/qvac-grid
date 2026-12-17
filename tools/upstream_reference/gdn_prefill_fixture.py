#!/usr/bin/env python3
"""FlashInfer GDN prefill reference outputs for the native kernel test.

  gdn_prefill_fixture.py <out.safetensors> [--device N]

Runs flashinfer.gdn_prefill.chunk_gated_delta_rule (with use_cp="auto", as
SGLang's FlashInfer GDN backend calls it) on seeded
random inputs for one per-rank GDN head layout (--heads, default 8 key and 24
value heads as Qwen4Exp and Qwen3.5 TP2; Qwen3.5 TP1 is 16 and 48), head dim
128, and saves inputs and outputs per case: case<i>.{q,k,v,alpha,
beta,initial_state,lens} and case<i>.{output,final_state}, plus
case<i>.{checkpoints,checkpoint_cu_starts,every} for the cases that ask for
state checkpoints. The cases cover FlashInfer's context-parallel path (one
and two sequences on an H100 for 24 value heads, one for 48) with short and
long chunk lengths, its non-CP path (more sequences), and checkpoints on both
paths (FlashInfer 0.7.4 writes them on the CP path too; unaligned lengths
included). The native
qvac_grid_flashinfer_gdn_prefill_smoke must reproduce them bit for bit.
"""

from __future__ import annotations

import argparse

import torch
from flashinfer.gdn_prefill import chunk_gated_delta_rule
from safetensors.torch import save_file

DIM = 128
# (sequence lengths, checkpoint every N tokens or 0)
CASES = (
    ((300,), 0),
    ((100, 200), 0),
    ((64, 130, 200), 0),
    ((100, 300, 64, 129), 0),
    ((100, 300, 64, 129), 64),
    ((512,), 64),
    ((4100,), 0),
    ((9000,), 0),
    ((3000, 1000), 0),
    ((2000, 70), 64),
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--heads", type=int, nargs=2, default=(8, 24),
                        metavar=("KEY", "VALUE"), help="Per-rank key and value heads.")
    parser.add_argument("--dispatcher", action="store_true",
                        help="Also record SGLang's normalization and log-gate inputs (requires pinned SGLang).")
    args = parser.parse_args()
    HEADS, VALUE_HEADS = args.heads
    device = torch.device("cuda", args.device)
    torch.cuda.set_device(device)
    tensors = {}
    for index, (lengths, every) in enumerate(CASES):
        generator = torch.Generator(device=device).manual_seed(index)
        tokens = sum(lengths)
        q = torch.randn(tokens, HEADS, DIM, dtype=torch.bfloat16, device=device,
                        generator=generator)
        k = torch.nn.functional.normalize(
            torch.randn(tokens, HEADS, DIM, device=device, generator=generator), dim=-1
        ).to(torch.bfloat16)
        v = torch.randn(tokens, VALUE_HEADS, DIM, dtype=torch.bfloat16, device=device,
                        generator=generator)
        alpha = torch.rand(tokens, VALUE_HEADS, device=device, generator=generator) * 0.5 + 0.5
        beta = torch.rand(tokens, VALUE_HEADS, device=device, generator=generator)
        initial = torch.randn(len(lengths), VALUE_HEADS, DIM, DIM, device=device,
                              generator=generator) * 0.1
        cu_seqlens = torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()],
                                  dtype=torch.int64, device=device)
        checkpoints = cu_starts = None
        if every:
            counts = [n // every for n in lengths]
            cu_starts = torch.tensor([0, *torch.tensor(counts).cumsum(0).tolist()],
                                     dtype=torch.int64, device=device)
            checkpoints = torch.empty(sum(counts), VALUE_HEADS, DIM, DIM, device=device)
        output, final_state = chunk_gated_delta_rule(
            q=q, k=k, v=v, g=alpha, beta=beta, scale=None, initial_state=initial,
            output_final_state=True, cu_seqlens=cu_seqlens, use_qk_l2norm_in_kernel=False,
            state_checkpoints=checkpoints, checkpoint_cu_starts=cu_starts,
            checkpoint_every_n_tokens=every)
        torch.cuda.synchronize()
        prefix = f"case{index}."
        tensors.update({
            prefix + "q": q, prefix + "k": k, prefix + "v": v, prefix + "alpha": alpha,
            prefix + "beta": beta, prefix + "initial_state": initial,
            prefix + "lens": torch.tensor(lengths, dtype=torch.int64),
            prefix + "output": output, prefix + "final_state": final_state,
        })
        if every:
            tensors.update({prefix + "checkpoints": checkpoints,
                            prefix + "checkpoint_cu_starts": cu_starts,
                            prefix + "every": torch.tensor([every], dtype=torch.int64)})
        if args.dispatcher:
            from sglang.kernels.ops.attention.fla.l2norm import l2norm_fwd
            g = alpha.log()
            dispatcher_checkpoints = torch.empty_like(checkpoints) if every else None
            dispatcher_output, dispatcher_state = chunk_gated_delta_rule(
                q=l2norm_fwd(q), k=l2norm_fwd(k), v=v, g=g.exp(), beta=beta,
                scale=None, initial_state=initial, output_final_state=True,
                cu_seqlens=cu_seqlens, use_qk_l2norm_in_kernel=False,
                state_checkpoints=dispatcher_checkpoints, checkpoint_cu_starts=cu_starts,
                checkpoint_every_n_tokens=every)
            tensors.update({prefix + "g": g, prefix + "dispatcher_output": dispatcher_output,
                            prefix + "dispatcher_state": dispatcher_state})
            if every:
                tensors[prefix + "dispatcher_checkpoints"] = dispatcher_checkpoints
    save_file({name: t.contiguous().cpu() for name, t in tensors.items()}, args.output)
    print(f"wrote {len(CASES)} cases to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
