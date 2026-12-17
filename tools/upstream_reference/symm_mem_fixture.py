#!/usr/bin/env python3
"""SGLang symmetric-memory collective outputs for the native process test.

  symm_mem_fixture.py <out.safetensors> --world N

Runs N processes (one GPU each, as tensor-parallel ranks) with a NCCL process
group and the reference code:

* triton_symm_mem_ag.create_state + all_gather_inner (the multimem.st
  logits all-gather MultimemAllGatherer launches), on DeepSeek V4's TP4
  vocab shard width (32320) at 1-128 rows and on a narrower shard;
* TorchSymmMemCommunicator.all_reduce (--enable-torch-symm-mem), multimem
  at world sizes 4/6/8 and two-shot otherwise, at 1-8192 rows of 4096.

It saves rank<r>.ag<i>.{input,output} and rank<r>.ar<i>.{input,output,
deterministic}; an all-reduce case is deterministic when two reference runs
on the same input agree bit for bit. qvac_grid_symm_mem_process_smoke must
reproduce every output (bit for bit where deterministic).
"""

from __future__ import annotations

import argparse
import os
import socket
import tempfile
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from safetensors.torch import load_file, save_file

GATHER_LOCAL = 32320
GATHER_ROWS = (1, 3, 8, 128)
REDUCE_ROWS = (1, 7, 128, 2048, 8192)
REDUCE_COLS = 4096


def make_input(rows: int, cols: int, rank: int, seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed * 1000 + rank)
    return torch.randn(rows, cols, generator=generator).to(torch.bfloat16)


def run_rank(rank: int, world: int, port: int, scratch: str) -> None:
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group("nccl", init_method=f"tcp://127.0.0.1:{port}", rank=rank,
                            world_size=world, device_id=device)
    cpu_group = dist.new_group(backend="gloo")
    from sglang.srt.distributed.device_communicators import torch_symm_mem
    from sglang.srt.distributed.device_communicators import triton_symm_mem_ag

    # TorchSymmMemCommunicator reads the server's exec config for
    # --enable-scattered-sconv (off by default).
    torch_symm_mem.get_exec = lambda: SimpleNamespace(
        comm=SimpleNamespace(enable_scattered_sconv=False))
    tensors = {}
    prefix = f"rank{rank}."
    state = triton_symm_mem_ag.create_state(group=dist.group.WORLD, rank_in_group=rank,
                                            max_tokens=128, hidden_size=GATHER_LOCAL * world)
    cases = [(rows, GATHER_LOCAL, rows) for rows in GATHER_ROWS] + [(5, 1024, 99)]
    for index, (rows, local, seed) in enumerate(cases):
        x = make_input(rows, local, rank, seed).to(device)
        out = triton_symm_mem_ag.all_gather_inner(state, x, tp_hidden_dim=local * world,
                                                  skip_entry_sync=False, safe=True)
        torch.cuda.synchronize()
        tensors[f"{prefix}ag{index}.input"] = x.cpu()
        tensors[f"{prefix}ag{index}.output"] = out.contiguous().cpu()

    comm = torch_symm_mem.TorchSymmMemCommunicator(group=cpu_group, device=device)
    assert not comm.disabled, "upstream TorchSymmMemCommunicator is disabled on this topology"
    for index, rows in enumerate(REDUCE_ROWS):
        x = make_input(rows, REDUCE_COLS, rank, 50 + rows).to(device)
        first = comm.all_reduce(x)
        second = comm.all_reduce(x)
        torch.cuda.synchronize()
        tensors[f"{prefix}ar{index}.input"] = x.cpu()
        tensors[f"{prefix}ar{index}.output"] = first.cpu()
        tensors[f"{prefix}ar{index}.deterministic"] = torch.tensor(
            [float(torch.equal(first.view(torch.int16), second.view(torch.int16)))])
    save_file(tensors, os.path.join(scratch, f"rank{rank}.safetensors"))
    dist.barrier()
    dist.destroy_process_group()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output")
    parser.add_argument("--world", type=int, default=4)
    args = parser.parse_args()
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    with tempfile.TemporaryDirectory() as scratch:
        mp.spawn(run_rank, args=(args.world, port, scratch), nprocs=args.world, join=True)
        merged = {}
        for rank in range(args.world):
            merged.update(load_file(os.path.join(scratch, f"rank{rank}.safetensors")))
    save_file(merged, args.output)
    deterministic = [name for name, value in merged.items()
                     if name.endswith(".deterministic") and value.item() == 1.0]
    print(f"wrote {len(merged)} tensors to {args.output} "
          f"({len(deterministic)} deterministic all-reduce cases)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
