#!/usr/bin/env python3
"""SGLang CustomAllReduceV2 outputs for the C++ process test.

  custom_all_reduce_v2_fixture.py <out.safetensors> --world N

Runs N processes (one GPU each, as tensor-parallel ranks) with a NCCL process
group, a gloo CPU group (GroupCoordinator.cpu_group, the group the
communicator is handed) and the reference code:

* can_use_custom_all_reduce_v2 (dispatch_custom_allreduce's choice) and the
  CustomAllReduceV2 it builds: its workspace in symmetric memory, with
  multicast where the devices have it;
* eager reductions of bf16 [rows, 4096] (the hidden size of DeepSeek V4
  Flash) at 1-4096 rows, a narrower [3, 1000] one and int64 token ids:
  should_custom_ar, the algorithm choose_algo picks, and the output when
  the custom all-reduce takes it;
* CUDA-graph reductions captured inside capture() and replayed with new
  inputs, as GroupCoordinator.graph_capture runs them.

It saves rank<r>.e<i>.{input,custom,pick,output,deterministic} and
rank<r>.g<i>.{input<k>,pick,output<k>}. A pick is [algo, use_graph,
use_multicast] with algo 0..3 = 1shot_push, 1shot_pull, 2shot_pull,
2shot_push (CustomAllReduceV2Algo's order). An eager case is deterministic
when two reference calls on the same input agree bit for bit.
qvac_grid_custom_all_reduce_v2_dispatch_differential must reproduce every
decision and every output (bit for bit where deterministic).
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

HIDDEN = 4096
EAGER_ROWS = (1, 7, 64, 112, 113, 512, 1024, 2048, 4096)
GRAPH_ROWS = (1, 8, 40, 128, 1024)
REPLAYS = 3
ALGOS = {"ONE_SHOT_PUSH": 0, "ONE_SHOT_PULL": 1, "TWO_SHOT_PULL": 2, "TWO_SHOT_PUSH": 3}


def make_input(shape, rank: int, seed: int, dtype=torch.bfloat16) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed * 1000 + rank)
    if dtype == torch.int64:
        return torch.randint(0, 1 << 20, shape, generator=generator)
    return torch.randn(*shape, generator=generator).to(dtype)


def pick(comm, x: torch.Tensor, graph: bool) -> torch.Tensor:
    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import choose_algo

    choice = choose_algo(comm.config, x.numel() * x.element_size(), can_use_graph=graph)
    if choice is None:
        return torch.tensor([-1, 0, 0], dtype=torch.int64)
    # hier_2shot_push is tuned only for ROCm DPX pairs.
    assert not choice.use_hier, choice
    return torch.tensor([ALGOS[choice.algo.name], int(choice.use_graph),
                         int(choice.use_multicast)], dtype=torch.int64)


def run_rank(rank: int, world: int, port: int, scratch: str) -> None:
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group("nccl", init_method=f"tcp://127.0.0.1:{port}", rank=rank,
                            world_size=world, device_id=device)
    cpu_group = dist.new_group(backend="gloo")
    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
        CustomAllReduceV2, can_use_custom_all_reduce_v2)
    from sglang.srt.runtime_context import get_parallel

    # The P2P access check (gpu_p2p_access_check) reads the world group's
    # local rank and waits on its barrier; this process has no server state.
    get_parallel().override_permanently(world_group=SimpleNamespace(
        local_rank=rank, barrier=lambda: dist.barrier(group=cpu_group)))

    prefix = f"rank{rank}."
    tensors = {f"{prefix}admitted": torch.tensor(
        [int(can_use_custom_all_reduce_v2(group=cpu_group, device=device))])}
    comm = CustomAllReduceV2(group=cpu_group, device=device)
    assert not comm.disabled, "upstream CustomAllReduceV2 is disabled on this topology"
    tensors[f"{prefix}multicast"] = torch.tensor([int(comm.config.num_mc_blocks is not None)])

    cases = [((rows, HIDDEN), torch.bfloat16, 10 + rows) for rows in EAGER_ROWS]
    cases += [((3, 1000), torch.bfloat16, 7), ((16,), torch.int64, 8)]
    for index, (shape, dtype, seed) in enumerate(cases):
        name = f"{prefix}e{index}"
        x = make_input(shape, rank, seed, dtype).to(device)
        custom = comm.should_custom_ar(x)
        tensors[f"{name}.input"] = x.cpu()
        tensors[f"{name}.custom"] = torch.tensor([int(custom)])
        tensors[f"{name}.pick"] = pick(comm, x, False)
        if custom:
            first = comm.custom_all_reduce(x)
            second = comm.custom_all_reduce(x)
            torch.cuda.synchronize()
            tensors[f"{name}.output"] = first.cpu()
            tensors[f"{name}.deterministic"] = torch.tensor(
                [int(torch.equal(first.view(torch.int16), second.view(torch.int16)))])
        dist.barrier()

    for index, rows in enumerate(GRAPH_ROWS):
        name = f"{prefix}g{index}"
        static = make_input((rows, HIDDEN), rank, 500 + rows).to(device)
        graph = torch.cuda.CUDAGraph()
        with comm.capture():
            # Warm-up outside the capture, as the graph runners do.
            comm.custom_all_reduce(static.clone())
            torch.cuda.synchronize()
            with torch.cuda.graph(graph):
                tensors[f"{name}.pick"] = pick(comm, static, comm._can_use_graph())
                out = comm.custom_all_reduce(static)
        for replay in range(REPLAYS):
            x = make_input((rows, HIDDEN), rank, 600 + 10 * rows + replay)
            static.copy_(x.to(device))
            torch.cuda.synchronize()
            dist.barrier()
            graph.replay()
            torch.cuda.synchronize()
            tensors[f"{name}.input{replay}"] = x
            tensors[f"{name}.output{replay}"] = out.cpu()
        dist.barrier()
    save_file(tensors, os.path.join(scratch, f"rank{rank}.safetensors"))
    dist.barrier()
    comm.close()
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
    nondeterministic = [name for name, value in merged.items()
                        if name.endswith(".deterministic") and value.item() == 0]
    print(f"wrote {len(merged)} tensors to {args.output} "
          f"(multicast {merged['rank0.multicast'].item()}, "
          f"{len(nondeterministic)} nondeterministic eager cases)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
