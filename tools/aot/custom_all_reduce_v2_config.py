#!/usr/bin/env python3
"""Write CustomAllReduceV2's tuned dispatch table as package data.

The table depends on the GPU's compute capability, which
``_get_all_reduce_configs`` reads at run time. A package covers one GPU
architecture, so this tool evaluates that config module from the SGLang
source for the package's artifact target and writes the result; the runtime
then reads it with ``PackageKernels::data("custom_all_reduce_v2")`` and
contains no per-architecture logic.

Block counts derived from the SM count stay symbolic, because the SM count is
a property of the device the server runs on:

  {"sm_count": true}               num_sm
  {"sm_count": true, "max": 192}   min(192, num_sm)
  96                               a constant

The module is executed with a stand-in ``torch`` that reports the target's
compute capability and two probe SM counts; each block field is classified
from its value at both probes, and the tool fails on any other dependence.

Usage:
  custom_all_reduce_v2_config.py --sglang-source DIR --target sm103 --output FILE
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import types
from pathlib import Path

CONFIG = Path("python/sglang/srt/distributed/device_communicators/configs/"
              "custom_all_reduce_v2.py")
SMALL_SM, LARGE_SM = 1, 1_000_003


def capability(target: str) -> tuple[int, int]:
    """sm90 -> (9, 0), sm103 -> (10, 3), sm121 -> (12, 1)."""
    digits = target.removeprefix("sm").rstrip("af")
    if not digits.isdigit() or len(digits) < 2:
        raise SystemExit(f"unrecognized artifact target {target}")
    return int(digits[:-1]), int(digits[-1])


def evaluate(source: str, cap: tuple[int, int], num_sm: int) -> dict:
    """``_get_all_reduce_configs()`` for this capability and SM count."""
    torch = types.ModuleType("torch")
    # Artifact targets are CUDA architectures. The table also covers ROCm;
    # keep its platform guard intact while evaluating the CUDA branch.
    torch.version = types.SimpleNamespace(hip=None)
    torch.cuda = types.SimpleNamespace(
        get_device_capability=lambda *_: cap,
        get_device_properties=lambda *_: types.SimpleNamespace(
            multi_processor_count=num_sm))
    saved = sys.modules.get("torch")
    sys.modules["torch"] = torch
    try:
        namespace: dict = {"__name__": "custom_all_reduce_v2_config"}
        exec(compile(source, str(CONFIG), "exec"), namespace)
        return dict(namespace["_get_all_reduce_configs"]())
    finally:
        if saved is None:
            del sys.modules["torch"]
        else:
            sys.modules["torch"] = saved


def blocks(small, large, field: str):
    if small == large:
        return small
    if small == SMALL_SM and large == LARGE_SM:
        return {"sm_count": True}
    if small == SMALL_SM and isinstance(large, int):
        return {"sm_count": True, "max": large}
    raise SystemExit(f"{field}: unsupported SM-count dependence ({small}, {large})")


def heuristic(small, large, field: str) -> dict:
    if small != large:
        raise SystemExit(f"{field}: byte thresholds must not depend on the SM count")
    return {
        "one_shot_push_threshold": small.one_shot_push_threshold,
        "one_shot_pull_threshold": small.one_shot_pull_threshold,
        "two_shot_pull_threshold": small.two_shot_pull_threshold,
        "mc": [small.mc.min_bytes, small.mc.max_bytes],
        "two_shot_push_threshold": small.two_shot_push_threshold,
    }


def build_table(sglang_source: Path, target: str) -> dict:
    """The package data table for ``target`` from the given source tree."""
    path = sglang_source / CONFIG
    source = path.read_text()
    # The communicator's shared-epoch workspace (symm_workspace.py) and its
    # PushPlane constructor (registry.cuh) are the only ABI the runtime runs.
    workspace = sglang_source / "python/sglang/srt/distributed/device_communicators/symm_workspace.py"
    registry = sglang_source / "python/sglang/kernels/jit/csrc/distributed/registry.cuh"
    if not workspace.is_file():
        raise SystemExit("SGLang source has no shared-epoch communicator workspace "
                         "(symm_workspace.py); only shared_epoch_v1 is supported")
    if "TensorView, intptr_t, uint32_t>" not in registry.read_text():
        raise SystemExit("unsupported shared-workspace PushPlane constructor ABI")
    cap = capability(target)
    small = evaluate(source, cap, SMALL_SM)
    large = evaluate(source, cap, LARGE_SM)
    if small.keys() != large.keys():
        raise SystemExit("supported world sizes depend on the SM count")

    world_sizes = {}
    for world in sorted(small):
        a, b = small[world], large[world]
        world_sizes[str(world)] = {
            "graph": heuristic(a.graph, b.graph, f"world {world} graph"),
            "eager": heuristic(a.eager, b.eager, f"world {world} eager"),
            "num_push_blocks": blocks(a.num_push_blocks, b.num_push_blocks,
                                      f"world {world} num_push_blocks"),
            "num_pull_blocks": blocks(a.num_pull_blocks, b.num_pull_blocks,
                                      f"world {world} num_pull_blocks"),
            "num_mc_blocks": blocks(a.num_mc_blocks, b.num_mc_blocks,
                                    f"world {world} num_mc_blocks"),
        }
    return {
        "description": "CustomAllReduceV2 dispatch table (upstream get_all_reduce_config) "
                       "for this package's GPU architecture",
        "upstream_source": str(CONFIG),
        "upstream_source_sha256": hashlib.sha256(source.encode()).hexdigest(),
        "workspace_abi": "shared_epoch_v1",
        "target": target,
        "compute_capability": list(cap),
        "world_sizes": world_sizes,
    }


def write_table(sglang_source: Path, target: str, output: Path) -> dict:
    table = build_table(sglang_source, target)
    output.write_text(json.dumps(table, indent=2) + "\n")
    return table


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sglang-source", type=Path, required=True,
                        help="pinned SGLang source tree (qvac_grid_fetch_sglang)")
    parser.add_argument("--target", required=True, help="artifact target, e.g. sm103")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    table = write_table(args.sglang_source, args.target, args.output)
    print(f"{args.output}: world sizes {', '.join(table['world_sizes'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
