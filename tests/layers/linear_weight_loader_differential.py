#!/usr/bin/env python3
"""Linear-layer weight loading against SGLang.

  linear_weight_loader_differential.py <upstream venv> <replay binary> <harness>

Runs tools/upstream_reference/linear_weight_loader_differential.py on
the CPU: ReplicatedLinear, ColumnParallelLinear,
MergedColumnParallelLinear, QKVParallelLinear and RowParallelLinear at every
rank of TP 1, 2, 4 and 8, with UnquantizedLinearMethod and with one parameter
of each BasevLLMParameter class, loaded per shard, fused and with tuple shard
ids. qvac_grid_linear_weight_loader_replay must reject the same constructions
and loads and leave byte-identical parameters. The run must also have
exercised rejected loads (the reference's errors are part of the contract).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile


def main() -> int:
    venv, replay, harness = sys.argv[1:4]
    python = os.path.join(venv, "bin", "python")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    with tempfile.TemporaryDirectory() as scratch:
        subprocess.run([python, harness, "--out", scratch], check=True, env=env,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        with open(os.path.join(scratch, "stats.json")) as f:
            stats = json.load(f)
        result = subprocess.run([replay, scratch], capture_output=True, text=True)
    sys.stdout.write(result.stdout)
    sys.stderr.write(result.stderr)
    if result.returncode != 0:
        return 1
    if stats["load_errors"] == 0 or stats["construct_errors"] == 0:
        print("FAIL the run exercised no rejected constructions or loads:", stats)
        return 1
    print("PASS", stats)
    return 0


if __name__ == "__main__":
    sys.exit(main())
