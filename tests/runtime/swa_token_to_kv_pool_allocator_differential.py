#!/usr/bin/env python3
"""SWATokenToKVPoolAllocator against SGLang.

  swa_token_to_kv_pool_allocator_differential.py <upstream venv> <replay binary> <harness>

Runs tools/upstream_reference/swa_allocator_differential.py on the CPU, 300
operations per sequence, over two grids: page sizes 1, 4, 16 and 64 with
full:SWA pool sizes 24:24, 24:12, 12:24 and 32:8 pages, seeds 0-4; and page
size 256 with 24:12 and 32:8, seeds 0-1 (the reference allocator's set-shaped
frees expand every slot to its page, so a 256-token page costs the CPU harness
far more per call). Both grids run with and without need_sort. Every ops file is
replayed through qvac_grid_swa_token_to_kv_pool_allocator_replay, and the two
traces (results, both sub-allocators' free lists, available sizes, the
non-zero full-to-SWA mapping entries and its trailing -1) must be
byte-identical.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile

OPS = 300
# (page sizes, full:SWA sizes in pages, seeds)
GRIDS = (
    ((1, 4, 16, 64), ((24, 24), (24, 12), (12, 24), (32, 8)), range(5)),
    ((256,), ((24, 12), (32, 8)), range(2)),
)


def main() -> int:
    venv, replay, harness = sys.argv[1:4]
    python = os.path.join(venv, "bin", "python")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    failures = []
    runs = 0
    with tempfile.TemporaryDirectory() as scratch:
        for grid, (pages, sizes, seeds) in enumerate(GRIDS):
            out_root = os.path.join(scratch, f"grid{grid}")
            subprocess.run([python, harness, "--seeds", f"{seeds[0]}-{seeds[-1]}",
                            "--ops", str(OPS), "--page-sizes", ",".join(map(str, pages)),
                            "--sizes", ",".join(f"{f}:{s}" for f, s in sizes),
                            "--need-sort", "0,1", "--out", out_root],
                           check=True, env=env, stdout=subprocess.DEVNULL)
            for page in pages:
                for full, swa in sizes:
                    for need_sort in (0, 1):
                        config = f"p{page}_f{full}_s{swa}_n{need_sort}"
                        out = os.path.join(out_root, config)
                        for seed in seeds:
                            native = subprocess.run(
                                [replay, os.path.join(out, f"ops_{seed}.json")],
                                check=True, capture_output=True, text=True).stdout
                            with open(os.path.join(out, f"upstream_{seed}.jsonl")) as f:
                                upstream = f.read()
                            runs += 1
                            if native != upstream:
                                native_lines = native.splitlines()
                                upstream_lines = upstream.splitlines()
                                first = next((i for i, (a, b) in
                                              enumerate(zip(native_lines, upstream_lines))
                                              if a != b),
                                             min(len(native_lines), len(upstream_lines)))
                                failures.append(f"{config} seed {seed}: first difference at "
                                                f"op {first}")
    for failure in failures:
        print("FAIL trace differs:", failure)
    if failures:
        return 1
    print(f"pages=1,4,16,64 x sizes=24:24,24:12,12:24,32:8 x seeds=0-4 and "
          f"page=256 x sizes=24:12,32:8 x seeds=0-1; need_sort=0,1; ops={OPS}; runs={runs} "
          "identical")
    print("component=swa_token_to_kv_pool_allocator_differential\nstatus=pass")
    return 0


if __name__ == "__main__":
    sys.exit(main())
