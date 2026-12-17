#!/usr/bin/env python3
"""PagedTokenToKVPoolAllocator against SGLang.

  paged_token_to_kv_pool_allocator_differential.py <upstream venv> <replay binary> <harness>

Runs tools/upstream_reference/paged_allocator_differential.py on the CPU for
seeds 0-4 x 300 operations at page sizes 4, 16 and 64, with and without
need_sort, replays every ops file through
qvac_grid_paged_token_to_kv_pool_allocator_replay and requires the two traces
(indices returned, free-list order, staged pages, available size) to be
byte-identical.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile


def main() -> int:
    venv, replay, harness = sys.argv[1:4]
    python = os.path.join(venv, "bin", "python")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    failures = []
    with tempfile.TemporaryDirectory() as scratch:
        for page in (4, 16, 64):
            for need_sort in (False, True):
                out = os.path.join(scratch, f"page{page}_{int(need_sort)}")
                subprocess.run([python, harness, "--seeds", "0-4", "--ops", "300",
                                "--page-size", str(page), "--out", out]
                               + (["--need-sort"] if need_sort else []),
                               check=True, env=env, stdout=subprocess.DEVNULL,
                               stderr=subprocess.DEVNULL)
                for seed in range(5):
                    native = subprocess.run(
                        [replay, os.path.join(out, f"ops_{seed}.json")],
                        check=True, capture_output=True, text=True).stdout
                    with open(os.path.join(out, f"upstream_{seed}.jsonl")) as f:
                        upstream = f.read()
                    if native != upstream:
                        failures.append(f"page {page} need_sort {need_sort} seed {seed}")
    for failure in failures:
        print("FAIL trace differs:", failure)
    if failures:
        return 1
    print("pages=4,16,64 need_sort=0,1 seeds=0-4 ops=300 identical")
    print("component=paged_token_to_kv_pool_allocator_differential\nstatus=pass")
    return 0


if __name__ == "__main__":
    sys.exit(main())
