#!/usr/bin/env python3
"""Page-1 allocator: exact slot/free/staging order against SGLang on CPU."""
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
sys.path.append(str(Path(__file__).resolve().parents[2] / "tools"))
from sglang_commit import SGLANG_COMMIT  # noqa: E402

PIN = SGLANG_COMMIT


def reference(out):
    import torch
    import sglang
    from sglang.srt.mem_cache.allocator.token import TokenToKVPoolAllocator
    source = Path(sglang.__file__).resolve().parents[2]
    assert subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip() == PIN
    count = 0
    for sort in (False, True):
        for seed in range(10):
            rng = random.Random(seed)
            allocator = TokenToKVPoolAllocator(31, torch.int64, "cpu", None, sort)
            held, ops, trace = [], [], []
            grouped = False
            for i in range(400):
                choice = rng.randrange(10)
                result = None
                if choice < 5:
                    op = dict(op="alloc", need=rng.randrange(0, 40))
                    result = allocator.alloc(op["need"])
                    if result is not None:
                        held.append(result.clone())
                elif choice < 7 and held:
                    slots = held.pop(rng.randrange(len(held)))
                    op = dict(op="free", idx=slots.tolist())
                    allocator.free(slots)
                elif choice == 7:
                    op = dict(op="group_end" if grouped else "group_begin")
                    getattr(allocator, "free_" + op["op"])()
                    grouped = not grouped
                elif choice == 8:
                    op = dict(op="merge")
                    allocator.merge_and_sort_free()
                else:
                    if grouped:
                        allocator.free_group_end()
                        grouped = False
                    op = dict(op="clear")
                    allocator.clear()
                    held.clear()
                ops.append(op)
                trace.append(dict(out=None if result is None else result.tolist(),
                                  free=allocator.free_pages.tolist(),
                                  staged=allocator.release_pages.tolist(),
                                  avail=allocator.available_size()))
            stem = out / f"sort{int(sort)}-seed{seed}"
            stem.with_suffix(".json").write_text(json.dumps(dict(size=31, page_size=1, need_sort=sort, ops=ops)))
            stem.with_suffix(".upstream.jsonl").write_text("".join(json.dumps(row) + "\n" for row in trace))
            count += len(ops)
    print(f"upstream operations={count}")


def main():
    if sys.argv[1] == "--reference":
        reference(Path(sys.argv[2]))
        return 0
    venv, replay = map(Path, sys.argv[1:3])
    if not (venv / "bin/python").exists() or not replay.exists():
        print("QVAC_GRID_TEST_SKIPPED: upstream venv or replay missing")
        return 77
    with tempfile.TemporaryDirectory(prefix="a5-token-") as directory:
        out = Path(directory)
        subprocess.run([str(venv / "bin/python"), __file__, "--reference", directory], check=True,
                       env=dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1"))
        count = 0
        for ops in out.glob("*.json"):
            actual = subprocess.check_output([str(replay), str(ops)], text=True)
            expected = ops.with_suffix(".upstream.jsonl").read_text()
            a, b = [[json.loads(line) for line in text.splitlines()] for text in (actual, expected)]
            assert a == b, ops.name
            count += len(a)
        print(f"operations={count} seeds=10 sort=off,on status=pass")
    return 0


if __name__ == "__main__":
    sys.exit(main())
