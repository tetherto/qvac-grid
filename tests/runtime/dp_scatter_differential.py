"""Compare cached DP slices and padded scatter against SGLang's unchanged functions."""
import ast
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
from types import SimpleNamespace as NS


def main():
    root = os.environ.get("QVAC_GRID_TEST_UPSTREAM_SOURCE")
    source = Path(root or "") / "python/sglang/srt/layers/dp_attention.py"
    if not root or not source.is_file():
        print("SKIP: QVAC_GRID_TEST_UPSTREAM_SOURCE is unavailable")
        return 77
    assert hashlib.sha256(source.read_bytes()).hexdigest() == "cdd40bddc6709329e0ce1d9583d5c1f6a427744d4a21a2a95742a326ea5f58ea"
    try:
        import torch
    except ImportError:
        print("SKIP: CPU torch is unavailable")
        return 77
    scope = dict(torch=torch, _note_dp_gather_in_prefill_graph=lambda: None)
    names = {"get_dp_local_info", "dp_scatter", "memcpy_cpu"}
    nodes = [n for n in ast.parse(source.read_text()).body if getattr(n, "name", None) in names]
    exec(compile("from __future__ import annotations\n" + ast.unparse(ast.Module(nodes, type_ignores=[])), str(source), "exec"), scope)
    scope["memcpy"] = scope["memcpy_cpu"]
    rng, inputs, expected = random.Random(1188), [], []
    for tp, dp in ((1, 1), (2, 2), (4, 2), (4, 4), (8, 2), (8, 4), (8, 8)):
        for case in range(48):
            rank = case % tp
            counts = [rng.randrange(0, 12) for _ in range(dp)]
            if case % 3 == 0: counts[rank // (tp // dp)] = 0
            # All-gather-skipped local-only metadata is width one.
            if case % 7 == 0: counts = [counts[rank // (tp // dp)]]
            slot = 0 if len(counts) == 1 else rank // (tp // dp)
            rows = counts[slot] + case % 4
            shape = ([], [3], [2, 3])[case % 3]
            scope["dp_slot_in"] = lambda _: slot
            global_shape = [sum(counts)] + shape
            import math
            global_tokens = torch.arange(math.prod(global_shape)).reshape(global_shape)
            local_tokens = torch.full([rows] + shape, -1)
            b = NS(global_num_tokens_gpu=torch.tensor(counts), dp_local_start_pos=None, dp_local_num_tokens=None)
            scope["dp_scatter"](local_tokens, global_tokens, b)
            start, count = scope["get_dp_local_info"](b)
            inputs.append(dict(tp=tp, dp=dp, rank=rank, counts=counts, rows=rows, shape=shape))
            expected.append(dict(start=start.item(), count=count.item(), output=local_tokens.flatten().tolist()))
    result = subprocess.run([sys.argv[1]], input="\n".join(map(json.dumps, inputs)) + "\n",
                            text=True, capture_output=True, check=True)
    actual = list(map(json.loads, result.stdout.splitlines()))
    assert len(actual) == len(expected)
    for test, a, e in zip(inputs, actual, expected):
        assert a == e, dict(test=test, native=a, upstream=e)
    print(f"T DP local offsets/scatter exact: {len(actual)} cases")
    return 0


if __name__ == "__main__":
    sys.exit(main())
