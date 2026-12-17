"""CPU differential of DFlash capture selection and ring sizing against SGLang.

Executes the function bodies unchanged, without importing a serving runtime or
replacing any operation inside the oracle. No GPU is needed.
"""
import ast
import hashlib
import itertools
import json
import os
from pathlib import Path
import random
import subprocess
import sys
from typing import List
sys.path.append(str(Path(__file__).resolve().parents[2] / "tools"))
from sglang_commit import SGLANG_COMMIT  # noqa: E402

PIN = SGLANG_COMMIT
SOURCES = {
    "dflash_utils.py": (
        "296c47d4ba6a769535767ba2aad94c558419583aa8be0f3c85db88457816c3fb",
        {"build_target_layer_ids"},
    ),
    "dflash_draft_ring.py": (
        "5aa60a66345c9c4bc2f6bc350707624fe5c15d384cf6067ac9ffc9277daa15a5",
        {"draft_kv_ring_rows_per_req", "draft_kv_ring_pool_rows"},
    ),
}


def main():
    source = os.environ.get("QVAC_GRID_TEST_UPSTREAM_SOURCE")
    if not source:
        print("QVAC_GRID_TEST_SKIPPED: QVAC_GRID_TEST_UPSTREAM_SOURCE required")
        return 77
    namespace = {"List": List}
    for filename, (sha, names) in SOURCES.items():
        path = Path(source) / "python/sglang/srt/speculative" / filename
        if not path.is_file():
            print(f"QVAC_GRID_TEST_SKIPPED: missing upstream source {filename}")
            return 77
        raw = path.read_bytes()
        assert hashlib.sha256(raw).hexdigest() == sha, (PIN, filename)
        nodes = [node for node in ast.parse(raw).body
                 if isinstance(node, ast.FunctionDef) and node.name in names]
        assert {node.name for node in nodes} == names
        exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)

    cases, expected = [], []

    def add(op, a, b, c=0):
        cases.append(f"{op} {a} {b} {c}")
        try:
            if op == "layers":
                value = namespace["build_target_layer_ids"](a, b)
            elif op == "rows":
                value = namespace["draft_kv_ring_rows_per_req"](
                    window_left=a, block_size=b, dcp_size=c)
            else:
                value = namespace["draft_kv_ring_pool_rows"](
                    req_to_token_rows=a, rows_per_req=b, page_size=c)
            expected.append(value)
        except ValueError as exc:
            expected.append(f"error: {exc}")

    # Includes single-layer targets, invalid/undersized targets, duplicate
    # captures when draft depth exceeds the target, and both directions of ties.
    for target, draft in itertools.product(
            [-3, 0, *range(1, 130), 256, 512, 1024], [-1, 0, *range(1, 34)]):
        add("layers", target, draft)
    rng = random.Random(999)
    for _ in range(400):
        add("layers", rng.randint(4, 10000), rng.randint(2, 65))

    for window, block, dcp in itertools.product(
            [0, 1, 2, 7, 15, 16, 31, 32, 127, 128, 255, 256, 4095, 4096, 2**32],
            [1, 2, 3, 8, 16, 32, 65], [1, 2, 3, 4, 8, 16]):
        add("rows", window, block, dcp)
    for requests, rows, page in itertools.product(
            [0, 1, 2, 3, 8, 48, 127, 128, 1024, 2**32],
            [1, 2, 3, 17, 33, 65, 257, 4097], [1, 2, 16, 64, 128, 256]):
        add("pool", requests, rows, page)

    # Native fixed-width safety boundaries, beyond valid allocatable config.
    # The oracle uses unbounded Python integers; never permit C++ signed
    # overflow/UB.
    safeguards = [
        "rows -1 16 1", "rows 0 0 1", "rows 0 1 0",
        "rows 9223372036854775807 1 1",
        "rows 9223372036854775805 1 1",
        "pool -1 1 1", "pool 1 0 1", "pool 1 1 0",
        "pool 9223372036854775807 2 1",
        "pool 9223372036854775807 1 1",
        "pool 9223372036854775806 1 256",
    ]
    result = subprocess.run([sys.argv[1]], input="\n".join(cases + safeguards) + "\n",
                            text=True, capture_output=True, check=True, timeout=45)
    actual = result.stdout.splitlines()
    assert len(actual) == len(cases) + len(safeguards), result
    for index, (line, want) in enumerate(zip(actual, expected)):
        got = line if line.startswith("error: ") else json.loads(line)
        assert got == want, (cases[index], got, want)
    for case, line in zip(safeguards, actual[len(cases):]):
        assert line.startswith("error: "), (case, line)
    print(f"PASS T {PIN}: {len(cases)} exact geometry cases; "
          f"{len(safeguards)} native arithmetic guards")
    return 0


if __name__ == "__main__":
    sys.exit(main())
