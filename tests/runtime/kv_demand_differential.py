"""Request demand and chunk search against upstream's hash-checked demand.py."""
import ast
import dataclasses
import hashlib
import math
import os
from pathlib import Path
import random
import subprocess
import sys
from types import SimpleNamespace


def main():
    root = os.environ.get("QVAC_GRID_TEST_UPSTREAM_SOURCE")
    path = (Path(root) / "python/sglang/srt/mem_cache/kv/alloc/demand.py") if root else None
    if path is None or not path.is_file():
        print("QVAC_GRID_TEST_SKIPPED: target demand.py missing")
        return 77
    source = path.read_bytes()
    assert hashlib.sha256(source).hexdigest() == (
        "1264bfa0452bfe7779ab0370a7a87efe7fb2a85de0e4dd2239a5b783b91e093c"
    ), "not the T demand.py"
    names = {"KVDemand", "retained_window_tokens", "request_demand",
             "largest_fitting_chunk", "chunk_granule", "smallest_admissible_chunk"}
    body = ast.parse("from __future__ import annotations").body
    for node in ast.parse(source).body:
        if getattr(node, "name", None) not in names:
            continue
        if isinstance(node, ast.ClassDef):
            # msgspec is a record container here; preserve every target method.
            node.bases, node.keywords = [], []
            node.decorator_list = [ast.Name(id="dataclass", ctx=ast.Load())]
        body.append(node)
    ns = dict(math=math, dataclass=dataclasses.dataclass,
              msgspec=SimpleNamespace(field=dataclasses.field,
                                      structs=SimpleNamespace(replace=dataclasses.replace)),
              ceil_align=lambda n, p: -(-n // p) * p)
    exec(compile(ast.fix_missing_locations(ast.Module(body=body, type_ignores=[])),
                 str(path), "exec"), ns)
    rng = random.Random(390999)
    lines, expected = [], []
    # Multiple named target/draft windows, nullable window/chunk, cached prefixes,
    # host hits, state/request units, retirement lags and non-power-of-two pages.
    for i in range(4096):
        page = rng.choice([1, 4, 16, 64, 128, 192])
        inp, new = rng.randrange(4097), rng.choice([0, 1, 64, 1024])
        chunk = rng.choice([-1, 0, 1, 63, 128, 512, 4096])
        w0, w1 = rng.choice([-1, 0, 1, 127, 256]), rng.choice([-1, 0, 16, 512])
        lag, evict, checkpoint, ahead = (rng.choice([0, 128, 512]),
                                        rng.choice([1, 128]), rng.choice([0, 64, 256]),
                                        rng.choice([0, 1, 2, 14]))
        states, rows = rng.randrange(4), rng.randrange(3)
        extra, cached = rng.randrange(128), rng.randrange(4097)
        hit0, hit1 = rng.randrange(512), rng.randrange(512)
        align, limit, bound = rng.choice([0, 3, 64, 256]), rng.randrange(4097), rng.randrange(8193)
        values = [inp, new, page, lag, evict, checkpoint, ahead, chunk, states, rows,
                  extra, cached, w0, w1, hit0, hit1, align, limit, bound]
        lines.append(" ".join(map(str, values)))
        kwargs = dict(windows={"target": None if w0 < 0 else w0,
                               "draft": None if w1 < 0 else w1}, page_size=page,
                      prefill_retire_lag=lag, eviction_interval=evict,
                      checkpoint_interval=checkpoint, decode_retire_lag=ahead,
                      chunk_size=None if chunk < 0 else chunk, state_slots=states,
                      request_rows=rows, extra_tokens=extra, cached_tokens=cached,
                      host_hit_lengths={"target": hit0, "draft": hit1})
        demand = ns["request_demand"](inp, new, **kwargs)
        granule = ns["chunk_granule"](page, align)
        smallest = ns["smallest_admissible_chunk"](kwargs["chunk_size"], page, align)

        def fits(n):
            trial = dict(kwargs, chunk_size=n)
            return ns["request_demand"](n, new, **trial).window_tokens["target"] <= bound

        largest = ns["largest_fitting_chunk"](fits, limit, granule)
        # Independent linear search checks the assumed monotonic bound too.
        assert largest == max([0] + [n for n in range(granule, limit + 1, granule) if fits(n)])
        expected.append([demand.full_tokens, demand.window_tokens["target"],
                         demand.window_tokens["draft"], demand.state_slots, demand.request_rows,
                         granule, -1 if smallest is None else smallest, largest])
    result = subprocess.run([sys.argv[1], "--replay"], input="\n".join(lines) + "\n",
                            text=True, capture_output=True, check=True)
    actual = [list(map(int, line.split())) for line in result.stdout.splitlines()]
    assert len(actual) == len(expected), result.stderr
    for i, (native, target) in enumerate(zip(actual, expected)):
        assert native == target, (i, lines[i], native, target)
    print("request demand/chunk search: 4096 cases exact")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
