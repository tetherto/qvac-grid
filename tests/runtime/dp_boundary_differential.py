"""SGLang's unchanged Layout.sharded_over and move_rows: placement and call order."""
import ast
from dataclasses import dataclass
from enum import Enum, auto
import hashlib
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace as NS


def main():
    root = os.environ.get("QVAC_GRID_TEST_UPSTREAM_SOURCE")
    base = Path(root or "") / "python/sglang/srt/layers/layer_boundary"
    if not root or not (base / "ops.py").is_file():
        print("SKIP: QVAC_GRID_TEST_UPSTREAM_SOURCE is unavailable")
        return 77
    hashes = {"layout.py": "6548db26060958b7a9ddbf8026ea680fdb3dd8001552a69d2f66fb0d98210231",
              "ops.py": "7cfebd26331b11e346053d2b3d05bcecbf71a156137c0307bdb181c8dcace248"}
    class Struct:
        def __init_subclass__(cls, **kwargs):
            dataclass(cls, **kwargs)
    scope = dict(Enum=Enum, auto=auto, msgspec=NS(Struct=Struct))
    for name, wanted in (("layout.py", {"TokenAxis", "Layout"}), ("ops.py", {"move_rows"})):
        source = base / name
        assert hashlib.sha256(source.read_bytes()).hexdigest() == hashes[name]
        nodes = [node for node in ast.parse(source.read_text()).body if getattr(node, "name", "") in wanted]
        future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
        exec(compile(ast.fix_missing_locations(ast.Module([future, *nodes], type_ignores=[])), str(source), "exec"), scope)
    axis, layout = scope["TokenAxis"], scope["Layout"]
    axes = [axis.ATTN_DP, axis.ATTN_CP, axis.ATTN_TP]
    calls = []
    class Operand:
        def tensor_split(self, count):
            calls.append(3)
            return [self] * count
    operand = Operand()
    def call(index, value):
        calls.append(index)
        return value
    scope.update(attn_tp_gather=lambda value: call(0, value),
                 dp_gather=lambda value, batch: call(1, value),
                 _dp_scatter_step=object(),
                 to_dp_local=lambda step, batch, value: call(2, value))
    inputs, expected = [], []
    for dp, cp, tp in itertools.product((1, 2, 4), repeat=3):
        sizes = dict(zip(axes, (dp, cp, tp)))
        scope["get_parallel"] = lambda: NS(attn_tp_size=tp, attn_tp_rank=tp - 1)
        for start, end in itertools.product(range(8), repeat=2):
            def rows(bits):
                return layout.sharded_over(*(a for i, a in enumerate(axes) if bits & (1 << i)), axis_sizes=sizes)
            calls.clear()
            try:
                result = scope["move_rows"](operand, rows(start), rows(end), object())
                assert result is operand
                answer = dict(moves=list(calls))
            except NotImplementedError:
                assert not calls, "T rejected after starting communication"
                answer = dict(error=True)
            inputs.append(dict(dp=dp, cp=cp, tp=tp, **{"from": start, "to": end}))
            expected.append(answer)
    result = subprocess.run([sys.argv[1]], input="\n".join(map(json.dumps, inputs)) + "\n",
                            capture_output=True, text=True, check=True)
    actual = list(map(json.loads, result.stdout.splitlines()))
    assert len(actual) == len(expected)
    for test, native, upstream in zip(inputs, actual, expected):
        assert native == upstream, (test, native, upstream)
    print(f"T boundary placement exact: {len(actual)} cases; CPU residual/empty/ownership checks pass")
    return 0


if __name__ == "__main__":
    sys.exit(main())
