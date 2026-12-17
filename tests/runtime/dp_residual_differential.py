"""Execute SGLang's residual/output lifecycle unchanged; compare native transitions.

Tiny CPU tensors model identity, aliasing and arithmetic. No GPU or imported
serving stack is needed; the oracle is hash-checked source, not a
reimplementation.
"""
import ast
from dataclasses import dataclass, replace
import hashlib
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace as NS, ModuleType
from typing import NamedTuple


class Tensor:
    def __init__(self, data):
        self.data = list(data)

    @property
    def shape(self):
        return (len(self.data),)

    def clone(self):
        return Tensor(self.data)

    def __add__(self, other):
        return Tensor(a + b for a, b in zip(self.data, other.data))

    def __mul__(self, scalar):
        return Tensor(a * scalar for a in self.data)

    def __iadd__(self, other):
        self.data = (self + other).data
        return self

    def mul_(self, scalar):
        self.data = (self * scalar).data
        return self

    def add_(self, other):
        self.__iadd__(other)
        return self


def main():
    root = os.environ.get("QVAC_GRID_TEST_UPSTREAM_SOURCE")
    base = Path(root or "") / "python/sglang/srt/layers/layer_boundary"
    if not root or not (base / "residual/stream.py").is_file():
        print("SKIP: QVAC_GRID_TEST_UPSTREAM_SOURCE is unavailable")
        return 77
    hashes = {
        "output.py": "52162c22b80e0f426c1b9148863262823bfd95679ed5edf6b6a329aa12310cef",
        "residual/stream.py": "03528f6343f3afdab14e6a523f6bfa304c63143104f13e43a6b7fb205f2f4e2a",
        "residual/batch.py": "e59e317451f133f0d58bdf27781784db84a8847e89987f1f6654fe30f13f18ec",
        "residual/__init__.py": "a004dc32be1dd7ee304ac7909c09aab91fcdfe367b7f3874ab9d8c592ac9f2f8",
        "residual/access.py": "ab3f54c7da2da421172f5e04c077ffc2fbb460055f53dafb6ea16653a382e113",
        "residual/add_norm.py": "697c2f4c9d1ad727139afb7541a42488ae5c8bd529e4b48dd1db874e60c6bdce",
    }
    class Struct:
        def __init_subclass__(cls, **kwargs):
            kwargs.setdefault("frozen", any(getattr(getattr(base, "__dataclass_params__", None),
                                                    "frozen", False) for base in cls.__bases__))
            dataclass(cls, **kwargs)

    scope = dict(torch=NS(Tensor=Tensor), msgspec=NS(Struct=Struct, structs=NS(replace=replace)),
                 NamedTuple=NamedTuple, _sum_group=lambda group: group)

    def load(name, wanted=None):
        source = base / name
        if name in hashes:
            assert hashlib.sha256(source.read_bytes()).hexdigest() == hashes[name], name
        nodes = [n for n in ast.parse(source.read_text()).body
                 if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and
                 (wanted is None or n.name in wanted)]
        future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
        exec(compile(ast.fix_missing_locations(ast.Module([future, *nodes], type_ignores=[])), str(source), "exec"), scope)

    load("output.py")
    load("residual/__init__.py", {"bind_update"})
    load("residual/stream.py")
    load("residual/batch.py")
    # The terminal norm calls this accessor; keep the actual function body.
    load("residual/access.py", {"buffer", "final_norm_pair"})
    scope["access"] = NS(final_norm_pair=scope["final_norm_pair"])
    load("residual/add_norm.py", {"PlainAdd"})
    scope["PLAIN_ADD"] = scope["PlainAdd"]()
    for suffix, attrs in (("output", ("DeferredFinalize",)),
                          ("residual.add_norm", ("PLAIN_ADD",))):
        name = "sglang.srt.layers.layer_boundary." + suffix
        module = ModuleType(name)
        for attr in attrs:
            setattr(module, attr, scope[attr])
        sys.modules[name] = module

    def run(test):
        batch = NS(residual_stream=None)
        scope["start"](batch)
        value = Tensor([1., 2., 3.])
        batch.residual_stream.residual = Tensor([10., 20., 30.]) if test["residual"] else None
        update = scope["PlainAdd"]()
        update.is_plain_add = test["plain"]
        calls = 0

        def complete(x):
            nonlocal calls
            calls += 1
            return x.mul_(2)

        class Finalize(scope["DeferredFinalize"]):
            def complete(self):
                nonlocal calls
                calls += 1
                return value * 2

        stream = batch.residual_stream
        kind = test["kind"]
        if kind == "initial":
            hidden = value
        elif kind == "written":
            hidden = stream.write(value)
        elif kind == "declared":
            hidden = stream.record(value, update, declared_sum=scope["DeclaredSum"](None, complete))
        elif kind in ("unreduced", "dp"):
            kw = {"complete_sum" if kind == "unreduced" else "reduce_to_dp_local": complete}
            hidden = stream.record(scope["UnreducedOutput"](value, **kw), update)
        elif kind == "finalize":
            hidden = stream.record(Finalize(), update)
        else:
            hidden = stream.record(value, update)
        stale = hidden
        trace = []
        data = lambda x: list(x.data) if x is not None else None
        for action in test["actions"]:
            event = {}
            try:
                if action == "snapshot":
                    event["value"] = data(scope["snapshot"](hidden, batch))
                elif action == "complete":
                    hidden = scope["complete_output"](hidden, batch)
                    event["value"] = data(scope["buffer"](hidden))
                elif action in ("stale", "wrong"):
                    scope["stream_of"](batch).check(stale if action == "stale" else value.clone())
                elif action == "input":
                    out, residual = scope["stream_of"](batch).input(hidden)
                    event.update(wrapped=not isinstance(out, Tensor), residual=data(residual))
                elif action == "write":
                    hidden = scope["stream_of"](batch).write(value.clone())
                elif action == "again":
                    hidden = scope["stream_of"](batch).record(value.clone(), update)
                elif action == "fold":
                    hidden = scope["fold"](hidden, batch)
                    event["value"] = data(scope["buffer"](hidden))
                elif action == "replay":
                    handoff = scope["export_replay_handoff"](hidden, batch)
                    hidden = scope["import_replay_handoff"](handoff, batch)
                elif action == "export":
                    out, residual = scope["stream_of"](batch).export(hidden, takes_handoff=True)
                    event.update(wrapped=not isinstance(out, Tensor), residual=data(residual))
                elif action == "final":
                    def norm(x, residual=None):
                        if residual is None:
                            return x * 3
                        written = x + residual
                        return written * 3, written
                    event["value"] = data(scope["final_norm"](hidden, batch, norm))
                elif action == "take":
                    hidden = scope["take_output"](hidden, batch)
                elif action == "clear":
                    scope["clear"](batch)
                else:
                    raise AssertionError(action)
            except (RuntimeError, ValueError, NotImplementedError):
                event = dict(error=True)
            event.update(calls=calls, stream=batch.residual_stream is not None)
            if batch.residual_stream is not None:
                pending = batch.residual_stream.pending
                event.update(pending=pending is not None, owed=pending is not None and pending.owed is not None,
                             state_residual=data(batch.residual_stream.residual))
            event["stale_buffer"] = data(scope["buffer"](stale))
            trace.append(event)
        return trace

    paths = [
        ["input", "snapshot", "input", "complete", "stale", "complete", "input", "write", "stale"],
        ["replay", "input", "complete", "replay", "input", "fold", "take"],
        ["export", "stale", "complete", "snapshot", "clear", "stale"],
        ["wrong", "again", "input", "fold", "input", "final"],
        ["take", "final", "clear"],
        ["snapshot", "snapshot", "complete", "final"],
        ["write", "replay", "input", "final"],
        ["clear", "stale", "input"],
    ]
    # Every pair catches invalid transition orders as well as ordinary chains.
    paths.extend(list(p) + ["input", "clear"] for p in itertools.product(
        ("complete", "replay", "fold", "write", "snapshot", "export", "again"), repeat=2))
    tests = [dict(kind=k, residual=r, plain=p, actions=a)
             for k, r, p, a in itertools.product(
                 ("initial", "written", "raw", "declared", "unreduced", "dp", "finalize"),
                 (False, True), (False, True), paths)]
    expected = [run(t) for t in tests]
    result = subprocess.run([sys.argv[1]], input="\n".join(map(json.dumps, tests)) + "\n",
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    actual = list(map(json.loads, result.stdout.splitlines()))
    assert len(actual) == len(expected)
    for test, native, upstream in zip(tests, actual, expected):
        assert native == upstream, (test, native, upstream)
    print(f"T residual lifecycle exact: {len(tests)} traces / {sum(map(len, expected))} transitions")
    return 0


if __name__ == "__main__":
    sys.exit(main())
