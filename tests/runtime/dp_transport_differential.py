"""Compare compute transport binding, completion and cleanup with unmodified SGLang code."""
import ast
from contextlib import nullcontext
from dataclasses import dataclass, replace
from enum import Enum, auto
import hashlib
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace as NS, ModuleType

from dp_residual_differential import Tensor


def main():
    root = os.environ.get("QVAC_GRID_TEST_UPSTREAM_SOURCE")
    base = Path(root or "") / "python/sglang/srt/layers/layer_boundary"
    if not root or not (base / "row_transport.py").is_file():
        print("SKIP: QVAC_GRID_TEST_UPSTREAM_SOURCE is unavailable")
        return 77
    hashes = {
        "row_transport.py": "bbf322105280b24d3dfa19a12a343e4f88182ff7f630cbf3b17149038a450b79",
        "output.py": "52162c22b80e0f426c1b9148863262823bfd95679ed5edf6b6a329aa12310cef",
        "residual/stream.py": "03528f6343f3afdab14e6a523f6bfa304c63143104f13e43a6b7fb205f2f4e2a",
        "residual/batch.py": "e59e317451f133f0d58bdf27781784db84a8847e89987f1f6654fe30f13f18ec",
        "residual/__init__.py": "a004dc32be1dd7ee304ac7909c09aab91fcdfe367b7f3874ab9d8c592ac9f2f8",
    }

    class Struct:
        def __init_subclass__(cls, **kwargs):
            kwargs.setdefault("frozen", any(getattr(getattr(b, "__dataclass_params__", None), "frozen", False)
                                           for b in cls.__bases__))
            dataclass(cls, **kwargs)

    class SumGroup(Enum):
        ATTN_TP = auto()
        MOE_OUTPUT = auto()

    groups = {group: object() for group in SumGroup}
    scope = dict(torch=NS(Tensor=Tensor), msgspec=NS(Struct=Struct, structs=NS(replace=replace)),
                 nullcontext=nullcontext, SumGroup=SumGroup, _sum_group=groups.__getitem__)

    def load(name, wanted=None):
        source = base / name
        assert hashlib.sha256(source.read_bytes()).hexdigest() == hashes[name], name
        nodes = [node for node in ast.parse(source.read_text()).body
                 if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and
                 (wanted is None or node.name in wanted)]
        future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
        exec(compile(ast.fix_missing_locations(ast.Module([future, *nodes], type_ignores=[])), str(source), "exec"), scope)

    load("output.py")
    load("residual/__init__.py", {"bind_update"})
    load("residual/stream.py")
    load("residual/batch.py", {"clear"})
    load("row_transport.py")
    module = ModuleType("sglang.srt.layers.layer_boundary.layout")
    module.SumGroup = SumGroup
    sys.modules[module.__name__] = module
    # Stage preparation itself is tested below from its SHA-bound class body.
    hashes["stage.py"] = "3cc85c33d73e8bd219a0dd086dbef6c15f8a1f10837aa5d7f42cf000d484ba42"
    load("stage.py", {"StageBoundary"})
    scope["stream_of"] = lambda batch: batch.residual_stream
    Rows, Base = scope["TransportRows"], scope["ComputeTransport"]
    Partial, Deferred = scope["UnreducedOutput"], scope["DeferredFinalize"]

    def run(case):
        events = []
        class Invocation(Base):
            def event(self, name):
                events.append(name)
                if case["fault"] == name:
                    raise RuntimeError(name)

            def scope(self):
                return self

            def __enter__(self):
                self.event("enter")

            def __exit__(self, *exc):
                self.event("exit_error" if exc[0] else "exit")

            def release(self):
                self.event("release")
                self.input = None

            def prepare_output(self, output):
                self.event("prepare")
                return output

            def return_output(self, output):
                self.event("return")
                return output * 3 if isinstance(output, Tensor) else output

        class Finalize(Deferred):
            def complete(self):
                inv.event("complete")
                return Tensor([2, 4, 6])

        rows = Rows(1, case["compute"], 1,
                    SumGroup.MOE_OUTPUT if case["group"] else None,
                    SumGroup.ATTN_TP if case["decode"] else None)
        overlap = rows if case["overlap_declared"] else None
        inv = Invocation()
        inv.rows = replace(rows, returned=4) if case["mismatch"] else rows
        inv.defers_sum, inv.sum_in_return, inv.is_overlapped = case["defer"], case["sum_return"], case["overlap"]
        failed = False
        try:
            scope["validate_invocation"](inv, rows, overlap)
        except (ValueError, RuntimeError):
            failed = True
        if case["validation"]:
            return failed
        inv.input = Tensor([1, 2, 3])
        stream = scope["ResidualStream"](Tensor([10, 20, 30]))
        batch = NS(residual_stream=stream)

        def update(x, residual):
            inv.event("update")
            return x + residual

        update = NS(bind=None, update=update)
        transport = scope["RowTransport"]({0: rows}, lambda *args: inv,
                                          {0: overlap} if overlap is not None else None)
        entry = NS(declared_sum=None, prepare=lambda *args, **kw: (inv.input, stream.residual),
                   input_move=None, attn_input_adapter=None)
        path = NS(output=NS(update=update), exit=NS(writes_residual=case["writes"]), entry=entry)
        plan = NS(path_for=lambda batch: path, variant_for=lambda batch: 0, norm=None)
        stage = scope["StageBoundary"](plan, declaration=NS(row_transport=transport))
        result = None
        try:
            stage._prepare(stream.residual, stream, batch)
            assert stage.transport_context(batch) is inv
            assert transport.facts().bind is None and transport.facts().rows == transport.rows
            if case["action"] == "replace":
                stage._prepare(stream.residual, stream, batch)
            if case["action"] == "clear":
                scope["clear"](batch)
                return dict(error=failed, events=events, transport=stream.transport is not None,
                            pending=False, owed=False, residual=None, value=None,
                            input=inv.input is not None)
            owner = object() if case["action"] == "wrong_owner" else stage
            exit = scope["TransportExit"](owner, batch)
            output = inv.input
            if case["kind"] == "finalize":
                output = Finalize()
            elif case["kind"] in ("partial", "other_group"):
                output = Partial(output, groups[SumGroup.MOE_OUTPUT if case["kind"] == "partial" else SumGroup.ATTN_TP])
            elif case["kind"] == "custom":
                output = Partial(output, groups[SumGroup.MOE_OUTPUT], complete_sum=lambda x: x)
            elif case["kind"] == "redistribute":
                output = Partial(output, groups[SumGroup.MOE_OUTPUT], reduce_to_dp_local=lambda x: x)
            with exit:
                if case["action"] == "body_error":
                    raise RuntimeError("body")
                if case["action"] != "missing":
                    hidden = exit.finish(output)
                    if isinstance(hidden, Tensor):
                        result = hidden
                    if case["action"] == "twice":
                        exit.finish(output)
        except (ValueError, RuntimeError):
            failed = True
        return dict(error=failed, events=events, transport=stream.transport is not None,
                    pending=stream.pending is not None,
                    owed=stream.pending is not None and stream.pending.owed is not None,
                    residual=None if stream.residual is None else stream.residual.data,
                    value=None if result is None else result.data,
                    input=inv.input is not None)

    default = dict(compute=1, group=True, decode=False, defer=False, sum_return=False,
                   overlap=False, overlap_declared=False, mismatch=False, validation=True,
                   writes=False, kind="tensor", action="normal", fault="")
    cases = []
    fields = ["compute", "group", "defer", "sum_return", "overlap", "overlap_declared", "mismatch"]
    for values in itertools.product((0, 1, 4, 5), *([(False, True)] * 6)):
        cases.append(dict(default, **dict(zip(fields, values))))
    for kind, defer, writes, group, decode, action, fault in itertools.product(
            ("tensor", "finalize", "partial", "other_group", "custom", "redistribute"),
            (False, True), (False, True), (False, True), (False, True),
            ("normal", "missing", "twice", "wrong_owner", "replace", "body_error", "clear"),
            ("", "enter", "prepare", "complete", "return", "update", "exit", "exit_error", "release")):
        # Real NCCL completion is covered by the registered GPU replay fixture;
        # the CPU oracle checks legal deferred partials and rejects bad groups.
        valid_partial = kind == "partial" and group or kind == "other_group" and decode
        if valid_partial and (not defer or writes):
            continue
        cases.append(dict(default, validation=False, kind=kind, defer=defer, writes=writes,
                          group=group, decode=decode, action=action, fault=fault))
    expected = [run(case) for case in cases]
    process = subprocess.run([sys.argv[1]], input="".join(json.dumps(case) + "\n" for case in cases),
                             text=True, capture_output=True, check=True)
    actual = [json.loads(line) for line in process.stdout.splitlines()]
    assert len(actual) == len(expected), (len(actual), len(expected), process.stderr)
    for case, want, got in zip(cases, expected, actual):
        assert want == got, (case, want, got)
    print(f"PASS: {len(cases)} T transport validation/lifecycle cases exact")
    return 0


if __name__ == "__main__":
    sys.exit(main())
