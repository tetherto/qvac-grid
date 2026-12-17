"""Compare stage input/capture orchestration with unmodified, hash-checked SGLang code."""
import ast
from dataclasses import dataclass, replace
from enum import Enum, auto
from functools import partial
import hashlib
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace as NS
from dp_residual_differential import Tensor


def main():
    root = os.environ.get("QVAC_GRID_TEST_UPSTREAM_SOURCE")
    base = Path(root or "") / "python/sglang/srt/layers/layer_boundary"
    if not root or not (base / "stage.py").is_file():
        print("SKIP: QVAC_GRID_TEST_UPSTREAM_SOURCE unavailable")
        return 77
    hashes = {
        "stage.py": "3cc85c33d73e8bd219a0dd086dbef6c15f8a1f10837aa5d7f42cf000d484ba42",
        "output.py": "52162c22b80e0f426c1b9148863262823bfd95679ed5edf6b6a329aa12310cef",
        "residual/stream.py": "03528f6343f3afdab14e6a523f6bfa304c63143104f13e43a6b7fb205f2f4e2a",
        "residual/access.py": "ab3f54c7da2da421172f5e04c077ffc2fbb460055f53dafb6ea16653a382e113",
        "residual/add_norm.py": "697c2f4c9d1ad727139afb7541a42488ae5c8bd529e4b48dd1db874e60c6bdce",
        "prepare.py": "1a6d490c8f57ed2b756539aac2abac0234a721b45a51754fc3ea035e06fa9171",
    }
    class Struct:
        def __init_subclass__(cls, **kwargs):
            kwargs.setdefault("frozen", any(getattr(getattr(b, "__dataclass_params__", None), "frozen", False) for b in cls.__bases__))
            dataclass(cls, **kwargs)
    class StageKind(Enum):
        ATTENTION = auto()
        FFN = auto()
    class BatchVariant(Enum):
        ORDINARY = auto()
        SEQUENCE_PARALLEL = auto()
    class ComputeTransport:
        pass
    plain = NS(is_plain_add=True, bind=None, update=lambda h, r: h + r)
    scope = dict(torch=NS(Tensor=Tensor), dataclass=dataclass, msgspec=NS(Struct=Struct, structs=NS(replace=replace)),
                 PLAIN_ADD=plain, NORM_READOUT=None, StageKind=StageKind, BatchVariant=BatchVariant,
                 partial=partial, ComputeTransport=ComputeTransport,
                 publish_attn_lora_rows=lambda *args: None, publish_ffn_lora_rows=lambda *args: None,
                 stream_of=lambda b: b.residual_stream, validate_invocation=lambda *args: None)
    def load(name, wanted=None):
        p = base / name
        assert hashlib.sha256(p.read_bytes()).hexdigest() == hashes[name], name
        nodes = [n for n in ast.parse(p.read_text()).body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and (wanted is None or n.name in wanted)]
        future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
        exec(compile(ast.fix_missing_locations(ast.Module([future, *nodes], type_ignores=[])), str(p), "exec"), scope)
    load("output.py")
    load("residual/stream.py")
    load("residual/access.py", {"buffer"})
    load("residual/add_norm.py", {"NormQuantReadout"})
    scope["_norm_quant_kernel"] = lambda fmt: lambda norm, h, r, post: norm.quant(h, r, post, fmt)
    load("prepare.py", {"_run_entry", "_run_read_fusions"})
    load("stage.py", {"StageBoundary"})

    def run(c):
        events, captures = [], []
        x = Tensor([] if c["empty"] else [1, 2, 3])
        stream = scope["ResidualStream"]()
        batch = NS(residual_stream=stream)
        hidden = x
        if c["state"] not in ("raw", "entry"):
            stream.residual = x * 10
        if c["state"] == "written": hidden = stream.residual
        def complete(value):
            events.append("complete")
            return value * 3
        group = object()
        declared = scope["DeclaredSum"](group, complete)
        if c["state"] == "pending": hidden = stream.record(x, plain)
        if c["state"] == "declared": hidden = stream.record(x, plain, declared_sum=declared)
        if c["state"] == "dynamic": hidden = stream.record(scope["UnreducedOutput"](x, group, complete_sum=complete), plain)
        stale = stream.pending
        class Norm:
            def quant(self, h, r, post, fmt):
                events.append("norm_add" if r is not None else "norm")
                result = h + r if r is not None else h
                if r is not None and post is not None: result = result + post
                return ((result * 2, result * 3) if fmt else result * 2), result
        norm = Norm()
        read = scope["NormQuantReadout"]()
        def step(name):
            def invoke(h, r, b, n, *, update, **kw):
                events.append(name)
                return read.update_and_read(update, h, r, n, **kw)
            return invoke
        prepare = partial(scope["_run_entry"], step=step("read"), completed_step=step("read"),
                          written_step=step("written"), is_plain_add=True, carried_fusions=(), read=read,
                          expected_sum=group if c["state"] in ("entry", "declared") else None)
        def move(hidden_states, forward_batch):
            events.append("move")
            if isinstance(hidden_states, tuple): return tuple(v * 5 for v in hidden_states)
            return hidden_states * 5
        def adapter(input, *args): events.append("adapter"); return input
        def capture_move(value, **kw): events.append("capture_move"); return value * 7
        def preserves(*args): events.append("preserves"); return c["preserves"]
        entry = NS(prepare=prepare, declared_sum=declared if c["state"] == "entry" else None,
                   input_move=move if c["move"] else None, attn_input_adapter=adapter if c["adapter"] else None,
                   input_rows=None, capture_move=capture_move if c["capture_move"] else None,
                   capture_move_allocates=c["capture_move"], capture_preserves_residual=preserves,
                   input_retainable=c["move"])
        def path_for(b):
            if c["missing"]: raise RuntimeError("missing path")
            return NS(entry=entry)
        plan = NS(norm=norm, paths={}, path_for=path_for, variant_for=lambda b: BatchVariant.ORDINARY,
                  _publish_lora_layout=None, qkv_latent_func=None)
        def bind(input, b, context, ordinary, overlapped):
            events.append("transport")
            assert stream.pending is None
            result = ComputeTransport()
            result.input = input * 11
            return result
        transport = NS(rows={BatchVariant.ORDINARY: None}, overlapped_rows=None, bind=bind) if c["transport"] else None
        stage = scope["StageBoundary"](plan, declaration=NS(kind=StageKind.FFN if c["ffn"] else StageKind.ATTENTION,
                                                           row_transport=transport))
        def vals(value):
            if value is None: return None
            if isinstance(value, tuple): return [vals(v) for v in value]
            return value.data
        def capture(name):
            def take(value, owned=False):
                events.append(name)
                captures.append(dict(value=vals(value), owned=owned))
            return take
        call = dict(quant_format="tuple" if c["quant"] else "", post_residual_addition=x * 100 if c["post"] else None)
        if not c["ffn"]:
            call.update(capture=capture("capture") if c["capture"] else None,
                        capture_gathered=NS(capture=capture("gathered")) if c["gathered"] else None)
        error, result = False, None
        try:
            if c["mode"] == "snapshot": hidden, result = stage.capture_output(hidden, batch, skip_empty=c["skip"])
            else: result = stage.prepare(hidden, batch, **call)
            if c["transport"] and c["mode"] != "snapshot":
                assert stream.transport[0] is stage
                events.append("context")
        except (RuntimeError, ValueError, TypeError): error = True
        return dict(error=error, events=events, input=None if error else vals(result), residual=vals(stream.residual),
                    captures=captures, owed=stream.pending is not None and stream.pending.owed is not None,
                    pending=stream.pending is not None, released=stale is not None and stale.update is None,
                    transport=stream.transport is not None)

    default = dict(mode="prepare", state="pending", **{name: False for name in
                   ("empty", "ffn", "capture", "gathered", "post", "quant", "move", "adapter",
                    "capture_move", "preserves", "missing", "transport", "skip")})
    cases = []
    for state, bits in itertools.product(("raw", "entry", "pending", "declared", "dynamic", "written"), itertools.product((False, True), repeat=8)):
        cases.append(dict(default, state=state, **dict(zip(("empty", "capture", "gathered", "post", "quant", "move", "capture_move", "preserves"), bits))))
    for state, bits in itertools.product(("raw", "entry", "declared", "dynamic", "written"), itertools.product((False, True), repeat=5)):
        cases.append(dict(default, state=state, capture=True, gathered=True,
                          **dict(zip(("ffn", "missing", "transport", "adapter", "empty"), bits))))
    for state, empty, skip in itertools.product(("raw", "entry", "pending", "declared", "dynamic", "written"), (False, True), (False, True)):
        cases.append(dict(default, mode="snapshot", state=state, empty=empty, skip=skip))
    proc = subprocess.run([sys.argv[1]], input="".join(json.dumps(c)+"\n" for c in cases), text=True, capture_output=True, check=True)
    actual = [json.loads(line) for line in proc.stdout.splitlines()]
    assert len(actual) == len(cases), proc.stderr
    for i, (case, got) in enumerate(zip(cases, actual)):
        want = run(case)
        assert got == want, (i, case, got, want)
    print(f"PASS {len(cases)} T stage input/capture cases")
    return 0


if __name__ == "__main__": sys.exit(main())
