"""Execute SGLang's edge binder and preparation functions, with CPU collective doubles."""
import ast
from contextlib import nullcontext
from dataclasses import dataclass
from enum import Enum, auto
from functools import partial
import hashlib
import itertools
import json
import os
from pathlib import Path
import random
import subprocess
import sys
from types import SimpleNamespace as NS
from typing import Callable, NamedTuple, Optional, Tuple


def main():
    root = os.environ.get("QVAC_GRID_TEST_UPSTREAM_SOURCE")
    base = Path(root or "") / "python/sglang/srt/layers/layer_boundary"
    if not root or not (base / "boundary.py").is_file():
        print("SKIP: QVAC_GRID_TEST_UPSTREAM_SOURCE unavailable")
        return 77
    try:
        import torch
        import msgspec
    except ImportError:
        print("SKIP: target CPU torch/msgspec unavailable")
        return 77
    torch.set_num_threads(1)
    hashes = {
        "boundary.py": "5510396a7d3c024f71edbe8bd47bcad6e3d6873bbc9ef9e85d18be787216447f",
        "contracts.py": "0ffb2e1b74d4669e6198eae2f1960ba4d83e7b69520bab7b253fd2fb68a99b9c",
        "prepare.py": "1a6d490c8f57ed2b756539aac2abac0234a721b45a51754fc3ea035e06fa9171",
    }
    class TokenAxis(Enum):
        ATTN_DP = 1
        ATTN_CP = 2
        ATTN_TP = 4
    class SumGroup(Enum):
        ATTN_TP = 0
        ATTN_CP = 1
        TP = 2
        MOE_OUTPUT = 3
    @dataclass(frozen=True)
    class Layout:
        sharded: frozenset = frozenset()
    class GatheredInput:
        def __init__(self, value): self.value = value
    scope = dict(torch=torch, msgspec=msgspec, dataclass=dataclass, partial=partial,
                 NamedTuple=NamedTuple, Callable=Callable, Optional=Optional, Tuple=Tuple,
                 Enum=Enum, auto=auto, SumGroup=SumGroup, TokenAxis=TokenAxis, Layout=Layout,
                 NORM_READOUT=None, PLAIN_ADD=None, GatheredInput=GatheredInput,
                 UnreducedOutput=type("UnreducedOutput", (), {}), DeferredFinalize=type("DeferredFinalize", (), {}),
                 _is_npu=False, use_symmetric_memory=lambda *a, **k: nullcontext(), is_allocation_symmetric=lambda: False)
    def load(name, wanted=None):
        source = base / name
        assert hashlib.sha256(source.read_bytes()).hexdigest() == hashes[name], name
        nodes = [n for n in ast.parse(source.read_text()).body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and (wanted is None or n.name in wanted)]
        future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
        exec(compile(ast.fix_missing_locations(ast.Module([future, *nodes], type_ignores=[])), str(source), "exec"), scope)
    load("contracts.py")
    load("prepare.py")
    load("boundary.py")

    def run(c):
        events = []
        width, rank, dp = c["width"], c["rank"], c["dp"]
        world = width * dp
        def event(name): events.append(name)
        def cut(h, size, r=rank): return h.tensor_split(size)[r]
        def repeat(h, size): return torch.cat([h] * size)
        x = torch.arange(0 if c["empty"] else 8 // ((dp if c["p"] & 1 else 1) * (width if c["p"] & 4 else 1)), dtype=torch.float64) + 1
        r = torch.full((0 if c["empty"] else 8 // ((dp if c["r"] & 1 else 1) * (width if c["r"] & 4 else 1)),), 10., dtype=torch.float64) if c["residual"] else None
        def summ(h, size, quant=False): event("sumq" if quant else "sum"); return h * size
        def ag(h): event("ag"); return repeat(h, width)
        def ars(h): event("ars"); return cut(h, width) * width
        def tg(h): event("tg"); return repeat(h, world)
        def tp_move(h, r, reduces):
            event("trs" if reduces else "ts")
            return cut(h, world).clone() * (world if reduces else 1), cut(r, world) if r is not None else None
        def dg(h, *args): event("dg"); return repeat(h, dp)
        def dgs(h, *args): event("dgs"); return repeat(h * width, dp)
        def ds(r, h, *args): event("ds"); r.copy_(cut(h, dp, 0))
        def rg(h): event("rg"); return repeat(h, width)
        def rs(h): event("rs"); return cut(h, width)
        def custom(h): event("custom_gather"); return repeat(h, width) if c["accept"] else None
        def gather_with(h, gather):
            result = gather(h) if gather else None
            return ag(h) if result is None else result
        def input_gather(h, b, gather=None):
            if isinstance(h, GatheredInput): return h.value
            if isinstance(h, tuple): return tuple(ag(v) for v in h)
            return gather_with(h, gather)
        def update(h, r): event("update"); return h + r * (1 if c["plain"] else 2) if r is not None else h
        update = NS(is_plain_add=c["plain"], quantized_sum=True, update=update,
                    gather_residual_attn_tp=rg, slice_residual_attn_tp=rs,
                    applied_at_exit=c["write"], outlives_layer=c["outlives"])
        def read(h, *args, **kw): event("read"); return h * 2, h
        def update_read(u, h, r, *args, **kw):
            event("read_update"); v = u.update(h, r); return v * 2, v
        def init(h): event("init"); return h * 3
        readout = NS(is_plain_norm=c["norm"], reads_before_dp_gather=c["before"],
                     reads_after_attn_tp_gather=False, completing_fusions=(), gathering_reads=(),
                     bind=None, init_residual=init, read=read, update_and_read=update_read)
        if c["read_fusion"]:
            def rf(h, r, *args, **kw):
                event("rf")
                return (h * 13, r) if c["read_fusion"] == 2 else None
            readout.completing_fusions = (NS(completes=SumGroup.ATTN_TP, scatters=c["scatters"], reads=True,
                carried=False, accepts_update=(lambda u: True) if c["accepts_update"] else None, run=rf),)
            if c["bound"]:
                actual = NS(**vars(readout))
                def bind(*args): event("bind"); return actual
                readout.bind = bind
        scope["bind_read"] = lambda read, b, context: read.bind(b, context)
        def ff(h, r, b): event("ff"); return (h * 11, r) if c["fusion"] == 2 else None
        fusions = (NS(completes=SumGroup.ATTN_TP, run=ff, preserves_residual=lambda *a: True),) if c["fusion"] else ()
        def transform(h): event("transform"); return h * 5
        group = NS(all_reduce=lambda h: summ(h, width), reduce_scatter_tensor=lambda out, h: out.copy_(ars(h)))
        tp_group = NS(all_reduce=lambda h: summ(h, world), reduce_scatter_tensor=group.reduce_scatter_tensor,
                      all_gather_into_tensor=lambda out, h: out.copy_(tg(h)))
        parallel = NS(attn_tp_size=width, attn_tp_rank=rank, tp_size=world, tp_rank=rank, tp_group=tp_group)
        def gather_out(h, r, b, update, gather=None): return gather_with(update.update(h, r), gather), None
        def slice_out(h, r, b, sums, gathers_back, update):
            h = tp_move(h, None, True)[0] if sums else cut(h, world)
            return (tg(update.update(h, r)), None) if gathers_back else (h, r)
        scope.update(get_parallel=lambda: parallel, _sum_group=lambda g: tp_group if g is SumGroup.TP else group,
                     attn_tp_all_reduce=lambda h, b, may_quantize=True: summ(h, width, may_quantize),
                     tensor_model_parallel_all_reduce=lambda h: summ(h, world),
                     attention_tensor_model_parallel_all_reduce=lambda h: summ(h, width),
                     attn_tp_gather=ag, attn_tp_reduce_scatter=ars, attn_tp_slice=lambda h: cut(h, width),
                     attn_tp_all_gather_into_tensor=lambda out, h: out.copy_(ag(h)),
                     tp_reduce_scatter=partial(tp_move, reduces=True), tp_slice=partial(tp_move, reduces=False),
                     dp_gather=dg, dp_gather_sum=dgs, dp_scatter=ds,
                     attn_tp_gather_input=input_gather,
                     move_rows=lambda h, **kw: h * 7,
                     keep_output=lambda h, r, b: (h, r), update_attn_tp_gather_output=gather_out,
                     residual_slice_output=slice_out)
        def layout(bits): return Layout(frozenset(a for a in TokenAxis if bits & a.value))
        out = scope["OutputContract"](layout(c["p"]), group=SumGroup(c["group"]) if c["group"] >= 0 else None,
                always_partial=c["partial"], may_reduce_scatter=c["reduce_scatter"], update=update,
                transform=NS(apply=transform) if c["transform"] else None)
        edge = scope["EdgeContract"](out, scope["InputContract"](layout(c["need"]), layout(c["compute"]).sharded, readout),
                                      layout(c["r"]), layout(c["to"]), residual_joins_sum=c["join"])
        error, value, residual, metadata = False, None, None, None
        try:
            if c["exit"]:
                path = scope["bind_exit"](edge, attn_tp_gather=custom if c["gather"] else None)
                metadata = [path.output_move_completes_sum, path.returns_over_dp, path.gathers_attn_tp]
                if path.output_move: x, r = path.output_move(x, r, NS())
                value, residual = x.tolist(), r.tolist() if r is not None else None
            else:
                path = scope["bind_entry"](edge, enters_stack=c["enter"], attn_tp_gather=custom if c["gather"] else None, fusions=fusions)
                metadata = [sum(a.value for a in path.input_rows.sharded), path.input_move is not None,
                            path.input_gather_declared, path.input_retainable, path.capture_move is not None,
                            path.capture_move_allocates, path.declared_sum is not None]
                scope["DeclaredSum"] = type("DeclaredSum", (), {})
                x, r = path.prepare(x, r, NS(), None, update=update, quant_format="fixture" if c["quant"] else "",
                                    pending=NS(owed=None) if c["completed"] else None, written=c["written"])
                if path.input_move: x = path.input_move(x, NS())
                value, residual = x.tolist(), r.tolist() if r is not None else None
        except (ValueError, RuntimeError, NotImplementedError):
            error = True
        except (TypeError, AttributeError) as exc:
            # Invalid declarations can attempt a collective on an absent
            # residual. Do not hide missing oracle symbols or bad call APIs.
            if "NoneType" not in str(exc):
                raise
            error = True
        return dict(error=error, events=events, value=value, residual=residual, metadata=metadata)

    default = dict(width=2, rank=0, dp=2, p=1, r=1, to=1, need=0, compute=0, group=0,
                   partial=True, plain=True, norm=True, before=False, residual=True, empty=False,
                   outlives=True, write=False, transform=False, enter=False, gather=False, accept=False,
                   quant=False, reduce_scatter=True, join=False, exit=False, fusion=0, read_fusion=0,
                   bound=False, scatters=False, accepts_update=False, completed=False, written=False)
    cases = []
    # Exhaust legal/rejected row edges and declarations; deterministic perturbations
    # exercise batch shape, read policy, transform and communicator geometry.
    rng = random.Random(999)
    for p, r, to, need, group, partial_sum in itertools.product((0, 1, 4, 5), (0, 1, 4, 5), (0, 1, 4, 5), (0, 1, 4, 5), (-1, 0, 2, 3), (False, True)):
        base_case = dict(default, p=p, r=r, to=to, need=need, group=group, partial=partial_sum)
        cases.append(base_case)
        c = dict(base_case)
        for flag in ("plain", "norm", "before", "residual", "empty", "outlives", "write", "transform", "enter", "gather", "accept", "quant", "reduce_scatter", "join", "exit"):
            c[flag] = bool(rng.randrange(2))
        c.update(dp=rng.choice((1, 2)), rank=rng.randrange(2), compute=rng.choice((0, 4)))
        cases.append(c)
    for plain, norm, before, empty, transform, rank, residual in itertools.product((False, True), repeat=7):
        cases.append(dict(default, plain=plain, norm=norm, before=before, empty=empty, transform=transform, rank=int(rank), residual=residual))
    for plain, norm, bound, transform, completed, written, scatters in itertools.product((False, True), repeat=7):
        for ff, rf in itertools.product(range(3), repeat=2):
            cases.append(dict(default, need=5 if scatters else 1, to=5 if scatters else 1,
                              plain=plain, norm=norm, bound=bound, transform=transform, completed=completed,
                              written=written, scatters=scatters, enter=written, fusion=ff, read_fusion=rf,
                              accepts_update=not plain))
    payload = "".join(json.dumps(c) + "\n" for c in cases)
    native = subprocess.run([sys.argv[1]], input=payload, text=True, capture_output=True, check=True)
    results = [json.loads(line) for line in native.stdout.splitlines()]
    assert len(results) == len(cases), native.stderr
    for i, (case, actual) in enumerate(zip(cases, results)):
        expected = run(case)
        if actual != expected:
            raise AssertionError(f"case {i}: {case}\nT: {expected}\nN: {actual}")
    print(f"T edge binding: {len(cases)} cases exact")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
