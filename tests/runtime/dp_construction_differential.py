"""Execute SGLang's hash-checked StagePlan, edge binding and exit facts on CPU."""
import ast
from dataclasses import dataclass
from enum import Enum, auto
from functools import cached_property, partial
import hashlib
import itertools
import json
import os
from pathlib import Path
import random
import subprocess
import sys
from types import SimpleNamespace as NS
from typing import NamedTuple


def main():
    root = os.environ.get('QVAC_GRID_TEST_UPSTREAM_SOURCE')
    base = Path(root or '') / 'python/sglang/srt/layers/layer_boundary'
    if not root or not (base / 'construction.py').is_file():
        print('SKIP: QVAC_GRID_TEST_UPSTREAM_SOURCE unavailable')
        return 77
    try:
        import msgspec
    except ImportError:
        print('SKIP: target msgspec unavailable')
        return 77
    hashes = {
        'construction.py': 'a8e303e7e117748d0e845ac7863dee60e7fe82abcdee95667f36984a43e796b6',
        'boundary.py': '5510396a7d3c024f71edbe8bd47bcad6e3d6873bbc9ef9e85d18be787216447f',
        'contracts.py': '0ffb2e1b74d4669e6198eae2f1960ba4d83e7b69520bab7b253fd2fb68a99b9c',
        'prepare.py': '1a6d490c8f57ed2b756539aac2abac0234a721b45a51754fc3ea035e06fa9171',
        'exit.py': '1b3dc89f589689afc98bd6b29db843ed797ec5253fb7ef96d5f2a9e1d8387018',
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
    def layout(mask): return Layout(frozenset(t for t in TokenAxis if mask & t.value))
    def mask(l): return sum(t.value for t in l.sharded)
    read = NS(is_plain_norm=True, reads_before_dp_gather=False,
              reads_after_attn_tp_gather=False, completing_fusions=(), gathering_reads=(), bind=None)
    update = NS(is_plain_add=True, applied_at_exit=False, outlives_layer=True,
                writes_stream=False, quantized_sum=True)
    scope = dict(dataclass=dataclass, msgspec=msgspec, partial=partial,
                 NamedTuple=NamedTuple, cached_property=cached_property, Enum=Enum, auto=auto,
                 TokenAxis=TokenAxis, SumGroup=SumGroup, Layout=Layout,
                 NORM_READOUT=read, PLAIN_ADD=update,
                 SpeculativeAlgorithm=NS(from_string=lambda _: NS(is_eagle=lambda: False)))
    for name in ('contracts.py', 'prepare.py', 'boundary.py', 'exit.py', 'construction.py'):
        source = base / name
        assert hashlib.sha256(source.read_bytes()).hexdigest() == hashes[name], name
        nodes = [n for n in ast.parse(source.read_text()).body if isinstance(n, (ast.FunctionDef, ast.ClassDef))]
        future = ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0)
        exec(compile(ast.fix_missing_locations(ast.Module([future, *nodes], type_ignores=[])), str(source), 'exec'), scope)
    Variant, Kind = scope['BatchVariant'], scope['StageKind']
    variants = list(Variant)
    def run(c):
        events = []
        parallel = NS(attn_tp_size=c['width'], tp_size=c['width'], attn_dp_enabled=False,
                      moe_ep_size=1, moe_tp_size=1)
        scope.update(get_parallel=lambda: parallel, get_spec=lambda: NS(speculative_algorithm=None),
                     get_lora=lambda: NS(enable_lora=False),
                     is_dp_attention_enabled=lambda: False, is_enable_moe_cp_allgather=lambda: False,
                     post_experts_sum_is_one_all_reduce=lambda: True,
                     can_merge_post_experts_all_reduce=lambda: True,
                     should_use_dp_reduce_scatterv=lambda: False,
                     _sum_group=lambda g: None,
                     sum_output=lambda *a, **kw: None, keep_output=lambda *a: a)
        def attn(p, r): events.append('attn_enter' if p.enters_stack else 'attn'); return ()
        def ffn(p): events.append('ffn_terminal' if p.terminal else 'ffn'); return ()
        scope.update(attn_input_fusions=attn, ffn_input_fusions=ffn)
        edges, keeps, next_rows = {}, {}, {}
        for i, v in enumerate(variants):
            if not c['mask'] & (1 << i): continue
            l = layout(5 if i % 2 else 1)
            incoming = scope['EdgeContract'](
                scope['OutputContract'](l, group=SumGroup.ATTN_TP, always_partial=c['partial']),
                scope['InputContract'](l), l, l)
            outgoing = msgspec.structs.replace(incoming, produced=msgspec.structs.replace(
                incoming.produced, always_partial=False, may_defer_to_next=True,
                update=NS(**{**vars(update), 'applied_at_exit': c['write']})))
            edges[v] = scope['VariantEdges'](incoming, outgoing, (lambda *a: None) if c['adapter'] else None)
            if c['capture']: keeps[v] = lambda *a: True
            if not c['missing_next'] & (1 << i): next_rows[v] = layout(7-i)
        plan = scope['StagePlan'](Kind.FFN if c['ffn'] else Kind.ATTENTION, None, edges,
            enters_stack=c['enter'], is_branch=c['branch'], terminal=c['terminal'],
            writes_at_handoff=c['handoff'], row_transport=object() if c['transport'] else None,
            finishes_directly=c['direct'], capture_preserves_residual=keeps,
            next_input_rows=next_rows if c['next'] else None)
        edges.clear(); keeps.clear()
        paths = []
        for v, p in plan.paths.items():
            e, x = p.entry, p.exit
            paths.append([variants.index(v), mask(e.input_rows), e.prepare is scope['_requires_branch_input'],
                bool(e.attn_input_adapter), bool(e.capture_preserves_residual), e.declared_sum is not None,
                bool(p.output_move), p.writes_at_handoff, x.writes_residual, x.may_defer_sum,
                x.defers_mixer_sum, x.single_sum])
        def attempt(fn):
            try: return fn()
            except (KeyError, NotImplementedError): return None
        selections = []
        for active in range(8):
            scope.update(get_forward=lambda: NS(sp_active=bool(active & 1)),
                         get_attn_tp_context=lambda: NS(input_scattered=bool(active & 2)),
                         _batch_shards_over_cp=lambda _: bool(active & 4))
            for rows in (0,3,4):
                b=NS(input_ids=NS(shape=(rows,)))
                selections.append([variants.index(plan.variant_for(b)),
                    attempt(lambda: mask(plan.path_for(b).entry.input_rows)),
                    attempt(lambda: mask(plan.fused_input_rows(b))),
                    attempt(lambda: [mask(x) for x in plan.branch_rows(b)])])
        branch_error = False
        if c['branch'] and Variant.ORDINARY in plan.paths:
            try: plan.paths[Variant.ORDINARY].entry.prepare(None)
            except RuntimeError: branch_error=True
        return dict(events=events, paths=paths, selections=selections,
                    incoming=attempt(lambda: mask(plan.incoming_residual_rows)),
                    sliced=attempt(lambda: plan.input_on_attn_tp_slices), branch_error=branch_error)
    keys = ('enter','branch','terminal','direct','transport','handoff','partial','write','adapter','capture','next','ffn')
    rng = random.Random(21999)
    cases=[]
    for width, variants_mask in itertools.product((1,2,4,8),(1,3,5,9,17,30,31)):
        for _ in range(64):
            c={k:bool(rng.randrange(2)) for k in keys}
            c.update(width=width,mask=variants_mask,missing_next=rng.randrange(32))
            cases.append(c)
    expected=[run(c) for c in cases]
    p=subprocess.run([sys.argv[1]], input=''.join(json.dumps(c)+'\n' for c in cases),text=True,capture_output=True)
    if p.returncode: raise RuntimeError(p.stderr)
    actual=[json.loads(line) for line in p.stdout.splitlines()]
    assert len(actual)==len(expected), (len(actual),len(expected))
    for c,a,e in zip(cases,actual,expected):
        assert a==e, (c,a,e)
    print(f'PASS {len(cases)} construction cases / {len(cases)*24} variant selections against T')
    return 0

if __name__=='__main__': sys.exit(main())
