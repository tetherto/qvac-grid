"""Compare native declaration chains with SGLang's unchanged, hash-checked factories."""
import ast
from dataclasses import dataclass, replace
from enum import Enum, auto
from functools import partial, cached_property
import hashlib
import itertools
import json
import os
from pathlib import Path
import random
import subprocess
import sys
from types import MappingProxyType, SimpleNamespace as NS
from typing import NamedTuple


def main():
    root = os.environ.get('QVAC_GRID_TEST_UPSTREAM_SOURCE')
    base = Path(root or '') / 'python/sglang/srt/layers/layer_boundary'
    if not root or not (base / 'factories.py').is_file():
        print('SKIP: QVAC_GRID_TEST_UPSTREAM_SOURCE unavailable')
        return 77
    try:
        import msgspec
    except ImportError:
        print('SKIP: target msgspec unavailable')
        return 77
    hashes = {
        'contracts.py': '0ffb2e1b74d4669e6198eae2f1960ba4d83e7b69520bab7b253fd2fb68a99b9c',
        'layout.py': '6548db26060958b7a9ddbf8026ea680fdb3dd8001552a69d2f66fb0d98210231',
        'factories.py': 'bb7ef2212144cee8578da834533d2d0c05d581dcdf54b14f07a23daaee3c7434',
        'facts.py': '5a6cb751774785031437d9741cd491814ce14ce146ed5435ed27440513ed55fe',
        'adapters/overlap.py': 'f4d30aa8d3571236f67372773ed83710027a816e43331f4789bb179f165a8bff',
    }
    @dataclass(frozen=True)
    class Read:
        is_plain_norm: bool = True
        reads_before_dp_gather: bool = False
        reads_after_attn_tp_gather: bool = False
        completing_fusions: tuple = ()
        gathering_reads: tuple = ()
        bind: object = None
    @dataclass(frozen=True)
    class Update:
        is_plain_add: bool = True
        applied_at_exit: bool = False
        outlives_layer: bool = True
        writes_stream: bool = False
        quantized_sum: bool = True
        bind: object = None
        replay_update: object = None
    @dataclass(frozen=True)
    class Transform:
        apply: object
        before_reduce_scatter: bool = False
    @dataclass(frozen=True)
    class Sum:
        run: object = None
        can_defer: object = None
        def facts(self): return Sum()
    scope = dict(dataclass=dataclass, replace=replace, msgspec=msgspec, Enum=Enum, auto=auto,
                 NamedTuple=NamedTuple, MappingProxyType=MappingProxyType,
                 NORM_READOUT=Read(), NORM_QUANT_READOUT=Read(), PLAIN_ADD=Update(),
                 takes_pending_update=lambda r, u: r is not None and r.accepts_pending_update(u),
                 _use_ag_after_qlora=False)
    for name in ('layout.py', 'contracts.py', 'adapters/overlap.py', 'factories.py'):
        source = base / name
        assert hashlib.sha256(source.read_bytes()).hexdigest() == hashes[name], name
        nodes = []
        for n in ast.parse(source.read_text()).body:
            if isinstance(n, (ast.FunctionDef, ast.ClassDef)):
                # Context manager is not part of connection resolution.
                if getattr(n, 'name', '') == 'layer_stack': continue
                nodes.append(n)
            elif isinstance(n, ast.Assign) and any(
                    isinstance(t, ast.Name) and t.id in ('_UPDATE_FACTS', '_READ_FACTS', '_READ_KERNELS')
                    for t in n.targets): nodes.append(n)
        future = ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0)
        exec(compile(ast.fix_missing_locations(ast.Module([future, *nodes], type_ignores=[])), str(source), 'exec'), scope)
    # facts_of only imports dataclasses.replace; execute it and its value types.
    source = base / 'facts.py'
    assert hashlib.sha256(source.read_bytes()).hexdigest() == hashes['facts.py']
    nodes = [n for n in ast.parse(source.read_text()).body if isinstance(n, (ast.FunctionDef, ast.ClassDef))]
    exec(compile(ast.fix_missing_locations(ast.Module([future, *nodes], type_ignores=[])), str(source), 'exec'), scope)
    stack_mode = '--stack' in sys.argv
    if stack_mode:
        hashes.update({
            'construction.py': 'a8e303e7e117748d0e845ac7863dee60e7fe82abcdee95667f36984a43e796b6',
            'boundary.py': '5510396a7d3c024f71edbe8bd47bcad6e3d6873bbc9ef9e85d18be787216447f',
            'prepare.py': '1a6d490c8f57ed2b756539aac2abac0234a721b45a51754fc3ea035e06fa9171',
            'exit.py': '1b3dc89f589689afc98bd6b29db843ed797ec5253fb7ef96d5f2a9e1d8387018',
        })
        scope.update(partial=partial, cached_property=cached_property,
            StageBoundary=lambda plan, declaration: NS(plan=plan, declaration=declaration),
            SpeculativeAlgorithm=NS(from_string=lambda _: NS(is_eagle=lambda: False)),
            get_spec=lambda: NS(speculative_algorithm=None), get_lora=lambda: NS(enable_lora=False),
            attn_input_fusions=lambda *a: (), ffn_input_fusions=lambda *a: (),
            post_experts_sum_is_one_all_reduce=lambda: True,
            can_merge_post_experts_all_reduce=lambda: False,
            should_use_dp_reduce_scatterv=lambda: False,
            _sum_group=lambda g: None,
            sum_output=lambda *a, **kw: None, keep_output=lambda *a: a)
        def unused_operation(*a, **kw):
            raise AssertionError('construction oracle executed a tensor operation')
        for name in ('attn_cp_reduce_scatter_output','attn_cp_take_back_output','attn_tp_gather_input',
                     'attn_tp_slice_output','cp_gather_in_token_order','cp_take_back_in_token_order',
                     'dp_cp_take_back_output','moe_cp_take_back_output','move_rows','residual_slice_output',
                     'tp_reduce_scatter','tp_slice','update_attn_tp_gather_output','attn_tp_all_reduce',
                     'attn_tp_reduce_scatter','dp_gather','dp_gather_sum','moe_cp_gather'):
            scope[name]=unused_operation
        for name in ('prepare.py','boundary.py','exit.py','construction.py'):
            source=base/name
            assert hashlib.sha256(source.read_bytes()).hexdigest()==hashes[name], name
            nodes=[n for n in ast.parse(source.read_text()).body if isinstance(n,(ast.FunctionDef,ast.ClassDef))]
            exec(compile(ast.fix_missing_locations(ast.Module([future,*nodes],type_ignores=[])),str(source),'exec'),scope)
    Axis, Group, Variant = scope['TokenAxis'], scope['SumGroup'], scope['BatchVariant']
    Kind, Reduction, Exit = scope['StageKind'], scope['ProducerReduction'], scope['ExitRows']
    # Native bit encoding is independent of Python's Enum auto values.
    axes = dict(zip((Axis.ATTN_DP, Axis.ATTN_CP, Axis.ATTN_TP), (1, 2, 4)))
    def mask(layout): return sum(axes[x] for x in layout.sharded)
    def read(r): return [r.is_plain_norm, r.reads_before_dp_gather, r.reads_after_attn_tp_gather]
    def update(u): return None if u is None else [u.is_plain_add, u.applied_at_exit, u.outlives_layer, u.writes_stream, u.quantized_sum]
    def edge(e):
        o = e.produced
        return [mask(o.layout), None if o.group is None else list(Group).index(o.group),
                o.always_partial, o.may_defer_to_next, o.may_reduce_scatter, o.may_reduce_scatterv,
                update(o.update), o.transform is not None, o.in_token_order, o.sum_impl is not None,
                mask(e.need.layout), sum(axes[x] for x in e.need.gathered_by_compute), read(e.need.read),
                e.need.in_token_order, mask(e.residual), mask(e.residual_to), e.residual_joins_sum,
                e.arriving_plain_add, e.arrives_written]
    def edges(es): return [[list(Variant).index(v), edge(e)] for v, e in es.items()]
    def run(case):
        c = case['config']
        parallel = NS(tp_size=c['tp'], attn_tp_size=c['atp'], attn_dp_size=c['dp'],
            attn_cp_size=c['cp'], moe_dp_size=c['mdp'], moe_dense_tp_size=c['dense'],
            attn_dp_enabled=c['dp_on'], disable_attn_tp_gather=c['unpadded'],
            enable_prefill_cp=c['prefill_cp'], enable_attn_tp_input_scattered=c['scattered'],
            enable_cp_tp_group_sharing=c['sharing'])
        scope.update(get_parallel=lambda: parallel,
            get_exec=lambda: NS(comm=NS(boundary_reduction=c['strategy']), overlap=NS(enable_two_batch_overlap=c['tbo'])),
            get_moe_a2a_backend=lambda: NS(is_none=lambda: c['a2a_none']),
            is_moe_input_scattered_across_dp_ranks=lambda: c['moe_local'],
            is_enable_moe_cp_allgather=lambda: c['moe_cp'],
            is_dsa_enable_prefill_cp=lambda: c['cp_gather'], is_mla_cp_enabled=lambda: False,
            _cp_moves=lambda: NS(reduce_scatter=object() if c['cp_rs'] else None),
            layernorm_sp=NS(layernorm_sp_enabled=lambda: c['sp']), _use_ag_after_qlora=c['ag'])
        parallel.moe_ep_size=parallel.moe_tp_size=1
        scope['is_dp_attention_enabled']=lambda: c['dp_on']
        def declaration(d):
            if d is None: return None
            u = Update(*(bool(d['update'] & (1 << i)) for i in range(5)))
            r = Read(*(bool(d['read'] & (1 << i)) for i in range(3)))
            transform = Transform(lambda h: h, bool(d['transform'])) if d['transform'] >= 0 else None
            transport = None
            if d['transport'] >= 0:
                rows = {}
                for v in scope['_active_variants']():
                    if d['transport'] == 3 and v is not Variant.ORDINARY: continue
                    a = scope['_stack_arrival'](v).produced.layout
                    wrong = scope['Layout'](frozenset(Axis))
                    rows[v] = NS(source=wrong if d['transport'] == 2 else a,
                        compute=scope['Layout'](frozenset()), returned=wrong if d['transport'] == 1 else a,
                        group=Group.ATTN_TP, decode_group=None)
                transport = NS(rows=rows, bind=None)
                transport.facts = lambda: transport
            common = dict(read=r, update=u, output_transform=transform,
                sum_impl=Sum(lambda *a: None) if d['sum'] else None, row_transport=transport)
            if d['ffn']:
                s = scope['declare_ffn'](**common, sparse=d['sparse'],
                    dense_tp_size=None if d['dense'] < 0 else d['dense'],
                    exit_rows=None if d['exit'] < 0 else list(Exit)[d['exit']],
                    output_complete=d['complete'], output_on_cp_shards=d['cp_output'],
                    next_layer_sparse=d['next_sparse'])
            else:
                s = scope['declare_attn'](**common, reduction=Reduction.ALWAYS_PARTIAL if d['partial'] else Reduction.EXIT_SCOPED,
                    gathers_attn_tp_input=d['gathers'], tp_group=list(Group)[d['group']],
                    ordinary_tp_group=None if d['ordinary'] < 0 else list(Group)[d['ordinary']], in_token_order=d['ordered'])
            # Fields set by the stack rather than public declare_* keywords.
            s = replace(s, terminal=d['terminal'], writes_at_handoff=d['handoff'])
            return scope['facts_of'](s) if d['facts'] else s
        try:
            if 'appends' in case:
                appends=[]; returned=[]
                for a in case['appends']:
                    ds=[declaration(d) for d in a['stages']]
                    for d in ds:
                        if d.terminal or d.previous is not None or d.prepared_from is not None: raise ValueError()
                    bs=tuple(NS(plan=None,declaration=replace(d)) for d in ds)
                    ds=[b.declaration for b in bs]
                    source=None if a['from']<0 else returned[a['from']].declaration
                    appends.append(scope['_Append'](ds,[(None,{}) for d in ds],source,bs,'fixture'))
                    returned.extend(bs)
                before=declaration(case['before']);after=declaration(case['after'])
                final=NS(accepts_pending_update=lambda u:case['accepts'],reads_attn_tp_slices=case['slice'])
                scope['_bind_stack'](appends,previous=before,following=after,final_read=final)
                result=[]
                for b in returned:
                    d,p=b.declaration,b.plan
                    result.append(dict(terminal=d.terminal, previous=None if d.previous is None else list(Kind).index(d.previous.kind),
                        branch=d.prepared_from is not None, exit=None if d.exit_rows is None else list(Exit).index(d.exit_rows),
                        handoff=d.writes_at_handoff, enter=p.enters_stack,direct=p.finishes_directly,
                        edges=[[list(Variant).index(v),edge(e.incoming),edge(e.outgoing)] for v,e in p.edges.items()],
                        capture=[bool(path.entry.capture_preserves_residual) for path in p.paths.values()]))
                return dict(stages=result)
            line = [declaration(d) for d in case['stages']]
            before, after = declaration(case['before']), declaration(case['after'])
            final = NS(accepts_pending_update=lambda u: case['accepts'], reads_attn_tp_slices=case['slice'])
            if case['handoff']:
                before = scope['_handed_off'](before)
                line[-1] = scope['_handed_off'](line[-1])
            if case['end']: line[-1] = scope['_ended'](line[-1], final)
            connections = scope['_connect_line'](line, ['fixture'] * len(line), before=before, after=after, final_read=final)
            fork = None
            if case['fork']:
                fork = [[list(Variant).index(v), mask(a.produced.layout), mask(a.residual)]
                        for v, a in scope['_fork_input'](connections[0]).items()]
            return dict(connections=[[edges(e.exits), edges(e.entries)] for e in connections], fork=fork)
        except NotImplementedError: return dict(error='unsupported')
        except ValueError: return dict(error='invalid')

    rng = random.Random(22999)
    base_config = dict(tp=1, atp=1, dp=1, cp=1, mdp=1, dense=1, dp_on=False,
        unpadded=False, prefill_cp=False, scattered=False, a2a_none=True, moe_local=False,
        sp=False, cp_gather=False, cp_rs=False, moe_cp=False, sharing=False, tbo=False,
        ag=False, strategy='ar')
    def stage(ffn=False):
        return dict(ffn=ffn, sparse=False, terminal=False, update=21, read=1,
            partial=not ffn, gathers=not ffn, group=0, ordinary=-1, ordered=False,
            dense=-1, exit=-1, handoff=False, complete=False, cp_output=False,
            transform=-1, sum=False, transport=-1, next_sparse=False, facts=False)
    cases = []
    for tp in (1,2,4,8):
        for dp, cp in itertools.product((1,2,4,8), repeat=2):
            if tp % (dp * cp): continue
            for strategy, local in itertools.product(('ar','rs','rsv','rs+rsv'), (False,True)):
                c = dict(base_config, tp=tp, atp=tp//dp//cp, dp=dp, cp=cp,
                         dense=1 if local else tp, dp_on=dp>1, prefill_cp=cp>1,
                         cp_gather=cp>1, cp_rs=cp>1, strategy=strategy)
                for mode in range(16):
                    cc = dict(c, sp=bool(mode & 1), scattered=bool(mode & 2),
                              unpadded=bool(mode & 4), moe_local=bool(mode & 8))
                    stages = [stage(), stage(True), stage(), dict(stage(True), terminal=True)]
                    stages[1]['sparse'] = bool(mode & 8)
                    cases.append(dict(config=cc, stages=stages, before=None, after=None,
                        accepts=False, slice=False, handoff=False, end=False, fork=False))
                for _ in range(80):
                    cc = dict(c)
                    for key in ('sp','scattered','unpadded','moe_local','cp_gather','cp_rs','moe_cp','sharing','tbo','ag'):
                        cc[key] = bool(rng.randrange(2))
                    cc['mdp'] = rng.choice((1,cp,tp))
                    def random_stage():
                        s = stage(bool(rng.randrange(2)))
                        s.update(terminal=bool(rng.randrange(2)), update=rng.choice((1,5,21,2,6,10,14,3,8,16)),
                                 read=rng.randrange(8), transform=rng.choice((-1,-1,0,1)),
                                 sum=rng.randrange(12)==0, facts=rng.randrange(5)==0,
                                 transport=rng.choice((-1,-1,-1,-1,0,1,2,3)))
                        if s['ffn']:
                            s.update(sparse=bool(rng.randrange(2)), dense=rng.choice((-1,1,cc['atp'],tp,tp+1)),
                                     exit=rng.choice((-1,-1,0,1,2)), complete=bool(rng.randrange(2)),
                                     cp_output=rng.randrange(8)==0, next_sparse=bool(rng.randrange(2)))
                        else:
                            s.update(partial=bool(rng.randrange(2)), gathers=bool(rng.randrange(2)),
                                     group=rng.choice((0,0,2,1)), ordinary=rng.choice((-1,-1,0,2)),
                                     ordered=rng.randrange(8)==0)
                        return s
                    stages = [random_stage() for _ in range(rng.choice((1,2,4)))]
                    cases.append(dict(config=cc, stages=stages,
                        before=random_stage() if rng.randrange(4)==0 else None,
                        after=random_stage() if rng.randrange(4)==0 else None,
                        accepts=bool(rng.randrange(2)), slice=bool(rng.randrange(2)),
                        handoff=rng.randrange(4)==0, end=rng.randrange(4)==0, fork=rng.randrange(8)==0))
    if stack_mode:
        cases=[]
        for tp,dp,strategy,local,mode,shape in itertools.product((1,2,4,8),(1,2,4,8),('ar','rs'),(False,True),range(4),range(7)):
            if tp%dp: continue
            c=dict(base_config,tp=tp,dp=dp,atp=tp//dp,dense=1 if local else tp,dp_on=dp>1,
                   strategy=strategy,unpadded=bool(mode&1),scattered=bool(mode&2))
            attn=stage();ffn=stage(True)
            appends=[dict(stages=[attn,ffn], **{'from':-1}),dict(stages=[attn,ffn], **{'from':-1})]
            if shape==1: appends[-1]['stages']=[attn]
            if shape==2: appends=[dict(stages=[attn], **{'from':-1}),dict(stages=[ffn], **{'from':-1})]
            if shape==3: appends.append(dict(stages=[attn,ffn], **{'from':0}))
            if shape==4: appends.append(dict(stages=[ffn], **{'from':1}))
            if shape==5: appends[0]['stages'][1]=dict(ffn,update=4)
            if shape==6: appends[-1]['stages'][1]=dict(ffn,update=4)
            for remote in (False,True):
                cases.append(dict(config=c,appends=appends,before=ffn if remote else None,
                    after=attn if remote else None,accepts=False,slice=bool(mode&1)))
    expected = [run(c) for c in cases]
    p = subprocess.run([sys.argv[1]], input=''.join(json.dumps(c)+'\n' for c in cases), text=True, capture_output=True)
    if p.returncode: raise RuntimeError(p.stderr)
    actual = [json.loads(line) for line in p.stdout.splitlines()]
    assert len(actual) == len(expected), (len(actual),len(expected))
    for c,a,e in zip(cases,actual,expected): assert a == e, (c,a,e)
    valid = sum('error' not in e for e in expected)
    print(f'PASS {len(cases)} T {"stack bindings" if stack_mode else "declaration chains"} ({valid} connected, {len(cases)-valid} rejected)')
    return 0


if __name__ == '__main__': sys.exit(main())
