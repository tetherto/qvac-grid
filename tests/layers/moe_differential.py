#!/usr/bin/env python3
"""SGLang torch routing oracle, replayed by the C++ scaffolding.

The routing functions come from the checkout named by
QVAC_GRID_TEST_UPSTREAM_SOURCE; the reference virtualenv supplies torch.
"""
import ast
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
sys.path.append(str(Path(__file__).resolve().parents[2] / "tools"))
from sglang_commit import SGLANG_COMMIT  # noqa: E402


PIN = SGLANG_COMMIT


def record(out):
    import torch
    import torch.nn.functional as F
    from safetensors.torch import save_file
    from typing import Optional, Tuple
    checkout = os.environ['QVAC_GRID_TEST_UPSTREAM_SOURCE']
    # Execute the checkout's function ASTs, stripping only compile decorators.
    # No imports of GPU-only modules and no copied routing formulas.
    ns = dict(torch=torch, F=F, Optional=Optional, Tuple=Tuple, _RENORMALIZE_SUM_EPSILON=1e-20)
    hashes = {}
    for file, names in [('topk.py', ['fused_shared_expert_weight', 'fused_topk_torch_native', 'grouped_topk_gpu', 'biased_grouped_topk_impl']),
                        ('hash_topk.py', ['_forward_torch', '_init_default_tid2eid'])]:
        source = subprocess.check_output(
            ['git', '-C', checkout, 'show', f'{PIN}:python/sglang/srt/layers/moe/{file}'], text=True)
        hashes[file] = hashlib.sha256(source.encode()).hexdigest()
        tree = ast.parse(source)
        nodes = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name in names]
        for node in nodes:
            node.decorator_list = []
            exec(compile(ast.Module(body=[node], type_ignores=[]), file, 'exec'), ns)
    torch.set_num_threads(1)
    torch.manual_seed(761)
    tensors, cases = {}, []
    def add(kind, logits, kw, bias=None, live=None):
        idx = str(len(cases))
        hidden = torch.zeros(logits.shape[0], 3)
        if kind == 'hash':
            from types import SimpleNamespace
            obj = SimpleNamespace(score_func=kw['scoring_func'], topk=kw['topk'],
                num_experts=logits.shape[1], num_shared_topk_slots=kw['num_fused_shared_experts'],
                routed_scaling_factor=kw['routed_scaling_factor'],
                tid2eid=torch.empty(31, kw['topk']-kw['num_fused_shared_experts'], dtype=torch.int32))
            ns['_init_default_tid2eid'](obj)
            # Exercise both initialized and checkpoint-loaded maps.
            default_map = len(cases) % 2 == 0
            if not default_map:
                obj.tid2eid = obj.tid2eid.flip(0).contiguous()
            tokens = torch.arange(logits.shape[0], dtype=torch.int64) % 31
            # The gather in _forward_torch expects int64 on this torch version;
            # the toolchain the checkout targets also supports its int32 gather.
            w, ids = ns['_forward_torch'](obj, logits, tokens)
            if kw['apply_routed_scaling_factor_on_output']: w = w * kw['routed_scaling_factor']
            tensors[idx+'.map'] = obj.tid2eid.contiguous().clone()
            tensors[idx+'.tokens'] = tokens
        else:
            name = {'plain':'fused_topk_torch_native', 'group':'grouped_topk_gpu', 'biased':'biased_grouped_topk_impl'}[kind]
            args = dict(kw)
            if bias is not None: args['correction_bias'] = bias
            w, ids = ns[name](hidden, logits, **args)
        ids = ids.to(torch.int32)
        if live is not None: ids[live:] = -1
        for key, tensor in [('logits',logits), ('weights',w), ('ids',ids)]:
            tensors[idx+'.'+key] = tensor.contiguous().clone()
        if bias is not None: tensors[idx+'.bias'] = bias.clone()
        cases.append(dict(id=idx, kind=kind, kwargs=kw, bias=bias is not None, live=live,
                          default_map=(default_map if kind == 'hash' else False)))
    for dtype in [torch.float32, torch.bfloat16, torch.float16]:
        for rows in [0, 1, 7, 33]:
            for experts, k in [(8,1), (16,4), (64,8)]:
                for scoring in ['softmax','sigmoid','sqrtsoftplus']:
                    for renorm in [False,True]:
                        x = torch.randn(rows, experts).to(dtype)
                        for bias in [None, torch.randn(experts)]:
                            add('plain', x, dict(topk=k, renormalize=renorm, scoring_func=scoring), bias,
                                live=rows//2 if rows == 7 else None)
    for dtype in [torch.float32, torch.bfloat16]:
        for rows in [1, 7, 33]:
            for bias in [None, torch.randn(32)]:
                for renorm in [False, True]:
                    for shared in [0,1]:
                        kw = dict(topk=4, renormalize=renorm, num_expert_group=4, topk_group=2,
                                  num_fused_shared_experts=shared, routed_scaling_factor=1.5,
                                  apply_routed_scaling_factor_on_output=True)
                        if bias is None: kw['scoring_func']='sigmoid'
                        add('group' if bias is None else 'biased', torch.randn(rows,32).to(dtype), kw, bias)
    for dtype in [torch.float32, torch.bfloat16]:
        for rows in [0,1,7,33]:
            for scoring in ['softmax','sigmoid','sqrtsoftplus']:
                for shared, scale in [(0,False),(0,True),(1,False)]:
                    add('hash', torch.randn(rows,16).to(dtype), dict(topk=4, scoring_func=scoring,
                        num_fused_shared_experts=shared, routed_scaling_factor=1.5,
                        apply_routed_scaling_factor_on_output=scale), live=rows//2 if rows == 7 else None)
    # Underflow and ties remain reference ATen decisions, not a C++ reimplementation of topk.
    for value in [-1000., 0., 1000.]:
        for scoring in ['softmax','sigmoid','sqrtsoftplus']:
            add('plain', torch.full((3,16),value), dict(topk=4,renormalize=True,scoring_func=scoring), torch.zeros(16))
    save_file(tensors, str(out/'model.safetensors'))
    (out/'model.safetensors.index.json').write_text(json.dumps({'weight_map': {k: 'model.safetensors' for k in tensors}}))
    (out/'cases.json').write_text(json.dumps(cases))
    (out/'oracle.json').write_text(json.dumps(dict(revision=PIN, sources=hashes, cases=len(cases)), indent=2))
    print(f'Pinned upstream oracle: {len(cases)} routing cases', flush=True)


if __name__ == '__main__':
    if sys.argv[1] == '--record':
        record(Path(sys.argv[2]))
    else:
        venv, replay = sys.argv[1:3]
        python = Path(venv)/'bin/python'
        if not python.is_file() or not Path(replay).is_file():
            print('QVAC_GRID_TEST_SKIPPED: upstream venv or replay missing')
            sys.exit(77)
        if not os.environ.get('QVAC_GRID_TEST_UPSTREAM_SOURCE'):
            print('QVAC_GRID_TEST_SKIPPED: set QVAC_GRID_TEST_UPSTREAM_SOURCE')
            sys.exit(77)
        scratch = os.environ.get('TMPDIR')
        if not scratch:
            print('QVAC_GRID_TEST_SKIPPED: set TMPDIR to workspace scratch')
            sys.exit(77)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES='', CUDA_DISABLE_PTX_JIT='1', PYTHONDONTWRITEBYTECODE='1')
        with tempfile.TemporaryDirectory(dir=scratch, prefix='moe-') as directory:
            subprocess.run([str(python), __file__, '--record', directory], check=True, env=env)
            subprocess.run([replay, directory], check=True, env=env)
