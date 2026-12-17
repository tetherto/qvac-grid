"""SGLang's hash-checked mHC residual operations vs native reads, writes and stage wiring."""
import ast
from dataclasses import dataclass
import hashlib
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace as NS
from typing import Callable, Optional


def main():
    root = os.environ.get('QVAC_GRID_TEST_UPSTREAM_SOURCE')
    if not root:
        print('SKIP: QVAC_GRID_TEST_UPSTREAM_SOURCE unavailable')
        return 77
    try:
        import torch
    except ImportError:
        print('SKIP: target torch unavailable')
        return 77
    torch.set_num_threads(1)
    base = Path(root) / 'python/sglang'
    env = dict(torch=torch, dataclass=dataclass, Callable=Callable, Optional=Optional,
               LayerResidualOps=NS, ReadFacts=NS(of=lambda x: x), UpdateFacts=NS(of=lambda x: x))
    for path, digest, names in [
        ('kernels/ops/layernorm/mhc.py', '27100957ca5b417f3b505049099f06850efe7d5d078aa0ea20e35725be7cbcc7',
         {'hc_expand', 'hc_contract'}),
        ('srt/layers/layer_boundary/residual/mhc.py', '41aaeccd29786e142da51a2100bfbddb6bc27799c23c7c900a7ffbff513bfea3',
         {'MHCState', '_AttnReadout', '_AttnUpdate', '_FfnReadout', '_FfnUpdate'}),
    ]:
        if not (base / path).is_file():
            print('SKIP: missing upstream source', path)
            return 77
        source = (base / path).read_bytes()
        assert hashlib.sha256(source).hexdigest() == digest, path
        selected = [n for n in ast.parse(source).body if getattr(n, 'name', '') in names]
        assert len(selected) == len(names)
        exec(compile(ast.Module(body=selected, type_ignores=[]), str(base / path), 'exec'), env)
    cases = []
    for rows, hc, norm, norm_fused, fusion, last in itertools.product(
            (0, 1, 3, 17), (2, 4), (False, True), (False, True), range(3), (False, True)):
        c = dict(rows=rows, hc=hc, norm=norm, norm_fused=norm_fused, fusion=fusion,
                 last=last, slice=False, size=1, rank=0, invalid=0, stack=False)
        cases.append(c)
        if last:
            cases.append(dict(c, stack=True))
        for size in (2, 4):
            for rank in range(size):
                cases.append(dict(c, slice=True, size=size, rank=rank))
        for invalid in range(1, 9):
            cases.append(dict(c, invalid=invalid))

    def reference(c):
        events = []
        hc, rows = c['hc'], c['rows']
        env['get_parallel'] = lambda: NS(attn_tp_rank=c['rank'], attn_tp_size=c['size'])
        def pre_math(r, offset):
            h = r.unflatten(-1, (hc, 2)).mean(1) + offset
            comb = torch.arange(r.shape[0], dtype=r.dtype).unsqueeze(1).repeat(1, hc) + 1
            return h, comb, comb + 1, c['norm_fused']
        def post_math(h, r, comb, scale):
            return (r.unflatten(-1, (hc, 2)) + h.unsqueeze(1) * scale.unsqueeze(-1)
                    + comb.unsqueeze(-1)).flatten(1)
        def attn(r, *args):
            events.append('attn')
            return pre_math(r, 1)
        def ffn(r, *args):
            events.append('ffn')
            return pre_math(r, 2)
        def post(h, r, comb, scale):
            events.append('post')
            return post_math(h, r, comb, scale)
        def fused(hidden_states, residual, h_res, h_post, **kwargs):
            events.append('fused')
            if c['fusion'] == 1:
                return None
            r = post_math(hidden_states, residual, h_res, h_post)
            h, comb, scale, norm_fused = pre_math(r, 2)
            return h, r, comb, scale, norm_fused
        class Norm:
            weight = NS(data=None)
            variance_epsilon = 0
            def __call__(self, h):
                events.append('norm')
                return h * 2
        norm = Norm() if c['norm'] else None
        state = env['MHCState'](hc, attn, ffn, post, fused if c['fusion'] else None, c['last'])
        ops = state.residual_ops()
        h = torch.arange(rows * 2, dtype=torch.double).reshape(rows, 2)
        output = None
        identity = error = False
        try:
            expanded = ops.attn_readout.init_residual(h)
            options = dict(quant_format='fp8' if c['invalid'] == 1 else '',
                           post_residual_addition=h if c['invalid'] == 2 else None)
            h, residual = ops.attn_readout.read(expanded, norm, **options)
            identity = residual is expanded
            h = h + 3
            if c['slice']:
                residual = ops.attn_update.slice_residual_attn_tp(residual)
                h = h.tensor_split(c['size'])[c['rank']]
            update = ops.attn_update
            if c['invalid'] == 3:
                update = object()
            if c['invalid'] == 4:
                update = state.residual_ops().attn_update
            if c['invalid'] == 5:
                update = env['MHCState'](hc, attn, ffn, post).residual_ops().attn_update
            if c['invalid'] == 6:
                ops.attn_update.gather_residual_attn_tp(residual)
            if c['invalid'] == 7:
                ops.ffn_readout.read(residual, norm)
            if c['invalid'] == 8:
                ops.attn_readout.update_and_read(update, h, residual, norm)
            h, residual = ops.ffn_readout.update_and_read(update, h, residual, norm, **options)
            output = ops.ffn_update.update(h * 2, residual)
        except NotImplementedError:
            error = True
        facts = state.facts()
        return dict(events=events, output=None if output is None else output.flatten().tolist(),
                    shape=[] if output is None else list(output.shape), error=error, identity=identity,
                    clear=state.h_res is None and state.h_post is None,
                    facts=[facts.attn_readout.is_plain_norm, facts.attn_update.applied_at_exit,
                           facts.ffn_update.applied_at_exit, facts.ffn_update.outlives_layer])

    result = subprocess.run([sys.argv[1]], input=''.join(json.dumps(c) + '\n' for c in cases),
                            text=True, capture_output=True, check=True)
    actual = result.stdout.splitlines()
    assert len(actual) == len(cases), result.stderr
    for c, line in zip(cases, actual):
        expected = reference(c)
        assert json.loads(line) == expected, (c, json.loads(line), expected)
    print(f'{len(cases)} T mHC cases exact, including stack execution and uneven/empty slices')
    return 0


if __name__ == '__main__':
    sys.exit(main())
