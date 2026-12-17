"""Exercise SGLang's unchanged, hash-checked eligibility, input adapters and cache scope."""
import ast
from contextlib import contextmanager
from enum import IntEnum, auto
import hashlib
import itertools
import json
import logging
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace as NS
from typing import Callable, Optional


def main():
    root = os.environ.get('QVAC_GRID_TEST_UPSTREAM_SOURCE')
    base = Path(root or '') / 'python/sglang/srt'
    if not root or not (base / 'layers/layer_boundary/adapters/attention.py').is_file():
        print('SKIP: QVAC_GRID_TEST_UPSTREAM_SOURCE unavailable')
        return 77
    try:
        import torch
    except ImportError:
        print('SKIP: target torch unavailable')
        return 77
    torch.set_num_threads(1)
    env = dict(torch=torch, Callable=Callable, Optional=Optional, ForwardBatch=object,
               contextmanager=contextmanager, logging=logging, IntEnum=IntEnum, auto=auto)
    hashes = {
        'model_executor/forward_mode.py': 'fd163e125055d2e7fe0a88443bd3211035176b17efac00dcd7c3896e41a6e0bc',
        'layers/layer_boundary/adapters/attention.py': '0fd8080de9eda53b6c24d163b9c9e7423012a6a6c6360064121e840f1ac2ad56',
        'layers/layer_boundary/prepare.py': '1a6d490c8f57ed2b756539aac2abac0234a721b45a51754fc3ea035e06fa9171',
        'layers/layer_boundary/layout.py': '6548db26060958b7a9ddbf8026ea680fdb3dd8001552a69d2f66fb0d98210231',
    }
    def load(path, names):
        source = (base / path).read_bytes()
        if path in hashes:
            assert hashlib.sha256(source).hexdigest() == hashes[path], path
        tree = ast.parse(source)
        selected = [n for n in tree.body if getattr(n, 'name', '') in names]
        assert len(selected) == len(names), (path, names)
        exec(compile(ast.Module(body=selected, type_ignores=[]), str(base / path), 'exec'), env)
    load('model_executor/forward_mode.py', {'ForwardMode'})
    load('layers/layer_boundary/layout.py', {'is_dense_ffn_fully_dp', '_prefill_cp_shards_tokens', 'input_scattered_configured'})
    load('layers/layer_boundary/adapters/attention.py', {'AttentionInputs', 'AttnTpContext'})
    load('layers/layer_boundary/prepare.py', {'_attn_input_default', '_attn_input_scattered'})

    class Flags:
        attn_inputs = None
        attn_input_scattered = False
        def set(self, name, value):
            setattr(self, name, value)
        @contextmanager
        def scoped(self, **values):
            old = {k: getattr(self, k) for k in values}
            for k, v in values.items():
                setattr(self, k, v)
            try:
                yield
            finally:
                for k, v in old.items():
                    setattr(self, k, v)

    base_case = dict(kind='config', tp=2, dense=2, cp=1, enabled=True, dp=False,
                     cp_on=False, a2a_none=True, q=0, dsa=False, mhc=False,
                     accelerator=True, piecewise=False, eagle3=False, mode=1,
                     ids=True, tbo=False)
    cases = []
    # Every combination of context narrowing conditions; every ForwardMode,
    # including undefined/empty input IDs and two-batch overlap eligibility.
    for bits in itertools.product((False, True), repeat=7):
        c = dict(base_case)
        c.update(zip(('enabled', 'dsa', 'mhc', 'accelerator', 'piecewise', 'eagle3', 'ids'), bits))
        for mode, q, tbo in itertools.product((1, 2, 3, 4, 5, 6, 7, 9), (-1, 0, 4), (False, True)):
            cases.append(dict(c, mode=mode, q=q, tbo=tbo))
    for tp, dense, cp, dp, cp_on, a2a in itertools.product((1, 2, 4), (1, 2), (1, 2), (False, True), (False, True), (False, True)):
        cases.append(dict(base_case, tp=tp, dense=dense, cp=cp, dp=dp, cp_on=cp_on, a2a_none=a2a))
    for hook, dsa, scattered, outer, empty, quant, fail in itertools.product(
            (False, True), (False, True), (False, True), (False, True),
            (False, True), (False, True), range(4)):
        if quant and scattered and (dsa or not hook):
            continue  # These consumers require an unquantized tensor.
        cases.append(dict(base_case, kind='adapter', hook=hook, dsa=dsa, mhc=True,
                          scattered=scattered, outer=outer, empty=empty, tuple=quant, fail=fail))
    def reference(c):
        parallel = NS(enable_attn_tp_input_scattered=c['enabled'], tp_size=c['tp'],
                      attn_dp_enabled=c['dp'], attn_cp_size=c['cp'],
                      enable_prefill_cp=c['cp_on'], moe_dense_tp_size=c['dense'])
        flags = Flags()
        flags.attn_input_scattered = c.get('outer', False)
        env.update(get_parallel=lambda: parallel, get_forward=lambda: flags,
                   get_moe_a2a_backend=lambda: NS(is_none=lambda: c['a2a_none']),
                   _is_cuda=c['accelerator'], _is_npu=False,
                   Phase=NS(PREFILL=0), Backend=NS(TC_PIECEWISE=0),
                   check_cuda_graph_backend=lambda *_: c['piecewise'],
                   get_spec=lambda: NS(speculative_algorithm='EAGLE3' if c['eagle3'] else None))
        ctx = env['AttnTpContext']()
        env['get_attn_tp_context'] = lambda: ctx
        ctx.init_context(None if c['q'] < 0 else c['q'], c['dsa'], c['mhc'])
        mode_name = {1: 'EXTEND', 2: 'DECODE', 3: 'MIXED', 4: 'IDLE',
                     5: 'TARGET_VERIFY', 6: 'DRAFT_EXTEND_V2', 7: 'PREBUILT', 9: 'DLLM_EXTEND'}[c['mode']]
        batch = NS(forward_mode=env['ForwardMode'][mode_name],
                   input_ids=torch.zeros(4) if c['ids'] else None, can_run_tbo=c['tbo'])
        if c['kind'] == 'config':
            return [ctx.allow_input_scattered, ctx.use_input_scattered(batch), ctx.is_dsa]
        events = []
        def hook(x, _):
            events.append('project')
            if c['fail'] == 1:
                raise RuntimeError('projection')
            return (x[0] if isinstance(x, tuple) else x) * 3
        def gather(x, _):
            events.append('gather')
            if c['fail'] == 2:
                raise RuntimeError('gather')
            return torch.cat((x, x + 10), 0)
        env['tp_gather'] = gather
        h = torch.arange(0 if c['empty'] else 6, dtype=torch.double).reshape(-1, 3)
        h = (h, h + 1) if c['tuple'] else h
        latent = None
        cached = error = inside = False
        try:
            with ctx.maybe_input_scattered(batch):
                inside = ctx.input_scattered
                h = env['_attn_input_scattered' if c['scattered'] else '_attn_input_default'](
                    h, batch, hook if c['hook'] else None)
                if c['hook']:
                    latent = ctx.fetch_qkv_latent()
                    cached = latent is ctx.fetch_qkv_latent()
                if c['fail'] == 3:
                    raise RuntimeError('body')
        except Exception:
            error = True
        return dict(events=events, input=(h[0] if isinstance(h, tuple) else h).flatten().tolist(),
                    latent=None if latent is None else latent.flatten().tolist(), error=error,
                    cached=cached, inside=inside, restored=ctx.input_scattered,
                    released=flags.attn_inputs is None)
    result = subprocess.run([sys.argv[1]], input=''.join(json.dumps(c)+'\n' for c in cases),
                            text=True, capture_output=True, check=True)
    actual = [json.loads(line) for line in result.stdout.splitlines()]
    assert len(actual) == len(cases), result.stderr
    for i, (c, native) in enumerate(zip(cases, actual)):
        expected = reference(c)
        assert native == expected, (i, c, native, expected)
    print(f'{len(cases)} T attention-context cases exact')
    return 0


if __name__ == '__main__':
    sys.exit(main())
