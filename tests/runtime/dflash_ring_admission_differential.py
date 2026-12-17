"""SGLang's ring admission and launch binding; model DCP remains a borrowed service."""
import ast
import copy
import hashlib
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
import types
from typing import Any, Callable, Optional

from dflash_server_args_differential import HASHES, oracle_modules

RING_SHA = '5aa60a66345c9c4bc2f6bc350707624fe5c15d384cf6067ac9ffc9277daa15a5'


def main():
    source = Path(os.environ.get('QVAC_GRID_TEST_UPSTREAM_SOURCE', ''))
    path = source / 'python/sglang/srt/speculative/dflash_draft_ring.py'
    if not path.is_file() or any(not (source / 'python/sglang/srt' / p).is_file() for p in HASHES):
        print('QVAC_GRID_TEST_SKIPPED: QVAC_GRID_TEST_UPSTREAM_SOURCE required')
        return 77
    raw = path.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == RING_SHA
    env, ring = oracle_modules(source)
    node = next(n for n in ast.parse(raw).body if isinstance(n, ast.FunctionDef)
                and n.name == 'draft_kv_ring_unsupported_reason')
    ring_env = dict(Callable=Callable, Any=Any, Optional=Optional,
                    DFLASH_MLA_ONLY_DRAFT_BACKENDS=env['DFLASH_MLA_ONLY_DRAFT_BACKENDS'])
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), 'exec'), ring_env)
    ring.draft_kv_ring_unsupported_reason = ring_env[node.name]
    model = types.ModuleType('sglang.srt.configs.model_config')
    sys.modules[model.__name__] = model

    base = dict(ring=True, integrated=False, ring_switch=None, load_error=False,
        policy_error=False, effective_dcp=2,
        config={'num_hidden_layers': 2, 'layer_types': ['sliding_attention'] * 2,
                'dflash_config': {'attention_mode': 'mla'}},
        args=dict(draft_backend='cutedsl_mla', disaggregation_mode='null',
            disaggregation_transfer_backend='mooncake',
            disaggregation_decode_host_receive_threshold=1.0, enable_unified_memory=False, dcp_size=2))
    cases = []
    def add(args=None, **kw):
        c = copy.deepcopy(base)
        c['args'].update(args or {})
        c.update(copy.deepcopy(kw))
        cases.append(c)

    # Combined invalid inputs exercise short-circuit order and config laziness.
    for mode, transport, threshold, unified, backend, load_error in itertools.product(
            ['null', 'prefill', 'decode'], ['mooncake', 'nixl'], [0.5, 1.0, 1.5],
            [False, True], [None, 'fa3', 'cutedsl_mla', 'trtllm_mla', 'other'], [False, True]):
        add(dict(disaggregation_mode=mode, disaggregation_transfer_backend=transport,
            disaggregation_decode_host_receive_threshold=threshold,
            enable_unified_memory=unified, draft_backend=backend), load_error=load_error)
    configs = [{}, {'dflash_config': {'attention_mode': 'bad'}}]
    for types_ in [None, [], ['sliding_attention'], ['sliding_attention'] * 2,
                   ['sliding_attention', 'full_attention'], [None, True, 1], 'sliding_attention']:
        cfg = copy.deepcopy(base['config'])
        cfg['layer_types'] = types_
        configs.extend([cfg, {'text_config': cfg}])
    for config, dcp, effective, policy_error in itertools.product(configs, [1, 2, 4], [1, 2, 4], [False, True]):
        add(dict(dcp_size=dcp), config=config, effective_dcp=effective, policy_error=policy_error)
    # Full _handle_dflash -> _resolve_dflash_draft_kv_ring binding, without
    # replacing the eligibility function. Off/implicit/explicit enable differ.
    for backend, switch, unified, dcp, effective in itertools.product(
            ['fa3', 'cutedsl_mla', 'trtllm_mla'], [None, False, True], [False, True], [1, 2], [1, 2]):
        add(dict(draft_backend=backend, enable_unified_memory=unified, dcp_size=dcp),
            integrated=True, ring_switch=switch, effective_dcp=effective)

    def oracle(c):
        counts = dict(loads=0, policies=0)
        def objectify(v):
            if isinstance(v, dict):
                return types.SimpleNamespace(**{k: x if k == 'dflash_config' else objectify(x) for k, x in v.items()})
            return v
        def load(*_):
            counts['loads'] += 1
            if c['load_error']: raise RuntimeError('fixture load failure')
            return objectify(c['config'])
        def policy(config, *, dcp_size, is_nextn):
            counts['policies'] += 1
            assert is_nextn and dcp_size == c['args']['dcp_size']
            if c['policy_error']: raise RuntimeError('fixture policy failure')
            return c['effective_dcp']
        model.mla_attention_dcp_size = policy
        result = {}
        try:
            if not c['integrated']:
                result['reason'] = ring.draft_kv_ring_unsupported_reason(load, **c['args'])
            else:
                args = dict(c['args'])
                backend = args.pop('draft_backend')
                cfg = types.SimpleNamespace(**args, device='cuda', enable_dp_attention=False,
                    enable_dp_lm_head=False, attn_cp_size=1, pp_size=1,
                    speculative_draft_model_path='draft', speculative_num_steps=None,
                    speculative_eagle_topk=None, speculative_num_draft_tokens=16,
                    speculative_dflash_block_size=None, speculative_draft_window_size=None,
                    speculative_draft_attention_backend=backend, speculative_dflash_draft_kv_ring=False,
                    prefill_attention_backend=None, max_running_requests=256)
                class Switch:
                    def get(self): return c['ring_switch'] is not False
                    def is_set(self): return c['ring_switch'] is not None
                env.update(current_platform=types.SimpleNamespace(is_out_of_tree=lambda: False),
                    resolving_view=lambda x: x, resolved_view=lambda x: x,
                    attn_dp_enabled_of=lambda x: x.enable_dp_attention,
                    attention_backends_of=lambda x: (x.prefill_attention_backend, None),
                    declare_resolution=lambda obj, source, **kw: vars(obj).update(kw),
                    _load_draft_hf_config=load,
                    logger=types.SimpleNamespace(warning=lambda *_: None, info=lambda *_: None),
                    envs=types.SimpleNamespace(SGLANG_ENABLE_DFLASH_DRAFT_KV_RING=Switch()),
                    get_platform=lambda: types.SimpleNamespace(is_xpu=False, is_hip=False, is_sm100=False))
                env['_handle_dflash'](cfg)
                result['enabled'] = cfg.speculative_dflash_draft_kv_ring
        except Exception as e:
            result['error'] = str(e)
        return dict(result, **counts)

    expected = [oracle(c) for c in cases]
    proc = subprocess.run([sys.argv[1]], input=''.join(json.dumps(c) + '\n' for c in cases),
        text=True, capture_output=True, check=True, timeout=60)
    actual = [json.loads(line) for line in proc.stdout.splitlines()]
    assert len(actual) == len(expected), proc
    for i, (a, e) in enumerate(zip(actual, expected)):
        assert a == e, (i, cases[i], a, e)
    print(f'{len(cases)} exact T ring admission/launch cases; lazy load/DCP calls and explicit switch behavior pass')
    return 0


if __name__ == '__main__':
    sys.exit(main())
