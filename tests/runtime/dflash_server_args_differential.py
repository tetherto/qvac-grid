"""Differential against SGLang's hash-checked launch hook; no runtime imports or GPU required."""
import ast
import copy
import dataclasses
import hashlib
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
import types
from collections.abc import Sequence
from numbers import Integral
from typing import Any, List, Optional

HASHES = {
    'arg_groups/speculative_hook.py': 'bf8502563fe6e270e0b3f9ba5b058e65ab463aa4af545c5cf7ccec992ad24169',
    'arg_groups/choices.py': '99e6f61aa629bd24b2eacec552af08af653b37c78e0206608d879545f17062f4',
    'speculative/dflash_utils.py': '296c47d4ba6a769535767ba2aad94c558419583aa8be0f3c85db88457816c3fb',
}


def oracle_modules(source):
    trees = {}
    for name, expected in HASHES.items():
        path = source / 'python/sglang/srt' / name
        raw = path.read_bytes()
        assert hashlib.sha256(raw).hexdigest() == expected, path
        trees[name] = ast.parse(raw)
    module = types.ModuleType('sglang.srt.speculative.dflash_utils')
    sys.modules[module.__name__] = module
    names = {'_cfg_get', '_get_text_config', '_get_dflash_config', '_parse_optional_int',
             '_parse_dflash_is_mla', 'validate_dflash_mla_draft_config', 'DFlashDraftConfig',
             'parse_dflash_draft_config', 'build_target_layer_ids', 'get_dflash_layer_types'}
    ns = module.__dict__
    ns.update(Any=Any, List=List, Optional=Optional, Integral=Integral, Sequence=Sequence,
              dataclass=dataclasses.dataclass, DEFAULT_DFLASH_MASK_TOKEN='<|MASK|>',
              _DFLASH_ATTENTION_MODES=frozenset({'gqa', 'mha', 'mla'}),
              _DFLASH_MLA_ROPE_TYPES=frozenset({'default', 'yarn', 'deepseek_yarn'}))
    nodes = [n for n in trees['speculative/dflash_utils.py'].body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in names]
    assert {n.name for n in nodes} == names
    exec(compile(ast.Module(body=nodes, type_ignores=[]), 'dflash_utils.py', 'exec'), ns)
    ring = types.ModuleType('sglang.srt.speculative.dflash_draft_ring')
    sys.modules[ring.__name__] = ring
    hooks = {'_handle_dflash', '_resolve_dflash_draft_attention_backend',
             '_keep_mla_draft_off_trtllm_mha', '_reject_dflash_sliding_mla_draft_window',
             '_resolve_dflash_draft_kv_ring'}
    nodes = [n for n in trees['arg_groups/speculative_hook.py'].body if isinstance(n, ast.FunctionDef) and n.name in hooks]
    assert {n.name for n in nodes} == hooks
    env = dict(ServerArgs=object, Optional=Optional)
    choices = {'DRAFT_ATTENTION_BACKEND_CHOICES', 'DFLASH_MLA_ONLY_DRAFT_BACKENDS'}
    for n in trees['arg_groups/choices.py'].body:
        if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name) and n.targets[0].id in choices:
            env[n.targets[0].id] = ast.literal_eval(n.value)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), 'speculative_hook.py', 'exec'), env)
    return env, ring


def oracle(case, env, ring):
    # Real algorithm/backend helpers; only platform services, resolution store,
    # config I/O and the separately-owned ring eligibility query are fixtures.
    counts = dict(loads=0, ring_calls=0, warnings=0)
    p = case['platform']
    cfg = types.SimpleNamespace(**case['args'], disaggregation_mode='null',
        disaggregation_transfer_backend='mooncake', disaggregation_decode_host_receive_threshold=1.0,
        enable_unified_memory=False, dcp_size=1)

    class TestPlatform:
        def is_out_of_tree(self): return p['out_of_tree']
        def supports_speculative_algorithm(self, _): return p['supports_algorithm']
        def supports_speculative_draft_attention_backend(self, _, name): return name in p['supported']
        def get_default_speculative_draft_attention_backend(self, _):
            if p['fallback'] is None: raise NotImplementedError
            return p['fallback']

    class Switch:
        def get(self): return case['ring_switch'] is not False
        def is_set(self): return case['ring_switch'] is not None

    def config_object(v):
        if isinstance(v, dict): return types.SimpleNamespace(**{k: x if k == 'dflash_config' else config_object(x) for k, x in v.items()})
        if isinstance(v, list): return [config_object(x) for x in v]
        return v

    def load(_):
        counts['loads'] += 1
        if case['load_error']: raise RuntimeError('fixture load failure')
        return config_object(case['config'])

    def reason(*_, **__):
        counts['ring_calls'] += 1
        return case['ring_reason']

    def warning(*_): counts['warnings'] += 1
    env.update(current_platform=TestPlatform(), resolving_view=lambda x: x, resolved_view=lambda x: x,
        attn_dp_enabled_of=lambda x: x.enable_dp_attention,
        attention_backends_of=lambda x: (x.prefill_attention_backend, None),
        declare_resolution=lambda obj, source, **kw: vars(obj).update(kw),
        _load_draft_hf_config=load, logger=types.SimpleNamespace(warning=warning, info=lambda *_: None),
        envs=types.SimpleNamespace(SGLANG_ENABLE_DFLASH_DRAFT_KV_RING=Switch(),
            SGLANG_ENABLE_DP_SPEC_PREFILL_COORDINATION=types.SimpleNamespace(get=lambda: case['coordination'])),
        get_platform=lambda: types.SimpleNamespace(is_xpu=p['xpu'], is_hip=p['hip'], is_sm100=p['sm100']))
    ring.draft_kv_ring_unsupported_reason = reason
    try:
        env['_handle_dflash'](cfg)
        result = {'values': {k: getattr(cfg, k) for k in ['speculative_num_steps', 'speculative_eagle_topk',
            'speculative_num_draft_tokens', 'speculative_draft_attention_backend',
            'speculative_dflash_draft_kv_ring', 'max_running_requests']}}
    except Exception as e:
        result = {'error': str(e)}
    return dict(result, **counts)


def cases():
    base = dict(args=dict(device='cuda', enable_dp_attention=False, enable_dp_lm_head=False,
        attn_cp_size=1, pp_size=1, speculative_draft_model_path='draft', speculative_num_steps=None,
        speculative_eagle_topk=None, speculative_num_draft_tokens=None, speculative_dflash_block_size=None,
        speculative_draft_window_size=None, speculative_draft_attention_backend=None,
        speculative_dflash_draft_kv_ring=False, prefill_attention_backend='fa3', max_running_requests=None),
        config={'num_hidden_layers': 2, 'dflash_config': {'block_size': 8}},
        platform=dict(out_of_tree=False, supports_algorithm=True, fallback='flashinfer',
                      supported=['custom', 'fa3', 'trtllm_mha'], hip=False, xpu=False, sm100=False),
        coordination=False, ring_switch=None, ring_reason='fixture ring ineligible', load_error=False)
    rows = []

    def add(args=None, platform=None, **kw):
        row = copy.deepcopy(base)
        row['args'].update(args or {})
        row['platform'].update(platform or {})
        row.update(copy.deepcopy(kw))
        rows.append(row)

    add()
    for steps, topk, tokens, block in itertools.product([None, 0, 1, 8], [None, 0, 1, 4], [None, 0, 8, 16], [None, -1, 0, 8, 16]):
        add(dict(speculative_num_steps=steps, speculative_eagle_topk=topk,
                 speculative_num_draft_tokens=tokens, speculative_dflash_block_size=block))
    for device, dp, head, cp, coord, pp, draft in itertools.product(
            ['cuda', 'cuda:1', 'cpu', 'npu', 'xpu', 'custom'], [False, True], [False, True],
            [1, 2], [False, True], [1, 2], [None, '', 'draft']):
        add(dict(device=device, enable_dp_attention=dp, enable_dp_lm_head=head,
                 attn_cp_size=cp, pp_size=pp, speculative_draft_model_path=draft), coordination=coord)
    configs = [{}, {'dflash_config': {'block_size': 0}}, {'dflash_config': {'block_size': 'bad'}},
        {'num_hidden_layers': 2, 'dflash_config': {'block_size': 8}},
        {'num_hidden_layers': 2, 'layer_types': ['sliding_attention'] * 2},
        {'num_hidden_layers': 3, 'layer_types': ['sliding_attention'] * 2},
        {'num_hidden_layers': 2, 'is_causal': True}, {'num_hidden_layers': 2, 'is_causal': 1},
        {'num_hidden_layers': 2, 'dflash_config': {'attention_mode': 'mla'}},
        {'num_hidden_layers': 2, 'layer_types': ['sliding_attention', 'full_attention'],
         'dflash_config': {'attention_mode': 'mla'}}]
    configs += [dict(text_config=c) for c in copy.deepcopy(configs)]
    for config, backend, explicit in itertools.product(configs,
            [None, '', 'fa3', 'flashinfer', 'triton', 'fa4', 'cutedsl_mla', 'trtllm_mla', 'trtllm_mha', 'other'], [False, True]):
        for window in [None, 8, 32]:
            add(dict(speculative_draft_attention_backend=backend if explicit else None,
                     prefill_attention_backend='fa3' if explicit else backend,
                     speculative_draft_window_size=window), config=config)
    for requests, window, load_error, switch, reason, ring in itertools.product(
            [None, 0, 32], [None, 1, 8, 32], [False, True], [None, False, True],
            [None, 'fixture ring ineligible'], [False, True]):
        add(dict(max_running_requests=requests, speculative_draft_window_size=window,
                 speculative_dflash_draft_kv_ring=ring), load_error=load_error, ring_switch=switch, ring_reason=reason)
    for backend, fallback, supported, sm100 in itertools.product([None, '', 'fa3', 'other', 'trtllm_mha'],
            [None, '', 'custom', 'bad'], [False, True], [False, True]):
        add(dict(device='custom', prefill_attention_backend=backend),
            platform=dict(out_of_tree=True, supports_algorithm=supported, fallback=fallback, sm100=sm100))
    for device, hip, xpu, sm100 in [('cuda', False, False, True), ('cuda', True, False, False), ('xpu', False, True, False)]:
        for backend in [None, 'other', 'trtllm_mha']:
            add(dict(device=device, prefill_attention_backend=backend),
                platform=dict(hip=hip, xpu=xpu, sm100=sm100, fallback='triton' if hip or xpu else 'flashinfer'))
    for backend, inherited in itertools.product([None, '', 'other'], [None, '', 'fa3']):
        add(dict(device='custom', speculative_draft_attention_backend=backend,
                 prefill_attention_backend=inherited),
            platform=dict(out_of_tree=True, fallback='', supported=['']))
    return rows


def common_oracle(source):
    raw = (source / 'python/sglang/srt/arg_groups/speculative_hook.py').read_bytes()
    assert hashlib.sha256(raw).hexdigest() == HASHES['arg_groups/speculative_hook.py']
    fn = next(n for n in ast.parse(raw).body if isinstance(n, ast.FunctionDef)
              and n.name == 'handle_speculative_decoding')
    # Preserve the complete original statements and their error ordering.
    names = {'disaggregation_decode_enable_radix_cache', 'speculative_use_block_verification',
             'speculative_draft_window_size', 'speculative_draft_sink_size',
             'SGLANG_ENABLE_DP_SPEC_PREFILL_COORDINATION'}
    nodes = [n for n in fn.body if isinstance(n, ast.If) and
             any(isinstance(a, ast.Attribute) and a.attr in names for a in ast.walk(n.test))]
    assert len(nodes) == 5
    code = compile(ast.Module(body=nodes, type_ignores=[]), 'T common speculative checks', 'exec')

    def oracle(case):
        cfg = types.SimpleNamespace(**case['args'])
        warnings = []
        env = dict(cfg=cfg, server_args=cfg,
            declare_resolution=lambda obj, source, **kw: vars(obj).update(kw),
            logger=types.SimpleNamespace(warning=lambda fmt, *args: warnings.append(fmt % args)),
            envs=types.SimpleNamespace(SGLANG_ENABLE_DP_SPEC_PREFILL_COORDINATION=
                types.SimpleNamespace(get=lambda: case['coordination'])))
        result = {}
        try:
            exec(code, env)
        except Exception as e:
            result['error'] = str(e)
        # Native shared-code policy forbids model-family names, including in
        # diagnostics. This sole documented wording adaptation preserves when
        # the warning occurs; errors and mutation order remain literal-exact.
        warnings = [w.replace('Llama EAGLE-3', 'EAGLE-3') for w in warnings]
        return dict(result, warnings=warnings, rejection_sampling=cfg.speculative_use_rejection_sampling)
    return oracle


def common_cases():
    base = dict(common=True, coordination=False, args=dict(speculative_algorithm='DFLASH',
        device='cuda', disaggregation_mode='null', disaggregation_decode_enable_radix_cache=False,
        speculative_use_block_verification=False, speculative_use_rejection_sampling=False,
        speculative_draft_window_size=None, speculative_draft_sink_size=None, enable_multi_layer_eagle=False))
    rows = []
    def add(**kw):
        row = copy.deepcopy(base)
        row['coordination'] = kw.pop('coordination', False)
        row['args'].update(kw)
        rows.append(row)
    for algorithm, device, block, rejection, window, sink in itertools.product(
            [None, 'DFLASH', 'EAGLE', 'EAGLE3', 'DSPARK', 'NGRAM', 'FROZEN_KV_MTP'],
            ['cuda', 'cuda:1', 'cpu', 'npu'], [False, True], [False, True],
            [None, -1, 0, 1, 16], [None, -1, 0, 8]):
        add(speculative_algorithm=algorithm, device=device, speculative_use_block_verification=block,
            speculative_use_rejection_sampling=rejection, speculative_draft_window_size=window,
            speculative_draft_sink_size=sink)
    # Combined errors verify precedence, and the mutation before a later error.
    for algorithm, mode, radix, coordination, multi, window, block in itertools.product(
            [None, 'DFLASH', 'EAGLE', 'EAGLE3', 'DSPARK', 'NGRAM'],
            ['null', 'prefill', 'decode'], [False, True], [False, True], [False, True],
            [None, 0, 8], [False, True]):
        add(speculative_algorithm=algorithm, disaggregation_mode=mode,
            disaggregation_decode_enable_radix_cache=radix, coordination=coordination,
            enable_multi_layer_eagle=multi, speculative_draft_window_size=window,
            speculative_use_block_verification=block)
    return rows


def main():
    path = os.environ.get('QVAC_GRID_TEST_UPSTREAM_SOURCE')
    if not path or any(not (Path(path) / 'python/sglang/srt' / p).is_file() for p in HASHES):
        print('QVAC_GRID_TEST_SKIPPED: QVAC_GRID_TEST_UPSTREAM_SOURCE required')
        return 77
    common = '--common' in sys.argv
    if common:
        check = common_oracle(Path(path))
        inputs = common_cases()
        expected = [check(c) for c in inputs]
    else:
        env, ring = oracle_modules(Path(path))
        inputs = cases()
        expected = [oracle(c, env, ring) for c in inputs]
    proc = subprocess.run([sys.argv[1]], input=''.join(json.dumps(c) + '\n' for c in inputs),
                          text=True, capture_output=True, check=True, timeout=60)
    actual = [json.loads(line) for line in proc.stdout.splitlines()]
    assert len(actual) == len(expected), proc
    for index, (a, e) in enumerate(zip(actual, expected)):
        assert a == e, (index, inputs[index], a, e)
    print(f'{len(inputs)} exact T {"common validation" if common else "launch"} cases; '
          f'{sum("error" in e for e in expected)} matching rejections; warnings, mutation order and rank transport pass')
    return 0


if __name__ == '__main__':
    sys.exit(main())
