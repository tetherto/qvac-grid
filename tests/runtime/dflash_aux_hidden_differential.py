"""Runner capture startup against SGLang's original resolver; CPU, no model load."""
import ast
import hashlib
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
import types

from dflash_server_args_differential import oracle_modules


def main():
    source = os.environ.get('QVAC_GRID_TEST_UPSTREAM_SOURCE')
    path = Path(source or '') / 'python/sglang/srt/model_executor/model_runner_components/spec_aux_hidden_state.py'
    if not source or not path.is_file():
        print('QVAC_GRID_TEST_SKIPPED: QVAC_GRID_TEST_UPSTREAM_SOURCE required')
        return 77
    raw = path.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == 'e8910b45ac98eff650d764c1fcbe7211311e7ab3bbdee1f7dbc29c97aa1e08f2'
    oracle_modules(Path(source))
    nodes = [n for n in ast.parse(raw).body if isinstance(n, ast.FunctionDef)
             and n.name == '_resolve_dflash_aux_hidden_state']
    assert len(nodes) == 1
    env = dict(SpecAuxHiddenStateConfig=object, ServerArgs=object, ModelConfig=object,
               SpeculativeAlgorithm=object)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), env)
    cases = []
    configs = [{}, {'num_hidden_layers': 0}, {'num_hidden_layers': 1},
               {'num_hidden_layers': 4}, {'num_hidden_layers': 4, 'num_target_layers': 12},
               {'num_hidden_layers': 4, 'dflash_config': {'target_layer_ids': [3, 1, 1]}},
               {'num_hidden_layers': 4, 'dflash_config': {'target_layer_ids': []}},
               {'num_hidden_layers': 4, 'dflash_config': {'target_layer_ids': [-1, 99]}},
               {'text_config': {'num_hidden_layers': 2, 'num_target_layers': 6}}]
    for cfg, enabled, draft, target, loops in itertools.product(
            configs, [False, True], [False, True], [None, -1, 0, 1, 6, 12, 64], [0, 1, 2, 3]):
        cases.append(dict(op='aux', config=cfg, enabled=enabled, is_draft=draft, target=target, loops=loops))

    def oracle(case):
        counts = dict(loads=0, warnings=0)
        def load(*_, **__):
            counts['loads'] += 1
            return types.SimpleNamespace(hf_config=case['config'])
        def warning(*_): counts['warnings'] += 1
        # Native's model hook retains architecture-specific index mapping;
        # this resolver boundary supplies layer-output IDs to that hook.
        env.update(ModelConfig=types.SimpleNamespace(from_server_args=load),
                   get_spec=lambda: types.SimpleNamespace(speculative_draft_model_path='draft',
                                                          speculative_draft_model_revision='main'),
                   logger=types.SimpleNamespace(warning=warning),
                   _map_muse_target_layer_ids=lambda **kw: kw['layer_ids'])
        aux = types.SimpleNamespace(dflash_use_aux_hidden_state=False, dflash_draft_num_layers=None,
                                    draft_kv_num_layers=None, dflash_target_layer_ids=[])
        model = types.SimpleNamespace(hf_config={}, hf_text_config=types.SimpleNamespace(
            num_hidden_layers=case['target'], num_loops=case['loops']))
        algo = types.SimpleNamespace(is_dflash_family=lambda: case['enabled'], is_dspark=lambda: False)
        try:
            env['_resolve_dflash_aux_hidden_state'](config=aux, server_args=object(),
                model_config=model, spec_algorithm=algo, is_draft_worker=case['is_draft'])
            result = dict(enabled=aux.dflash_use_aux_hidden_state, draft_layers=aux.dflash_draft_num_layers,
                          kv_layers=aux.draft_kv_num_layers, ids=aux.dflash_target_layer_ids)
        except Exception as exc:
            result = dict(error=str(exc))
        return dict(result, **counts)

    expected = [oracle(c) for c in cases]
    proc = subprocess.run([sys.argv[1]], input=''.join(json.dumps(c)+'\n' for c in cases),
                          text=True, capture_output=True, check=True, timeout=60)
    actual = [json.loads(line) for line in proc.stdout.splitlines()]
    assert len(actual) == len(expected), proc
    for case, got, want in zip(cases, actual, expected):
        assert got == want, (case, got, want)
    print(f'{len(cases)} exact T capture-startup cases: fields, errors, warnings and lazy loads')
    return 0


if __name__ == '__main__':
    sys.exit(main())
