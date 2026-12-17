"""Check upstream argv -> CLI resolution -> production rank transport."""
import ast
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

from server_args_differential import reference_parser


def main():
    parser, revision = reference_parser()
    if parser is None:
        return 0
    root = Path(os.environ['QVAC_GRID_TEST_UPSTREAM_SOURCE'])
    from sglang.srt.model_executor.cuda_graph_config import (
        Backend, CudaGraphConfig, Phase, default_cuda_graph_config)
    # Execute the pinned CLI hook and materialization unchanged, without
    # platform/CUDA initialization or ServerArgs.__post_init__ side effects.
    path = root / 'python/sglang/srt/arg_groups/cuda_graph_hook.py'
    names = {'parse_cuda_graph_config', 'generate_decode_cuda_graph_batch_sizes'}
    nodes = [n for n in ast.parse(path.read_text()).body
             if isinstance(n, ast.FunctionDef) and n.name in names]
    def declare(args, owner, **values):
        vars(args).update(values)
    ns = dict(Any=object, resolving_view=lambda args: args, declare_resolution=declare,
              Backend=Backend, Phase=Phase, CudaGraphConfig=CudaGraphConfig,
              default_cuda_graph_config=default_cuda_graph_config)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), ns)
    path = root / 'python/sglang/srt/arg_groups/memory_hook.py'
    hook = next(n for n in ast.parse(path.read_text()).body
                if isinstance(n, ast.FunctionDef) and n.name == 'handle_gpu_memory_settings')
    materialize = next(n for n in hook.body if isinstance(n, ast.If)
                       and ast.unparse(n.test) == "cfg.device != 'cpu'")
    program = compile(ast.Module(body=[materialize], type_ignores=[]), str(path), 'exec')
    profiles = json.loads((Path(__file__).parents[2] / 'tools/refactor_gate/profiles.json').read_text())
    cases = []
    for name, profile in profiles.items():
        for tp in profile['tp']:
            cases.append((f'{name}-tp{tp}', ['--tp-size', str(tp),
                          *profile['common'], *profile['upstream']]))
    cases.extend((f'maximum-{maximum}-{algorithm}',
                  ['--cuda-graph-max-bs-decode', str(maximum),
                   *(['--speculative-algorithm', algorithm] if algorithm else [])])
                 for maximum in (1, 8, 17, 128, 256) for algorithm in ('', 'EAGLE', 'DSPARK'))
    cases.extend([
        ('list-wins', ['--cuda-graph-max-bs-decode', '16', '--cuda-graph-bs-decode', '1', '4', '8']),
        ('maximum-first', ['--cuda-graph-bs-decode', '1', '4', '8', '--cuda-graph-max-bs-decode', '16']),
    ])
    probe = sys.argv[1]
    def native(flags, resolve=True):
        result = json.loads(subprocess.check_output([probe, *(['--resolve-cli'] if resolve else []),
            '--model-path', 'dummy', '--artifacts', 'dummy', *flags], text=True))
        # Original argv and explicit-option provenance can differ even when
        # an explicit alias selects the default value.
        result.pop('launch_command', None)
        result.pop('explicit_server_options', None)
        return result
    for label, flags in cases:
        expected = parser.parse_args(['--model-path', 'dummy', *flags])
        actual = native(flags)
        # Compare every field named by this argv, not a selected allowlist.
        for flag in (f.split('=')[0] for f in flags if f.startswith('--')):
            key = parser._option_string_actions[flag].dest
            if key == 'cuda_graph_bs_decode':
                continue  # Native CSV projection is checked after pinned resolution.
            assert actual[key] == getattr(expected, key), (label, key, actual[key], getattr(expected, key))
        # Gate profiles with no explicit decode sizes keep device-tier defaults;
        # cuda_graph_config_differential.py tests that separate
        # hardware-dependent resolution.
        if expected.cuda_graph_bs_decode is not None or expected.cuda_graph_max_bs_decode is not None:
            ns['parse_cuda_graph_config'](expected)
            ns.update(cfg=expected, server_args=expected,
                      decode_cuda_graph_config=expected.cuda_graph_config.decode)
            exec(program, ns)
            want = expected.cuda_graph_config.decode.bs
            assert actual['cuda_graph_batch_sizes'] == ','.join(map(str, want)), (label, actual, want)
    aliases = [(['--cache-policy', 'none'], ['--disable-radix-cache']),
               (['--cache-policy', 'radix'], []),
               (['--cuda-graph-batch-sizes', '1,2,4,8'], ['--cuda-graph-bs-decode', '1', '2', '4', '8'])]
    for legacy, canonical in aliases:
        assert native(legacy) == native(canonical), (legacy, canonical)
    for value in ('0', '-0.1', '1.1', 'nan', 'inf'):
        result = subprocess.run([probe, '--model-path', 'dummy', '--artifacts', 'dummy',
                                 '--swa-full-tokens-ratio', value], capture_output=True, text=True)
        assert result.returncode == 2 and '--swa-full-tokens-ratio' in result.stderr, result
    print(json.dumps(dict(status='pass', profiles=5, resolution_cases=len(cases),
                          aliases=len(aliases), invalid_ratios=5, upstream=revision)))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
