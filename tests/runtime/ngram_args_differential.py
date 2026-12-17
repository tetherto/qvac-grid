"""Upstream NGRAM field schema/hook vs production CLI, resolution and rank wire."""
import argparse
import ast
import copy
import json
import logging
import os
from pathlib import Path
import shutil
import subprocess
import sys

NGRAM_DEFAULTS = dict(
    speculative_ngram_min_bfs_breadth=1,
    speculative_ngram_max_bfs_breadth=10,
    speculative_ngram_match_type='BFS',
    speculative_ngram_max_trie_depth=18,
    speculative_ngram_capacity=10000000,
    speculative_ngram_external_corpus_path=None,
    speculative_ngram_external_sam_budget=0,
    speculative_ngram_external_corpus_max_tokens=10000000)
DERIVED = ('max_running_requests', 'enable_mixed_chunk', 'disable_overlap_schedule',
           'speculative_num_steps', 'speculative_eagle_topk', 'speculative_num_draft_tokens')


def cases():
    result = [('parse', False, []), ('cuda', False, [])]
    for name, default in NGRAM_DEFAULTS.items():
        value = 'corpus with spaces.jsonl' if default is None else 'PROB' if isinstance(default, str) else '7'
        flags = ['--' + name.replace('_', '-'), value]
        result.append(('parse', False, flags))
    result += [('cuda', False, flags) for flags in [
        ['--enable-mixed-chunk'], ['--max-running-requests', '7'],
        ['--speculative-num-draft-tokens', '1'], ['--speculative-num-draft-tokens', '0'],
        ['--speculative-num-draft-tokens', '-1'], ['--speculative-num-steps', '0'],
        ['--speculative-num-steps', '-4'], ['--speculative-eagle-topk', '999'],
        ['--speculative-ngram-max-bfs-breadth', '24'],
        ['--speculative-ngram-max-bfs-breadth', '-10'],
        ['--speculative-ngram-max-bfs-breadth', '0'],
        ['--speculative-ngram-max-bfs-breadth', '0', '--speculative-num-steps', '4'],
        ['--speculative-ngram-min-bfs-breadth', '0'],
        ['--speculative-ngram-capacity', '-1'],
        ['--speculative-ngram-max-trie-depth', '1'],
        ['--speculative-ngram-external-sam-budget', '24'],
        ['--speculative-ngram-external-corpus-max-tokens', '-1'],
        ['--speculative-ngram-external-corpus-path', 'corpus.jsonl'],
        ['--speculative-ngram-external-corpus-path', ''],
        ['--speculative-ngram-external-corpus-path', '', '--speculative-ngram-external-sam-budget', '2'],
        ['--speculative-ngram-external-corpus-path', 'c', '--speculative-ngram-external-sam-budget', '0'],
        ['--speculative-ngram-external-corpus-path', 'c', '--speculative-ngram-external-sam-budget', '2',
         '--speculative-ngram-external-corpus-max-tokens', '0'],
        ['--speculative-ngram-external-corpus-path', 'c', '--speculative-ngram-external-sam-budget', '12'],
        ['--speculative-ngram-external-corpus-path', 'c', '--speculative-ngram-external-sam-budget', '11'],
        ['--speculative-ngram-match-type', 'PROB', '--speculative-num-draft-tokens', '24',
         '--speculative-ngram-external-corpus-path', 'c', '--speculative-ngram-external-sam-budget', '23'],
        ['--speculative-ngram-max-bfs-breadth', '2', '--speculative-num-draft-tokens', '17',
         '--speculative-num-steps', '9', '--speculative-eagle-topk', '1'],
    ]]
    for backend in ('flashinfer', 'fa3', 'triton'):
        for page in ('1', '16'):
            for breadth in ('1', '4'):
                result.append(('cuda', False, ['--attention-backend', backend, '--page-size', page,
                    '--speculative-ngram-max-bfs-breadth', breadth]))
    for device in ('cpu', 'xpu', 'rocm', 'cuda'):
        for overlap in ([], ['--disable-overlap-schedule']):
            result.append((device, False, overlap))
    result.append(('cuda', True, []))
    return result


def parser(defaults):
    p = argparse.ArgumentParser()
    for key, value in defaults.items():
        p.add_argument('--' + key.replace('_', '-'), default=value,
            type=str if value is None or isinstance(value, str) else int,
            **({'choices': ['BFS', 'PROB']} if key == 'speculative_ngram_match_type' else {}))
    for key in ('speculative_num_steps', 'speculative_eagle_topk', 'speculative_num_draft_tokens',
                'max_running_requests'):
        p.add_argument('--' + key.replace('_', '-'), type=int, default=None)
    p.add_argument('--page-size', type=int, default=0)
    p.add_argument('--attention-backend', default='')
    p.add_argument('--enable-mixed-chunk', action='store_true')
    p.add_argument('--disable-overlap-schedule', action='store_true')
    return p


def oracle(source):
    fields = ast.parse((source / 'python/sglang/srt/arg_groups/fields/spec.py').read_text())
    cls = next(n for n in fields.body if isinstance(n, ast.ClassDef) and n.name == 'Spec')
    defaults = {n.target.id: eval(compile(ast.Expression(n.value), '<T default>', 'eval'),
                    {'__builtins__': {}})
                for n in cls.body if isinstance(n, ast.AnnAssign) and
                    n.target.id.startswith('speculative_ngram_')}
    assert defaults == NGRAM_DEFAULTS, defaults
    # Validate the source of the parser choice rather than inferring it from
    # native's accepted values. Other NGRAM fields have scalar CLI types.
    match = next(n for n in cls.body if isinstance(n, ast.AnnAssign) and
                 n.target.id == 'speculative_ngram_match_type')
    literal = next(n for n in ast.walk(match.annotation) if isinstance(n, ast.Subscript)
                   and isinstance(n.value, ast.Name) and n.value.id == 'Literal')
    assert ast.literal_eval(literal.slice) == ('BFS', 'PROB')
    path = source / 'python/sglang/srt/arg_groups/speculative_hook.py'
    nodes = [n for n in ast.parse(path.read_text()).body if isinstance(n, ast.FunctionDef)
             and n.name in ('_handle_ngram', '_disable_overlap_schedule_for_cpu')]
    def declare(args, owner, **values):
        vars(args).update(values)
    ns = dict(resolving_view=lambda args: args, resolved_view=lambda args: args,
              declare_resolution=declare, attn_dp_enabled_of=lambda args: args.dp,
              logger=logging.getLogger('ngram-args'))
    exec(compile(ast.Module(body=copy.deepcopy(nodes), type_ignores=[]), str(path), 'exec',
         flags=__import__('__future__').annotations.compiler_flag), ns)
    results = []
    for device, dp, flags in cases():
        args = parser(defaults).parse_args(flags)
        args.device, args.dp = device, dp
        try:
            if device != 'parse':
                ns['_handle_ngram'](args)
            results.append(dict(values={k: getattr(args, k) for k in (*defaults, *DERIVED)}))
        except Exception as error:
            results.append(dict(error=str(error)))
    return results


def main():
    if sys.argv[1] == '--oracle':
        print(json.dumps(oracle(Path(sys.argv[2]))))
        return 0
    probe = sys.argv[1]
    results = []
    for device, dp, flags in cases():
        run = subprocess.run([probe, device, str(int(dp)), '--model', 'dummy', '--artifacts', 'dummy',
            '--speculative-algorithm', 'NGRAM', *flags], capture_output=True, text=True, timeout=10)
        if run.returncode:
            assert run.returncode == 2, run
            results.append(dict(error=run.stderr.strip()))
            continue
        output = json.loads(run.stdout)
        actual = output['wire']
        keys = (*NGRAM_DEFAULTS, *DERIVED)
        values = {key: actual[key] for key in keys}
        if device == 'parse':
            # Native uses 0 for the pre-resolution optional spec fields and
            # request limit; the reference uses None. Explicit zero must stay
            # distinct.
            for key in DERIVED:
                if key.startswith('speculative_') or key == 'max_running_requests':
                    if '--' + key.replace('_', '-') not in flags and not values[key]:
                        values[key] = None
        assert all(output['public'][key] == actual[key] for key in NGRAM_DEFAULTS), output
        results.append(dict(values=values))
    first = results[1]['values']
    assert (first['speculative_num_draft_tokens'], first['speculative_eagle_topk'],
            first['speculative_num_steps'], first['max_running_requests']) == (12, 10, 1, 48)
    for flag in ('--speculative-ngram-match-type', '--speculative-ngram-capacity'):
        r = subprocess.run([probe, 'parse', '0', '--model', 'dummy', '--artifacts', 'dummy', flag, 'invalid'],
                           capture_output=True, text=True)
        assert r.returncode == 2, r
    # New NGRAM dimensions must not change the existing unsigned bounds when
    # speculation is off or when a learned draft is selected.
    for algorithm in ('none', 'EAGLE', 'NEXTN', 'DSPARK'):
        for value in ('-1', '4294967296'):
            r = subprocess.run([probe, 'parse', '0', '--model', 'dummy', '--artifacts', 'dummy',
                '--speculative-num-steps', value, '--speculative-algorithm', algorithm],
                capture_output=True, text=True)
            assert r.returncode == 2, r
            repeated = subprocess.run([probe, 'parse', '0', '--model', 'dummy', '--artifacts', 'dummy',
                '--speculative-num-steps', value, '--speculative-num-steps', '3',
                '--speculative-algorithm', algorithm], capture_output=True, text=True)
            assert repeated.returncode == 2, repeated
    run = subprocess.run([probe, 'cuda', '0', '--model', 'dummy', '--artifacts', 'dummy',
        '--speculative-algorithm', 'NGRAM', '--speculative-num-draft-tokens', str(-(1 << 63)),
        '--speculative-ngram-max-bfs-breadth', '-1'], capture_output=True, text=True)
    assert run.returncode == 2 and 'int64 range' in run.stderr, run
    if '--native-only' not in sys.argv:
        source = os.environ.get('QVAC_GRID_TEST_UPSTREAM_SOURCE')
        venv = os.environ.get('QVAC_GRID_TEST_UPSTREAM_VENV')
        python = str(Path(venv, 'bin/python')) if venv else sys.executable
        if not source or not (Path(source) / 'python/sglang/srt/arg_groups/speculative_hook.py').is_file() or not shutil.which(python):
            print('SKIP: set QVAC_GRID_TEST_UPSTREAM_SOURCE and QVAC_GRID_TEST_UPSTREAM_VENV')
            return 77
        run = subprocess.run([python, __file__, '--oracle', source], capture_output=True, text=True, timeout=60)
        if run.returncode:
            raise RuntimeError(run.stderr)
        expected = json.loads(run.stdout)
        for i, (actual, want) in enumerate(zip(results, expected, strict=True)):
            assert actual == want, (i, cases()[i], actual, want)
    print(f'NGRAM args: {len(results)} cases, rank/public projection and feature-off bounds pass')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
