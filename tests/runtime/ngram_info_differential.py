"""CPU NgramVerifyInput filter/merge against upstream without CUDA initialization."""
import ast
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


def relay(width, rows, start=0, future=False, seq=True):
    return dict(future_indices=list(range(start, start + rows)) if future else None,
        new_seq_lens=list(range(start + 10, start + 10 + rows)) if seq else None,
        accept_tokens=list(range(start, start + rows * width)),
        accept_lens=[1 + i % width for i in range(rows)])


def scenarios():
    result = []
    for width in (1, 4, 12, 24):
        for future in (False, True):
            for seq in (False, True):
                initial = relay(width, 4, future=future, seq=seq)
                other = relay(width, 2, 50, future=future, seq=seq)
                result.append(dict(width=width, initial=initial, operations=[
                    dict(op='filter', indices=[3, 1, 1, 0]),
                    dict(op='filter', indices=[1, 0, 1, 0], boolean=True),
                    dict(op='merge', other=other),
                    dict(op='filter', indices=[-1, 0]),
                    dict(op='filter', indices=[]),
                    dict(op='merge', other=other)]))
    # Missing fields assert in the same cases as the reference; no
    # native-only rejection.
    for future in (False, True):
        result.append(dict(width=4, initial=relay(4, 2, future=future), operations=[
            dict(op='merge', other=relay(4, 1, seq=False, future=not future))]))
    return result


def oracle(source, cases):
    import torch
    from typing import List, Optional
    path = source / 'python/sglang/srt/speculative/ngram_info.py'
    module = ast.parse(path.read_text())
    cls = next(n for n in module.body if isinstance(n, ast.ClassDef) and n.name == 'NgramVerifyInput')
    cls.body = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in (
        'filter_batch', 'merge_batch', 'max_tree_depth', 'tree_topk')]
    cls.bases = []
    ns = dict(torch=torch, List=List, Optional=Optional)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[cls], type_ignores=[])),
                 str(path), 'exec', flags=__import__('__future__').annotations.compiler_flag), ns)
    fields = ('future_indices', 'new_seq_lens', 'accept_tokens', 'accept_lens')
    def state(values, width):
        s = ns['NgramVerifyInput']()
        s.draft_token_num = s.num_tokens_per_req = s.num_tokens_for_logprob_per_req = width
        s.draft_token = torch.arange(width)
        for key in fields:
            setattr(s, key, None if values[key] is None else torch.tensor(values[key], dtype=torch.int64))
        return s
    def snapshot(s):
        result = {key:None if getattr(s, key) is None else getattr(s, key).flatten().tolist()
                  for key in (*fields, 'draft_token')}
        result.update({key:getattr(s, key) for key in (
            'max_tree_depth', 'tree_topk', 'num_tokens_per_req', 'num_tokens_for_logprob_per_req')})
        return result
    outputs = []
    for case in cases:
        s = state(case['initial'], case['width'])
        snapshots = [snapshot(s)]
        for op in case['operations']:
            try:
                if op['op'] == 'filter':
                    s.filter_batch(torch.tensor(op['indices'], dtype=torch.bool if op.get('boolean') else torch.int64))
                else:
                    s.merge_batch(state(op['other'], case['width']))
                snapshots.append(snapshot(s))
            except (AssertionError, RuntimeError, AttributeError):
                snapshots.append(dict(error=True))
        outputs.append(snapshots)
    return outputs


def main():
    cases = scenarios()
    if sys.argv[1] == '--oracle':
        print(json.dumps(oracle(Path(sys.argv[2]), cases)))
        return 0
    native = []
    for case in cases:
        run = subprocess.run([sys.argv[1]], input=json.dumps(case), text=True,
            capture_output=True, check=True, timeout=30)
        native.append(json.loads(run.stdout))
    if '--native-only' in sys.argv:
        for case, results in zip(cases[:16], native):
            assert not any('error' in r for r in results)
            assert all(r['draft_token'] == list(range(case['width'])) for r in results)
            last = results[-1]
            key = 'future_indices' if case['initial']['future_indices'] is not None else 'accept_tokens'
            assert last[key] == case['operations'][-1]['other'][key]
        assert all(r[-1] == dict(error=True) for r in native[-2:])
        print(f'NGRAM verify relay: {len(cases)} scenarios pass')
        return 0
    source = os.environ.get('QVAC_GRID_TEST_UPSTREAM_SOURCE')
    venv = os.environ.get('QVAC_GRID_TEST_UPSTREAM_VENV')
    python = str(Path(venv, 'bin/python')) if venv else sys.executable
    if not source or not (Path(source) / 'python/sglang/srt/speculative/ngram_info.py').is_file() or not shutil.which(python):
        print('SKIP: set QVAC_GRID_TEST_UPSTREAM_SOURCE and QVAC_GRID_TEST_UPSTREAM_VENV')
        return 77
    result = subprocess.run([python, __file__, '--oracle', source], text=True,
        capture_output=True, timeout=120)
    if result.returncode:
        raise RuntimeError(result.stderr)
    expected = json.loads(result.stdout)
    assert len(expected) == len(native)
    for i, (actual, want) in enumerate(zip(native, expected)):
        assert actual == want, (i, actual, want)
    print(f'NGRAM T verify relay differential: {len(cases)} scenarios exact')
    return 0


if __name__ == '__main__':
    sys.exit(main())
