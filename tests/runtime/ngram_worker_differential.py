"""NGRAM host stages against unchanged methods extracted from upstream's worker."""
import ast
import copy
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
from types import SimpleNamespace


def prepare(rows, width, pending=None):
    tokens, lengths = [], []
    for i, row in enumerate(rows):
        accepted = pending[i] if pending else []
        tokens.extend(accepted + [-1] * (width - len(accepted)))
        lengths.append(len(accepted))
    return dict(op='prepare', requests=rows, previous_tokens=tokens,
                previous_lengths=lengths)


def scenarios():
    cases = []
    for mode in ('BFS', 'PROB'):
        for width in (1, 4, 12, 24):
            for depth in (4, 18):
                for external in (False, True):
                    rng = random.Random(width * depth)
                    ops = []
                    if external:
                        ops.append(dict(op='load', id='code', chunks=[
                            list(range(1, 40)), [1, 2, 3, 5, 7, 11, 13]]))
                    ops.append(dict(op='put', tokens=[list(range(1, 40)),
                        [1, 2, 3, 20, 21, 22], [1, 2, 3, 20, 21, 23]]))
                    for step in range(16):
                        rows, pending = [], []
                        # Growing/shrinking/reordered decode batches, including
                        # a request leaving and returning under the same ID.
                        for i in rng.sample(range(4), 1 + step % 4):
                            output = list(range(4, 4 + step))
                            rows.append(dict(id=f'req-{i}', input=[1, 2, 3],
                                padded_input=[1, 1 << 60, 2, 3], output=output,
                                inflight=1 + (i + step) % 2))
                            pending.append(list(range(4 + step,
                                4 + step + min(width, 1 + i))))
                        ops += [prepare(rows, width, pending), dict(op='finish')]
                        if step in (3, 9):
                            # Flush is issued after pending work has retired.
                            # The reference reset deliberately does not drain
                            # its insert queue.
                            ops += [dict(op='sync'), dict(op='reset')]
                    # Long output/prompt tails, no output, root-only misses,
                    # and no pending accept relay. Preparation alone must not
                    # insert anything (the reference inserts only after a
                    # verify).
                    for input_ids, output in ((list(range(50)), []),
                                               ([1], list(range(60))),
                                               ([99, 100], [])):
                        rows = [dict(id='long', input=input_ids, output=output, inflight=1)]
                        ops += [prepare(rows, width), prepare(rows, width), dict(op='finish')]
                    ops += [prepare([], width), dict(op='finish')]
                    cases.append(dict(options=dict(match_type=mode, capacity=500,
                        max_trie_depth=depth, draft_token_num=width,
                        max_bfs_breadth=10, external_sam_budget=min(3, width - 1)
                        if external else 0, external_corpus_max_tokens=1000), operations=ops))
    return cases


def oracle(source, cases):
    import numpy as np
    import torch
    from typing import List
    sys.path.insert(0, str(source / 'python'))
    from sglang.srt.speculative.cpp_ngram.ngram_corpus import NgramCorpus
    path = source / 'python/sglang/srt/speculative/ngram_worker.py'
    module = ast.parse(path.read_text())
    cls = next(n for n in module.body if isinstance(n, ast.ClassDef) and n.name == 'NGRAMWorker')
    methods = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in (
        '_efficient_concat_last_n', '_prepare_draft_tokens', '_update_ngram_corpus',
        'clear_cache_pool')]
    host = next(n for n in module.body if isinstance(n, ast.FunctionDef) and n.name == '_derive_tree_links')
    # Keep the actual post-verify cleanup statements, excluding the target GPU
    # execution. This covers the one-decode-late departed-ID retirement.
    forward = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'forward_batch_generation')
    verify = next(n for n in forward.body if isinstance(n, ast.If) and
                  ast.unparse(n.test) == 'batch.forward_mode.is_target_verify()')
    start = next(i for i, n in enumerate(verify.body) if isinstance(n, ast.Expr) and
                 ast.unparse(n.value) == 'self._update_ngram_corpus(batch)')
    end = next(i for i, n in enumerate(verify.body) if isinstance(n, ast.Assign) and
               ast.unparse(n.targets[0]) == 'self._prev_decode_rids')
    finish = ast.parse('def finish(self, batch):\n    pass\n').body[0]
    finish.body = copy.deepcopy(verify.body[start:end + 1])
    minimal = ast.ClassDef(name='HostWorker', bases=[], keywords=[],
        body=copy.deepcopy(methods) + [finish], decorator_list=[])
    program = ast.fix_missing_locations(ast.Module(body=[copy.deepcopy(host), minimal], type_ignores=[]))
    ns = dict(np=np, torch=torch, List=List)
    exec(compile(program, str(path), 'exec',
                 flags=__import__('__future__').annotations.compiler_flag), ns)

    class RecordingCorpus:
        def __init__(self, options):
            self.impl = NgramCorpus(**options)
        def __getattr__(self, name):
            return getattr(self.impl, name)
        def batch_get(self, ids, tails, lengths):
            self.tails, self.lengths = copy.deepcopy(tails), lengths[:]
            return self.impl.batch_get(ids, tails, lengths)

    outputs = []
    for case in cases:
        worker = ns['HostWorker']()
        worker.max_trie_depth = case['options']['max_trie_depth']
        worker.draft_token_num = width = case['options']['draft_token_num']
        worker.ngram_corpus = corpus = RecordingCorpus(case['options'])
        worker._prev_decode_rids = set()
        results, batch = [], None
        for op in case['operations']:
            result = None
            if op['op'] == 'prepare':
                reqs = [SimpleNamespace(rid=r['id'], origin_input_ids_unpadded=r['input'],
                    origin_input_ids=r.get('padded_input', r['input']), output_ids=r['output'],
                    inflight_steps=r['inflight']) for r in op['requests']]
                batch = SimpleNamespace(reqs=reqs, spec_info=SimpleNamespace(
                    accept_tokens=torch.tensor(op['previous_tokens'], dtype=torch.int32),
                    accept_lens=torch.tensor(op['previous_lengths'], dtype=torch.int32)))
                tokens, mask = worker._prepare_draft_tokens(batch)
                nxt, sibling = ns['_derive_tree_links'](mask, len(reqs), width)
                result = dict(tokens=tokens.tolist(), mask=mask.tolist(),
                    tails=corpus.tails, lengths=corpus.lengths,
                    next=nxt.flatten().tolist(), sibling=sibling.flatten().tolist())
            elif op['op'] == 'finish':
                worker.finish(batch)
            elif op['op'] == 'put':
                corpus.batch_put(op['tokens'])
            elif op['op'] == 'sync':
                corpus.synchronize()
            elif op['op'] == 'reset':
                worker.clear_cache_pool()
            elif op['op'] == 'load':
                loaded = corpus.load_external_corpus_named(op['id'], op['chunks'])
                corpus.commit_external_corpus_load(op['id'], loaded)
            results.append(result)
        corpus.synchronize()
        outputs.append(results)
    return outputs


def main():
    cases = scenarios()
    if sys.argv[1] == '--oracle':
        print(json.dumps(oracle(Path(sys.argv[2]), cases)))
        return 0
    native = []
    for case in cases:
        result = subprocess.run([sys.argv[1]], input=json.dumps(case), text=True,
            capture_output=True, check=True, timeout=30)
        actual = json.loads(result.stdout)
        width = case['options']['draft_token_num']
        for op, item in zip(case['operations'], actual):
            if op['op'] != 'prepare':
                assert item is None
                continue
            assert len(item['tokens']) == len(op['requests']) * width
            for i, row in enumerate(op['requests']):
                count = op['previous_lengths'][i] if row['inflight'] > 1 else 0
                pending = op['previous_tokens'][i * width:i * width + count]
                tokens = row['input'] + row['output'] + pending
                assert item['tails'][i] == tokens[-case['options']['max_trie_depth']:]
                assert item['lengths'][i] == len(tokens)
                assert item['tokens'][i * width] == tokens[-1]
        native.append(actual)
    if '--native-only' in sys.argv:
        print(f'NGRAM worker host lifecycle: {len(cases)} scenarios pass')
        return 0
    source = os.environ.get('QVAC_GRID_TEST_UPSTREAM_SOURCE')
    venv = os.environ.get('QVAC_GRID_TEST_UPSTREAM_VENV')
    python = str(Path(venv, 'bin/python')) if venv else sys.executable
    if not source or not (Path(source) / 'python/sglang/srt/speculative/ngram_worker.py').is_file() or not shutil.which(python):
        print('SKIP: set QVAC_GRID_TEST_UPSTREAM_SOURCE and QVAC_GRID_TEST_UPSTREAM_VENV')
        return 77
    result = subprocess.run([python, __file__, '--oracle', source], text=True,
        capture_output=True, timeout=240)
    if result.returncode:
        raise RuntimeError(result.stderr)
    expected = json.loads(result.stdout)
    assert len(expected) == len(native)
    for i, (actual, want) in enumerate(zip(native, expected)):
        assert len(actual) == len(want)
        for j, (a, b) in enumerate(zip(actual, want)):
            assert a == b, (i, j, cases[i]['operations'][j], a, b)
    print(f'NGRAM T worker differential: {len(cases)} scenarios, '
          f'{sum(len(c["operations"]) for c in cases)} operations exact')
    return 0


if __name__ == '__main__':
    sys.exit(main())
