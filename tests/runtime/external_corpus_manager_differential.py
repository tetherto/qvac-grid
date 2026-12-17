"""Async corpus manager against SGLang's unchanged one, backed by the real trie/SAM."""
import ast
import dataclasses
import hashlib
import json
import logging
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import threading
from typing import Callable, Optional, Tuple

ROOT = Path(__file__).resolve().parents[2]


def add(name, chunks, **extra):
    return dict(op='add', id=name, chunks=chunks, **extra)


def scenarios():
    cases = []
    for mode in ('BFS', 'PROB'):
        for seed in range(8):
            rng = random.Random(seed)
            chunks = [[1, 2, 3, rng.randrange(10, 20), 4], [-2147483648, 5, 6]]
            ops = [dict(op='poll'), dict(op='list'), add('first', chunks),
                dict(op='poll'), dict(op='list'), dict(op='budget'),
                add('busy', [[7, 8, 9]]), dict(op='finish_without_poll'),
                # Publication to the SAM precedes scheduler bookkeeping. Even
                # a finished-but-unpolled load rejects a second admission.
                dict(op='list'), dict(op='budget'), add('busy', []),
                dict(op='finish'), dict(op='finish'), dict(op='budget'),
                dict(op='get', tail=[1, 2, 3]), dict(op='reset'),
                dict(op='list'), dict(op='get', tail=[1, 2, 3]),
                add('first', [[99]]), dict(op='finish'), dict(op='budget'),
                add('failed', [[101, 102], [103]], fault='chunk'),
                dict(op='finish'), dict(op='list'), dict(op='budget'),
                add('failed', [[201]], fault='load'), dict(op='finish'),
                dict(op='list'), dict(op='budget'),
                dict(op='remove', id='first'), dict(op='list'), dict(op='budget'),
                add('first', [[2, 3, 9]]), dict(op='finish'),
                dict(op='get', tail=[2, 3]), dict(op='list'),
                dict(op='remove', id='remove-error'),
                add('list-fault', [], fault='list'), dict(op='list'),
                dict(op='finish'), dict(op='list'),
                add('recover', [[8, 9, 10]]), dict(op='finish'), dict(op='list')]
            cases.append(dict(mode=mode, budget=32, operations=ops))
        # Budget overflow after staging a chunk must roll back and allow reuse
        # of the same id. Removal during a pending load follows the reference
        # policy.
        for budget in (1, 5):
            cases.append(dict(mode=mode, budget=budget, operations=[
                add('overflow', [[1], list(range(2, 9))]), dict(op='finish'),
                dict(op='list'), dict(op='budget'),
                add('overflow', [[3]]), dict(op='finish'), dict(op='budget'),
                add('replacement', [[6]]), dict(op='remove', id='overflow'),
                dict(op='finish'), dict(op='budget'), dict(op='list')]))
    return cases


def oracle(source, cases):
    # Hash the corpus before importing/AST execution. AST strips only imports
    # so the reference manager runs against the real reference corpus,
    # without initializing unrelated serving/model infrastructure.
    path = source / 'python/sglang/srt/speculative/external_corpus_manager.py'
    corpus_spec = json.loads((ROOT / 'kernels/specs/ngram_corpus_sources.json').read_text())
    for name, digest in corpus_spec['sha256'].items():
        assert hashlib.sha256((source / corpus_spec['source_dir'] / name).read_bytes()).hexdigest() == digest
    for name, digest in corpus_spec['python_sha256'].items():
        assert hashlib.sha256((source / name).read_bytes()).hexdigest() == digest
    sys.path.insert(0, str(source / 'python'))
    from sglang.srt.speculative.cpp_ngram.ngram_corpus import NgramCorpus

    @dataclasses.dataclass
    class AddExternalCorpusReqInput:
        corpus_id: str
        token_chunks: list
        request_id: str

    @dataclasses.dataclass
    class AddExternalCorpusReqOutput:
        success: bool
        corpus_id: str = ''
        message: str = ''
        loaded_token_count: int = 0

    @dataclasses.dataclass
    class RemoveExternalCorpusReqInput:
        corpus_id: str

    @dataclasses.dataclass
    class RemoveExternalCorpusReqOutput:
        success: bool
        message: str = ''

    @dataclasses.dataclass
    class ListExternalCorporaReqInput:
        pass

    @dataclasses.dataclass
    class ListExternalCorporaReqOutput:
        success: bool
        corpus_token_counts: dict = dataclasses.field(default_factory=dict)
        message: str = ''

    ns = dict(locals(), threading=threading, logging=logging, Callable=Callable, Optional=Optional, Tuple=Tuple)
    module = ast.parse(path.read_text())
    module.body = [n for n in module.body if not isinstance(n, (ast.Import, ast.ImportFrom))]
    exec(compile(ast.fix_missing_locations(module), str(path), 'exec'), ns)
    outputs = []
    for case in cases:
        corpus = NgramCorpus(capacity=4096, max_trie_depth=8,
            draft_token_num=4, external_corpus_max_tokens=case['budget'], match_type=case['mode'])
        gate, finished = threading.Event(), threading.Event()
        fault = ''
        events, replies, results = [], [], []
        scheduler_thread = threading.get_ident()

        class Worker:
            def add_external_corpus(self, name, chunks):
                assert threading.get_ident() != scheduler_thread
                assert gate.wait(10)
                try:
                    if fault == 'load':
                        raise RuntimeError('injected load failure')

                    def source_chunks():
                        for i, chunk in enumerate(chunks):
                            if fault == 'chunk' and i == 1:
                                raise RuntimeError('injected chunk failure')
                            yield chunk
                    return corpus.load_external_corpus_named(name, source_chunks())
                finally:
                    finished.set()

            def commit_corpus_load(self, name, count):
                assert threading.get_ident() == scheduler_thread
                events.append('commit:' + name)
                corpus.commit_external_corpus_load(name, count)

            def remove_external_corpus(self, name):
                assert threading.get_ident() == scheduler_thread
                if name == 'remove-error':
                    raise RuntimeError('injected remove failure')
                corpus.remove_external_corpus(name)

            def list_external_corpora(self):
                assert threading.get_ident() == scheduler_thread
                if fault == 'list':
                    raise RuntimeError('injected list failure')
                return corpus.list_external_corpora()

        def send(result, req):
            assert threading.get_ident() == scheduler_thread
            events.append('send:' + req.request_id)
            replies.append(dict(dataclasses.asdict(result), request_id=req.request_id))

        manager = ns['ExternalCorpusManager'](Worker(), send)

        def finish():
            gate.set()
            if manager._pending_load is not None:
                manager._pending_load[1].join(10)
                assert not manager._pending_load[1].is_alive()
            manager.check_pending_load()

        request_index = 0
        for op in case['operations']:
            value = None
            kind = op['op']
            if kind == 'add':
                if manager._pending_load is None:
                    gate.clear()
                    finished.clear()
                    fault = op.get('fault', '')
                req = AddExternalCorpusReqInput(op['id'], op['chunks'], f'request-{request_index}')
                request_index += 1
                response = manager.add(req)
                if response is not None:
                    value = dict(dataclasses.asdict(response), request_id=req.request_id)
            elif kind == 'poll':
                manager.check_pending_load()
            elif kind == 'finish':
                finish()
            elif kind == 'finish_without_poll':
                gate.set()
                assert finished.wait(10)
            elif kind == 'list':
                value = dataclasses.asdict(manager.list(ListExternalCorporaReqInput()))
            elif kind == 'remove':
                value = dataclasses.asdict(manager.remove(RemoveExternalCorpusReqInput(op['id'])))
            elif kind == 'budget':
                value = corpus.remaining_token_budget
            elif kind == 'reset':
                corpus.synchronize()
                corpus.reset()
            elif kind == 'get':
                tokens, mask = corpus.batch_get(['query'], [op['tail']], [len(op['tail'])])
                value = dict(tokens=tokens.tolist(), mask=mask.tolist())
            else:
                raise ValueError(kind)
            results.append(json.loads(json.dumps(dict(value=value,
                pending=manager._pending_load is not None, replies=replies, events=events))))
        finish()
        corpus.synchronize()
        outputs.append(results)
    return outputs


def main():
    cases = scenarios()
    if sys.argv[1] == '--oracle':
        print(json.dumps(oracle(Path(sys.argv[2]), cases)))
        return 0
    if '--native-only' not in sys.argv:
        source = os.environ.get('QVAC_GRID_TEST_UPSTREAM_SOURCE')
        venv = os.environ.get('QVAC_GRID_TEST_UPSTREAM_VENV')
        python = str(Path(venv, 'bin/python')) if venv else sys.executable
        if not source or not (Path(source) / 'python/sglang/srt/speculative/external_corpus_manager.py').is_file() or not shutil.which(python):
            print('SKIP: set QVAC_GRID_TEST_UPSTREAM_SOURCE and QVAC_GRID_TEST_UPSTREAM_VENV')
            return 77
    native = [json.loads(subprocess.run([sys.argv[1]], input=json.dumps(case),
        text=True, capture_output=True, check=True, timeout=30).stdout) for case in cases]
    for case, results in zip(cases[:8], native[:8]):
        assert not results[-1]['pending']
        assert results[2]['pending'] and results[2]['value'] is None
        assert not results[6]['value']['success'] and not results[10]['value']['success']
        assert results[9]['value'] == 32  # finished worker has not committed budget
        assert results[13]['value'] == 24
        assert results[-1]['value']['corpus_token_counts'] == {'first': 3, 'recover': 3}
        events = results[-1]['events']
        assert events[:2] == ['commit:first', 'send:request-0']
        assert len([s for s in events if s.startswith('commit:')]) == 3
        assert len([s for s in events if s.startswith('send:')]) == 7
        assert not results[22]['replies'][-1]['success']  # partial staging failure
        assert not results[38]['value']['success']       # list failure
        assert not results[40]['replies'][-1]['success'] # empty corpus load
    if '--native-only' in sys.argv:
        print(f'External corpus manager: {len(cases)} asynchronous real-corpus lifecycles pass')
        return 0
    result = subprocess.run([python, __file__, '--oracle', source],
        text=True, capture_output=True, timeout=240)
    if result.returncode:
        raise RuntimeError(result.stderr)
    expected = json.loads(result.stdout)
    assert len(expected) == len(native)
    for i, (actual, want) in enumerate(zip(native, expected)):
        assert len(actual) == len(want)
        for j, (a, b) in enumerate(zip(actual, want)):
            assert a == b, (i, j, cases[i]['operations'][j], a, b)
    print(f'External corpus manager T differential: {len(cases)} lifecycles / '
          f'{sum(len(c["operations"]) for c in cases)} operations exact')
    return 0


if __name__ == '__main__':
    sys.exit(main())
