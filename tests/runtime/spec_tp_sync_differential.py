"""Exact upstream site policy, including ordered subtraction and TP1 validation."""
import ast
from enum import IntEnum
import hashlib
import itertools
import json
import logging
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace


def main():
    source = os.environ.get('QVAC_GRID_TEST_UPSTREAM_SOURCE')
    path = Path(source or '') / 'python/sglang/srt/speculative/spec_tp_sync.py'
    if not source or not path.is_file():
        print('QVAC_GRID_TEST_SKIPPED: QVAC_GRID_TEST_UPSTREAM_SOURCE required')
        return 77
    raw = path.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == '5949ac15df1fbbabdf2807989ddf68c63b101a2cd74a825c49e240d0d19cf31e'
    logger = logging.getLogger('spec-sync-oracle')
    logger.addHandler(logging.NullHandler())
    logger.propagate = False
    scope = dict(IntEnum=IntEnum, logging=logging, __name__='spec-sync-oracle',
                 torch=SimpleNamespace(Tensor=object))
    nodes = [n for n in ast.parse(raw).body if not isinstance(n, (ast.Import, ast.ImportFrom))]
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), scope)
    atoms = ['all', 'none', 'off', 'init', 'rng'] + list(scope['_BY_SLUG']) + list(scope['_BY_NUMBER']) + list(scope['_RETIRED'])
    policies = ['', ', ,', '-', 'missing', '0', '18', '01', 'all,-missing', 'rng\t']
    policies += atoms + [s.upper().replace('-', '_') for s in atoms]
    policies += [f'{a},-{b},{a}' for a, b in itertools.product(atoms, repeat=2)]
    policies += [' ALL , - RNG , DFLASH_TARGET ', 'off,all', 'all,none', '-all,rng,-12']
    expected = []
    for policy in policies:
        try:
            sites = scope['parse_spec_tp_sync'](policy)
            scope['envs'] = SimpleNamespace(SGLANG_SPEC_TP_SYNC=SimpleNamespace(
                get=lambda: policy, is_set=lambda: True))
            single = scope['SpecTpSync'](SimpleNamespace(world_size=1, rank_in_group=0))
            assert not any(single.enabled(s) for s in scope['SpecTpSyncSite'])
            expected.append(dict(sites=sorted(int(s) for s in sites)))
        except ValueError:
            expected.append(dict(error=True))
    proc = subprocess.run([sys.argv[1]], input=''.join(json.dumps(p)+'\n' for p in policies),
                          capture_output=True, text=True, check=True, timeout=60)
    actual = [json.loads(line) for line in proc.stdout.splitlines()]
    assert len(actual) == len(expected), proc
    for policy, got, want in zip(policies, actual, expected):
        assert got == want, (policy, got, want)
    print(f'{len(policies)} exact T sync policy/TP1 cases')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
