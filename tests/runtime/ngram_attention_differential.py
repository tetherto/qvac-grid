"""NGRAM's unchanged upstream CSR method, including graph-padding mask semantics."""
import ast
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace


def scenarios():
    result = []
    for width in (1, 4, 12, 33, 129):
        for lengths in ([], [0], [7, 0, 19], [128, 3, 1, 0]):
            rows = [4, 1, 3, 2][:len(lengths)]
            table_width = max(lengths, default=0) + width + 1
            mask_size = sum(lengths) * width + width * width * len(rows)
            for padding in (False, True):
                result.append(dict(attention=True, width=width, lengths=lengths, rows=rows,
                    table_rows=5, table_width=table_width, table_int32=padding,
                    table=[(i * 97 + 13) % 99991 for i in range(5 * table_width)],
                    mask=[i % 7 > 2 for i in range(max(0, mask_size - (width * 2 if padding else 0)))]))
    return result


def oracle(source, cases):
    import torch
    path = source / 'python/sglang/srt/speculative/ngram_info.py'
    cls = next(n for n in ast.parse(path.read_text()).body
               if isinstance(n, ast.ClassDef) and n.name == 'NgramVerifyInput')
    cls.bases = []
    cls.body = [n for n in cls.body if isinstance(n, ast.FunctionDef)
                and n.name == 'generate_attn_arg_prefill']
    ns = dict(torch=torch, IdSpaceKind=SimpleNamespace(FULL='full'))
    exec(compile(ast.fix_missing_locations(ast.Module(body=[cls], type_ignores=[])),
                 str(path), 'exec', flags=__import__('__future__').annotations.compiler_flag), ns)
    outputs = []
    for case in cases:
        state = ns['NgramVerifyInput']()
        state.device = 'cpu'
        state.draft_token_num = case['width']
        state.custom_mask = torch.tensor(case['mask'], dtype=torch.bool)
        original = state.custom_mask
        table = torch.tensor(case['table'], dtype=torch.int32 if case['table_int32'] else torch.int64).reshape(
            case['table_rows'], case['table_width'])
        rows, lengths = (torch.tensor(case[k], dtype=torch.int64) for k in ('rows', 'lengths'))
        def pack_read_stream(plan, *, req_pool_indices, seq_lens, indptr, out, kind, kv_start_idx):
            assert plan == 'plan' and kind == 'full' and kv_start_idx is None
            for i, row in enumerate(req_pool_indices):
                out[indptr[i]:indptr[i + 1]] = table[row, :seq_lens[i]]
        args = state.generate_attn_arg_prefill(req_pool_indices=rows, paged_kernel_lens=lengths,
            paged_kernel_lens_sum=sum(case['lengths']), plan='plan',
            runner_ids=SimpleNamespace(pack_read_stream=pack_read_stream))
        assert state.custom_mask is original and torch.equal(state.qo_indptr, args[2])
        outputs.append({k:v.flatten().tolist() for k, v in zip(
            ('kv_indices', 'kv_indptr', 'qo_indptr', 'custom_mask'), args)})
    return outputs


def main():
    cases = scenarios()
    if sys.argv[1] == '--oracle':
        print(json.dumps(oracle(Path(sys.argv[2]), cases)))
        return 0
    actual = []
    for case in cases:
        run = subprocess.run([sys.argv[1]], input=json.dumps(case), text=True,
                             capture_output=True, timeout=30)
        if run.returncode:
            raise RuntimeError(f"native CSR case {len(actual)}: {run.stderr}")
        actual.append(json.loads(run.stdout))
    if '--native-only' in sys.argv:
        for c, a in zip(cases, actual):
            width, stride = c['width'], c['table_width']
            assert a['qo_indptr'] == list(range(0, (len(c['rows']) + 1) * width, width))
            counts = [n + width for n in c['lengths']]
            assert a['kv_indptr'] == [sum(counts[:i]) for i in range(len(counts) + 1)]
            assert a['kv_indices'] == [v for row, n in zip(c['rows'], counts)
                                      for v in c['table'][row * stride:row * stride + n]]
            mask_size = sum(counts) * width
            assert a['custom_mask'] == c['mask'] + [1] * (mask_size - len(c['mask']))
        print(f'NGRAM CSR lifecycle: {len(cases)} scenarios pass')
        return 0
    source = os.environ.get('QVAC_GRID_TEST_UPSTREAM_SOURCE')
    venv = os.environ.get('QVAC_GRID_TEST_UPSTREAM_VENV')
    python = str(Path(venv, 'bin/python')) if venv else sys.executable
    if not source or not (Path(source) / 'python/sglang/srt/speculative/ngram_info.py').is_file() or not shutil.which(python):
        print('SKIP: upstream source and venv required')
        return 77
    run = subprocess.run([python, __file__, '--oracle', source], capture_output=True,
                         text=True, check=True, timeout=120)
    expected = json.loads(run.stdout)
    for i, (a, e) in enumerate(zip(actual, expected)):
        assert a == e, (i, a, e)
    print(f'NGRAM T CSR differential: {len(cases)} scenarios exact')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
