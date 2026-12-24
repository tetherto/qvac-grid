#!/usr/bin/env python3
"""Add one GPU's recorded FlashInfer autotune choices to a package.

A package's tuning.json holds one autotune table per GPU under "tables", each
stamped with the "_metadata" of the FlashInfer cache it came from
(kernels/BUILD.md, "Per-GPU autotune tables"). This builds the table for the GPU
named in --flashinfer's stamp and inserts it, replacing an earlier table for
that GPU. With --output the package is cloned (hard links) and the input is left
unchanged, preserving its evidence; without it, the package is updated in place.

Without --flashinfer, a package's legacy single table is only converted to a
"tables" entry stamped with --legacy-gpu, the GPU it was recorded on.

With --add-moe-formats, the table for the cache's GPU is kept and only gains
the cache's TRT-LLM MoE rows it has no row for: a checkpoint with other expert
formats, recorded in its own reference run, or further buckets and shapes of a
format the table holds.

An unstamped table that holds only Triton launch parameters is valid on every
GPU of the target. Without --legacy-gpu its rows stay at the root, beside
"tables", and keep applying on GPUs without a table of their own. A package that
selects no FlashInfer runner yet declares one per operation with --runner.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
sys.path.insert(0,str(Path(__file__).parents[1]/'upstream_reference'))
sys.path.insert(0,str(Path(__file__).parent))
from package_layout import take_shared_kernels
from normalize_autotune import (flashinfer_metadata, flashinfer_rows, flashinfer_source,
                                flashinfer_moe_rows, trtllm_moe_rows, triton_rows)

TABLE_KEYS = ('_metadata', '_source', 'flashinfer', 'flashinfer_trtllm_moe',
              'flashinfer_moe', 'triton')
DEFAULT_LOCK = Path(__file__).parents[2] / 'docker' / 'requirements-build.lock'


def numerical_key(values):
    result=[]
    for value in values:
        if type(value)!=int:break
        result.append(value)
    return tuple(result)


def package_flashinfer_rows(original, observed, declared=None):
    """Select the package's runners from a cache shared by several backends.

    The cache holds a winner separately for every runner. The package declares
    its selected runners for each operation, and its tactic table cannot
    substitute another backend's configuration. An operation may select
    several runners when upstream tunes them against each other per shape
    (CuteDSLMxfp8GemmRunner and CuteDSLMxfp8WarpSplitKRunner); each shape
    still keeps one winner. `declared` ({op: runner}) selects runners for
    operations the package has no rows for yet; their tactics may take either
    representation AutotuneTable replays.
    """
    selected = {}
    for row in original:
        selected.setdefault(row['op'], set()).add(row['runner'])
    for op, runner in (declared or {}).items():
        if runner not in selected.setdefault(op, {runner}):
            raise ValueError(f'--runner {op}={runner} contradicts the package runners '
                             + ', '.join(sorted(selected[op])))
    if not selected:
        raise ValueError('package does not declare FlashInfer runners')
    rows = [row for row in observed if row['runner'] in selected.get(row['op'], ())]
    for row in rows:
        expected = {type(r['tactic']) for r in original
                    if r['op'] == row['op'] and r['runner'] == row['runner']}
        if not expected:
            expected = {int, list}
        if type(row['tactic']) not in expected:
            raise ValueError('selected package runner requires a different tactic ABI')
    missing = set(selected) - {row['op'] for row in rows}
    if missing:
        raise ValueError('cache lacks selected package runners: ' + ', '.join(sorted(missing)))
    keys = [(row['op'], row['m_bucket'], row['n'], row['k']) for row in rows]
    if len(set(keys)) != len(keys):
        raise ValueError('selected cache entries have ambiguous package tactic keys')
    return rows


def pinned_version(lock, package):
    """The version `package` is pinned to in a hash-locked requirements file."""
    found = re.search(r'^' + re.escape(package) + r'==(\S+)', lock, re.MULTILINE)
    if not found:
        raise ValueError(f'{package} is not pinned in the build lock')
    return found.group(1)


def package_tables(tuning, legacy_gpu=None):
    """Split tuning.json into its device-independent keys and its tables.

    A legacy single table is converted; it must have been recorded on
    `legacy_gpu` unless it is already stamped.
    """
    tuning = dict(tuning)
    if 'tables' in tuning:
        tables = list(tuning.pop('tables'))
    else:
        table = {key: tuning.pop(key) for key in TABLE_KEYS if key in tuning}
        if '_metadata' not in table and not legacy_gpu and not any(
                table.get(key) for key in TABLE_KEYS if key != 'triton'):
            # Triton launch parameters only: shared by every GPU of the target.
            if table.get('triton'):
                tuning['triton'] = table['triton']
            return tuning, []
        if '_metadata' not in table:
            if not legacy_gpu:
                raise ValueError('the package table has no _metadata stamp; pass the GPU it '
                                 'was recorded on (--legacy-gpu)')
            table = {'_metadata': {'gpu': legacy_gpu}, **table}
        tables = [table]
    for table in tables:
        if not table.get('_metadata', {}).get('gpu'):
            raise ValueError('package autotune table without a GPU stamp')
    return tuning, tables


DEFAULT_MOE_OP = 'flashinfer::trtllm_fp4_block_scale_moe'
# The stamp fields AutotuneTable admits a device by.
STAMP_FIELDS = ('gpu', 'cuda_version', 'cublas_version', 'flashinfer_version')


def moe_formats(row):
    """The runner's activation and weight formats, or None for a row without extras."""
    return tuple(row['extras'][5:7]) if 'extras' in row else None


def moe_key(row):
    """AutotuneTable's key of a TRT-LLM MoE row: operation, expert shape, the
    runner's formats, output width and bucket. Upstream's cache key also has
    the routing inputs, so a shape tuned both from router logits and from
    precomputed top-k ids has two winners here."""
    return (row.get('op', DEFAULT_MOE_OP), row.get('hidden_size'), row.get('intermediate_size'),
            row.get('num_experts'), row.get('num_local_experts'), row.get('top_k'),
            moe_formats(row), row.get('output_width', row.get('hidden_size')),
            row.get('m_bucket'))


def add_moe_formats(tuning, metadata, source, observed_moe, flashinfer_version):
    """Return (tuning.json, table) with the cache's MoE rows its GPU's table has no row for.

    A row is new when the table has none with its key (moe_key): another
    format, or another bucket or shape of a format the table holds. Every
    row the table holds stays, also when the cache tuned its key again, so the
    lookups it already answers and the references bound to its _source do
    not change. The cache's SHA-256 and the formats of the added rows are
    appended to _source['added_moe']. The cache must carry the table's values
    of the stamp fields a device is admitted by.
    """
    if metadata.get('flashinfer_version') != flashinfer_version:
        raise ValueError(f"cache was tuned with FlashInfer {metadata.get('flashinfer_version')} "
                         f"but the package compiles FlashInfer {flashinfer_version}")
    rest, tables = package_tables(tuning)
    previous = [table for table in tables if table['_metadata']['gpu'] == metadata['gpu']]
    if not previous:
        raise ValueError('the package has no table for this GPU to add MoE formats to')
    table = previous[0]
    differing = [k for k in STAMP_FIELDS if table['_metadata'].get(k) != metadata.get(k)]
    if differing:
        raise ValueError('cache was recorded in another environment than the table '
                         f"(_metadata differs in {', '.join(differing)})")
    existing = table.get('flashinfer_trtllm_moe', [])
    if any(moe_formats(row) is None for row in existing):
        raise ValueError('the table has MoE rows without recorded formats')
    operations = {row.get('op', DEFAULT_MOE_OP) for row in existing}
    held = {moe_key(row) for row in existing}
    added = [row for row in observed_moe
             if row.get('op', DEFAULT_MOE_OP) in operations and moe_key(row) not in held]
    if not added:
        raise ValueError('the cache holds no MoE rows the table has no row for')
    keys = [moe_key(row) for row in added]
    if len(set(keys)) != len(keys):
        raise ValueError('selected cache entries have ambiguous package MoE tactic keys')
    formats = sorted({moe_formats(row) for row in added})
    table_source = dict(table.get('_source', {}))
    table_source['added_moe'] = [*table_source.get('added_moe', []),
                                 dict(source, formats=[list(f) for f in formats])]
    new_table = dict(table, _source=table_source, flashinfer_trtllm_moe=[*existing, *added])
    return {**rest, 'tables': [new_table if t is table else t for t in tables]}, new_table


def add_device_table(tuning, metadata, source, observed, triton, flashinfer_version,
                     legacy_gpu=None, observed_moe=(), observed_full_moe=(), runners=None,
                     allow_missing_moe=False):
    """Return (tuning.json with the table for metadata['gpu'], that table).

    FlashInfer rows use the runners the package already selects, or else
    `runners` ({op: runner}). Triton results the run did not observe are
    carried over from the GPU's previous table, or else from the package's
    first table: they are explicit launch parameters, so they mean the same
    kernel on another GPU. Root (shared) Triton rows are not copied; an
    observed result that contradicts one is rejected. A MoE operation the
    cache lacks is an error unless `allow_missing_moe`: then it runs the
    default tactic.
    """
    if metadata.get('flashinfer_version') != flashinfer_version:
        raise ValueError(f"cache was tuned with FlashInfer {metadata.get('flashinfer_version')} "
                         f"but the package compiles FlashInfer {flashinfer_version}")
    rest, tables = package_tables(tuning, legacy_gpu)
    gpu = metadata['gpu']
    previous = [table for table in tables if table['_metadata']['gpu'] == gpu]
    base = previous[0] if previous else tables[0] if tables else {}
    shared = {(r['kernel'], numerical_key(r['key'])): r['config'] for r in rest.get('triton', [])}
    rows = {(r['kernel'], numerical_key(r['key'])): r for r in base.get('triton', [])}
    replacements = {}
    for row in triton:
        key = (row['kernel'], numerical_key(row['key'])); row = dict(row, key=list(key[1]))
        if key in replacements and replacements[key] != row:
            raise ValueError('conflicting observed Triton choices')
        if key in shared:
            if shared[key] != row['config']:
                raise ValueError(f'observed Triton choice for {key} contradicts the shared row')
            continue
        replacements[key] = row
    rows.update(replacements)
    original = [row for t in tables for row in t.get('flashinfer', [])]
    moe_ops = {r.get('op') for r in [*observed_moe, *observed_full_moe]}
    gemm_runners = {op: runner for op, runner in (runners or {}).items() if op not in moe_ops}
    table = {'_metadata': metadata, '_source': source,
             'flashinfer': package_flashinfer_rows(original, observed, gemm_runners)
                           if original or gemm_runners else [],
             'triton': [rows[key] for key in sorted(rows)]}
    for name, observed_rows in [('flashinfer_trtllm_moe', observed_moe),
                                ('flashinfer_moe', observed_full_moe)]:
        required = {r.get('op', 'flashinfer::trtllm_fp4_block_scale_moe')
                    for t in tables for r in t.get(name, [])}
        # --runner may also select a MoE operation the package has no rows for.
        required |= {r.get('op', 'flashinfer::trtllm_fp4_block_scale_moe') for r in observed_rows
                     if r.get('op') in (runners or {})}
        if required:
            rows = [r for r in observed_rows if r.get('op',
                    'flashinfer::trtllm_fp4_block_scale_moe') in required]
            missing = required - {r.get('op', 'flashinfer::trtllm_fp4_block_scale_moe') for r in rows}
            if missing:
                message = 'cache lacks selected package MoE operations: ' + ', '.join(sorted(missing))
                if not allow_missing_moe:
                    raise ValueError(message)
                print(f'warning: {message} (default tactic at run time)', file=sys.stderr)
            if name == 'flashinfer_trtllm_moe':
                keys = [moe_key(r) for r in rows]
                if len(set(keys)) != len(keys):
                    raise ValueError('selected cache entries have ambiguous package MoE tactic keys')
            # Never retain another GPU's plan indices for unobserved ops.
            table[name] = rows
    tables = sorted([t for t in tables if t['_metadata']['gpu'] != gpu] + [table],
                    key=lambda t: t['_metadata']['gpu'])
    return {**rest, 'tables': tables}, table


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--package',type=Path,required=True)
    p.add_argument('--output',type=Path,help='clone into this directory (default: in place)')
    p.add_argument('--flashinfer',type=Path,
                   help="upstream's FlashInfer autotune cache (rank_tp0_pp0_dp0.json)")
    p.add_argument('--triton',type=Path,nargs='*',default=[])
    p.add_argument('--legacy-gpu',
                   help='GPU name an unstamped package table was recorded on, when converting it')
    p.add_argument('--runner',action='append',default=[],metavar='OP=RUNNER',
                   help='FlashInfer runner for an operation the package has no rows for yet')
    p.add_argument('--lock',type=Path,default=DEFAULT_LOCK,help='build requirements lock')
    p.add_argument('--allow-missing-moe-tactics',action='store_true',
                   help='import a cache without some MoE operation the package selects; it runs the default tactic')
    p.add_argument('--add-moe-formats',action='store_true',
                   help="keep the GPU's table and add only the cache's TRT-LLM MoE rows it has no row for")
    a=p.parse_args()
    if any('=' not in r for r in a.runner):p.error('--runner takes OP=RUNNER')
    runners=dict(r.split('=',1) for r in a.runner)
    tuning=json.loads((a.package/'tuning.json').read_text())
    if a.add_moe_formats:
        if not a.flashinfer or a.triton or runners or a.legacy_gpu or a.allow_missing_moe_tactics:
            p.error('--add-moe-formats takes only --package, --flashinfer, --output and --lock')
        observed=[]
        tuning,table=add_moe_formats(
            tuning,flashinfer_metadata(a.flashinfer),flashinfer_source(a.flashinfer),
            trtllm_moe_rows(a.flashinfer),pinned_version(a.lock.read_text(),'flashinfer-python'))
    elif a.flashinfer:
        observed=flashinfer_rows(a.flashinfer)
        tuning,table=add_device_table(
            tuning,flashinfer_metadata(a.flashinfer),flashinfer_source(a.flashinfer),observed,
            triton_rows(a.triton),pinned_version(a.lock.read_text(),'flashinfer-python'),
            a.legacy_gpu, trtllm_moe_rows(a.flashinfer), flashinfer_moe_rows(a.flashinfer),
            runners, a.allow_missing_moe_tactics)
    else:
        if not a.legacy_gpu or a.triton or runners:
            p.error('without --flashinfer, pass only --legacy-gpu')
        rest,tables=package_tables(tuning,a.legacy_gpu);tuning={**rest,'tables':tables}
        table,observed=tables[0],[]
    manifest=json.loads((a.package/'manifest.json').read_text())
    inputs=[dict(path=str(p.resolve()),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
            for p in [a.package/'manifest.json',*([a.flashinfer] if a.flashinfer else []),*a.triton]]
    output=a.output or a.package
    if a.output:
        shutil.copytree(a.package,output,copy_function=os.link,
                        ignore=shutil.ignore_patterns('autotune-provenance.json'))
        # The clone can live outside the target directory, so it carries its
        # own links to the kernels shared with the target's other packages.
        for file,path in take_shared_kernels(a.package,manifest.get('kernels',[])).items():
            os.link(path,output/file)
    path=output/'tuning.json';path.unlink();path.write_text(json.dumps(tuning,indent=1)+'\n')
    for row in manifest['data_files']:
        if row['file']=='tuning.json':row.update(sha256=hashlib.sha256(path.read_bytes()).hexdigest(),bytes=path.stat().st_size)
    path=output/'manifest.json';path.unlink();path.write_text(json.dumps(manifest,indent=2)+'\n')
    provenance=dict(inputs=inputs,gpu=table['_metadata']['gpu'],
                    output_manifest_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    flashinfer_package_runners=sorted({row['runner'] for row in table.get('flashinfer', [])}),
                    flashinfer_unused_cache_runners=sorted({row['runner'] for row in observed}
                        - {row['runner'] for row in table.get('flashinfer', [])}))
    if a.output:
        with (output/'autotune-provenance.json').open('x') as f:json.dump(provenance,f,indent=2)
    print(json.dumps(provenance))
if __name__=='__main__':main()
