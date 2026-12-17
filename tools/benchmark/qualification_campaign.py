#!/usr/bin/env python3
"""Immutable qualification matrix and append-only evidence ledger.

This tool never treats pending, failed, incomplete, or statistically ambiguous
cells as passes. It does not launch or alter a serving scheduler.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
import random
import statistics
import time

SIZES = (1, 2, 4, 8, 16, 32, 64)
PROFILES = ((128, 32), (1024, 256), (8192, 256), (32768, 512))
ENGINES = ('pinned-matched', 'native', 'latest-matched', 'pinned-default', 'latest-default')
CACHES = ('miss', 'repeated', 'shared-prefix')


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':')).encode()


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def matrix():
    for round_id in range(3):
        order = ENGINES[round_id:] + ENGINES[:round_id]
        for tp, engine in itertools.product((1, 2), order):
            for suite, size, profile, cache in itertools.product(
                    ('fixed', 'http-batch', 'http-trace'), SIZES, PROFILES, CACHES):
                cell = dict(round=round_id, tp=tp, engine=engine, suite=suite,
                            size=size, input_tokens=profile[0], output_tokens=profile[1], cache=cache)
                yield dict(id=digest(cell)[:24], **cell)


def initialize(root, configuration, diagnostic_cells=None):
    # Pins and file hashes are required even before the first measurement.
    for field in ('native_revision', 'pinned_revision', 'latest_revision',
                  'checkpoint_revision', 'corpus_sha256', 'resolved_settings',
                  'images', 'dependency_inventory_sha256'):
        if not configuration.get(field):
            raise ValueError(f'missing campaign provenance: {field}')
    for field in ('pinned_revision', 'latest_revision', 'checkpoint_revision'):
        if len(configuration[field]) != 40:
            raise ValueError(f'{field} must be a full revision')
    cells=list(matrix())
    if diagnostic_cells is not None:
        ids=set(diagnostic_cells)
        if not ids or not ids<={cell['id'] for cell in cells}:raise ValueError('invalid diagnostic subset')
        cells=[cell for cell in cells if cell['id'] in ids]
    plan = dict(schema=1, configuration=configuration, warmups=5,
                fixed_repetitions=30, http_completions=1000, rounds=3,
                cells=cells,diagnostic_only=diagnostic_cells is not None)
    plan['sha256'] = digest(plan)
    root.mkdir(parents=True, exist_ok=True)
    path = root / 'plan.json'
    with path.open('x') as f:
        json.dump(plan, f, indent=2)
    (root / 'evidence').mkdir()
    return plan


def read_plan(root):
    plan = json.loads((root / 'plan.json').read_text())
    recorded = plan.pop('sha256')
    if digest(plan) != recorded:
        raise ValueError('campaign plan was modified')
    plan['sha256'] = recorded
    return plan


def validate_evidence(cell, result):
    if result.get('status') != 'completed':
        return ['cell did not complete']
    errors = list(result.get('errors',[]))
    if result.get('diagnostic_only'):errors.append('diagnostic campaign cannot qualify performance')
    for field in ('command', 'revisions', 'resolved_settings', 'raw_files',
                  'cold_start', 'optimization_evidence', 'correctness', 'memory_observation'):
        if not result.get(field): errors.append(f'missing {field}')
    verdict = result.get('correctness', {})
    for field in ('greedy_tokens', 'logprobs', 'sampling_distribution'):
        if verdict.get(field) != 'pass': errors.append(f'correctness {field} unqualified')
    if result.get('warmups', 0) < 5: errors.append('fewer than five warmups')
    observations = result.get('optimization_evidence', {})
    if result.get('compilation_observation', {}).get('status') != 'pass':
        errors.append('compiler outputs during measurement are unqualified')
    if observations.get('decode_replays', 0) <= 0: errors.append('no decode graph replay evidence')
    if observations.get('prefill_replays', 0) <= 0: errors.append('no prefill graph replay evidence')
    if cell['cache'] != 'miss':
        field='resident_prefix_tokens' if cell['suite']=='fixed' else 'cache_hit_tokens'
        if observations.get(field,0)<=0:errors.append('no '+field+' evidence')
    if cell['tp'] > 1 and observations.get('optimized_collectives', 0) <= 0:
        errors.append('no optimized collective evidence')
    if not observations.get('autotune_valid'): errors.append('autotuning not validated')
    if cell['engine']!='native' and result.get('autotune_coverage',{}).get('status')!='pass':
        errors.append('FlashInfer model-shape tuning coverage unqualified')
    if cell['suite'] == 'fixed':
        if result.get('repetitions', 0) < 30: errors.append('fewer than 30 repetitions')
        if verdict.get('shape')!='pass':errors.append('fixed computational shape unqualified')
        shape = result.get('execution_shape', {})
        for key in ('token_ids_sha256', 'real_batch', 'padded_batch', 'sequence_lengths',
                    'kv_layout_sha256', 'prefill_chunks'):
            if key not in shape: errors.append(f'missing execution shape {key}')
    else:
        if result.get('completed_requests', 0) < 1000: errors.append('fewer than 1000 HTTP completions')
        if result.get('failed_requests', 0): errors.append('HTTP requests failed')
        for key in ('arrival_trace_sha256', 'actual_batch_histogram', 'queue_seconds', 'cache_hits'):
            if key not in result: errors.append(f'missing HTTP evidence {key}')
    for key in ('prefill_forward_tokens_per_second', 'decode_forward_tokens_per_second',
                'ttft', 'itl', 'e2e', 'peak_gpu_bytes_per_rank'):
        if not result.get('metrics', {}).get(key): errors.append(f'missing metric {key}')
    metrics = result.get('metrics', {})
    for key in ('ttft', 'itl', 'e2e'):
        quantiles = metrics.get(key, {})
        if not isinstance(quantiles, dict) or any(p not in quantiles for p in ('p50', 'p90', 'p95', 'p99')):
            errors.append(f'incomplete percentiles for {key}')
    memory = metrics.get('peak_gpu_bytes_per_rank')
    if not isinstance(memory, list) or len(memory) != cell['tp']:
        errors.append('peak memory must include every TP rank')
    try:
        if any(not math.isfinite(v) or v <= 0 for v in metric_leaves(metrics).values()):
            errors.append('non-positive or non-finite metric')
    except ValueError as error:
        errors.append(str(error))
    return errors


def record(root, cell_id, evidence):
    plan = read_plan(root)
    cell = next((c for c in plan['cells'] if c['id'] == cell_id), None)
    if cell is None: raise ValueError('cell does not belong to the frozen matrix')
    if plan.get('diagnostic_only'):evidence=dict(evidence,diagnostic_only=True)
    errors = validate_evidence(cell, evidence)
    record = dict(cell=cell, campaign_sha256=plan['sha256'], recorded_at=time.time(),
                  evidence=evidence, qualification_errors=errors)
    # O_EXCL means resumption cannot replace an unfavorable or failed cell.
    with (root / 'evidence' / f'{cell_id}.json').open('x') as f:
        json.dump(record, f, indent=2)
    return record


def bootstrap_ratio(native, upstream, higher_is_better, seed=1234, draws=10000):
    """Paired independent-round aggregates; uncertainty is across restarts.

    Do not pool thousands of correlated requests and pretend they represent
    thousands of independent server restarts.
    """
    if len(native) < 3 or len(native) != len(upstream):
        raise ValueError('need at least three matched independent rounds')
    if any(not math.isfinite(x) or x <= 0 for x in native + upstream):
        raise ValueError('non-positive or non-finite metric')
    ratios = [n / u for n, u in zip(native, upstream)]
    rng = random.Random(seed)
    distribution = sorted(statistics.mean(rng.choices(ratios, k=len(ratios))) for _ in range(draws))
    low, high = distribution[int(.025 * draws)], distribution[min(draws - 1, int(.975 * draws))]
    verdict = ('pass' if low >= 1 else 'regression' if high < 1 else 'inconclusive') if higher_is_better else (
        'pass' if high <= 1 else 'regression' if low > 1 else 'inconclusive')
    return dict(native_to_upstream=statistics.mean(ratios), ci95=[low, high], verdict=verdict)


def status(root):
    plan = read_plan(root)
    states = dict(pending=0, completed_unqualified=0, eligible_for_comparison=0)
    for cell in plan['cells']:
        path = root / 'evidence' / (cell['id'] + '.json')
        if not path.exists(): states['pending'] += 1; continue
        result = json.loads(path.read_text())
        if result['campaign_sha256'] != plan['sha256']: raise ValueError('evidence belongs to another plan')
        states['completed_unqualified' if result['qualification_errors'] else 'eligible_for_comparison'] += 1
    # A complete ledger alone does not prove non-regression or shape matching.
    return dict(campaign_sha256=plan['sha256'], cells=states, verdict='unqualified')


def metric_leaves(value, prefix=''):
    if isinstance(value, dict):
        return {key: number for name, child in value.items()
                for key, number in metric_leaves(child, f'{prefix}.{name}' if prefix else name).items()}
    if isinstance(value, list):
        return {key: number for i, child in enumerate(value)
                for key, number in metric_leaves(child, f'{prefix}.rank{i}').items()}
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f'non-numeric metric {prefix}')
    return {prefix: value}


def compare(root):
    """Qualify every metric independently; keep baseline verdicts separate."""
    plan = read_plan(root)
    if plan.get('diagnostic_only'):
        return dict(verdict='unqualified',reason='diagnostic campaign',status=status(root))
    cells = {(c['round'], c['tp'], c['engine'], c['suite'], c['size'],
              c['input_tokens'], c['output_tokens'], c['cache']): c for c in plan['cells']}
    reports = []
    for tp, suite, size, profile, cache, baseline in itertools.product(
            (1, 2), ('fixed', 'http-batch', 'http-trace'), SIZES, PROFILES, CACHES, tuple(e for e in ENGINES if e!='native')):
        row = dict(tp=tp, suite=suite, size=size, profile=profile, cache=cache,
                   baseline=baseline, errors=[], metrics={})
        pairs = []
        for round_id in range(3):
            pair = []
            for engine in ('native', baseline):
                cell = cells[(round_id, tp, engine, suite, size, *profile, cache)]
                path = root / 'evidence' / (cell['id'] + '.json')
                if not path.exists():
                    row['errors'].append(f'{cell["id"]}: pending'); continue
                record = json.loads(path.read_text())
                if record['campaign_sha256'] != plan['sha256']:
                    raise ValueError('evidence belongs to another plan')
                errors = validate_evidence(cell, record['evidence'])
                if errors: row['errors'].append(f'{cell["id"]}: {errors}')
                pair.append(record['evidence'])
            if len(pair) == 2:
                if suite == 'fixed' and pair[0].get('execution_shape') != pair[1].get('execution_shape'):
                    row['errors'].append(f'round {round_id}: execution shapes differ')
                if suite != 'fixed' and pair[0].get('arrival_trace_sha256') != pair[1].get('arrival_trace_sha256'):
                    row['errors'].append(f'round {round_id}: arrival traces differ')
                if baseline.endswith('-matched') and pair[0].get('resolved_settings') != pair[1].get('resolved_settings'):
                    row['errors'].append(f'round {round_id}: matched settings differ')
                pairs.append(pair)
        if not row['errors']:
            flattened = [[metric_leaves(e['metrics']) for e in pair] for pair in pairs]
            keys = set(flattened[0][0])
            if any(set(e) != keys for pair in flattened for e in pair):
                row['errors'].append('metric sets differ')
            else:
                for key in sorted(keys):
                    row['metrics'][key] = bootstrap_ratio(
                        [pair[0][key] for pair in flattened], [pair[1][key] for pair in flattened],
                        higher_is_better=key.endswith('_per_second'))
        verdicts = [m['verdict'] for m in row['metrics'].values()]
        row['verdict'] = ('unqualified' if row['errors'] or not verdicts else
                          'regression' if 'regression' in verdicts else
                          'inconclusive' if 'inconclusive' in verdicts else 'pass')
        reports.append(row)
    verdicts = {b: ('pass' if all(r['verdict'] == 'pass' for r in reports if r['baseline'] == b)
                    else 'unqualified') for b in ENGINES if b!='native'}
    return dict(campaign_sha256=plan['sha256'], baseline_verdicts=verdicts,
                pinned_acceptance=verdicts['pinned-matched'], comparisons=reports)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['init', 'pending', 'record', 'status', 'compare'])
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--json', type=Path)
    p.add_argument('--cell')
    a = p.parse_args()
    if a.action == 'init': print(json.dumps(initialize(a.root, json.loads(a.json.read_text()))))
    elif a.action == 'record': print(json.dumps(record(a.root, a.cell, json.loads(a.json.read_text()))))
    elif a.action == 'status': print(json.dumps(status(a.root), indent=2))
    elif a.action == 'compare': print(json.dumps(compare(a.root), indent=2))
    else:
        for cell in read_plan(a.root)['cells']:
            if not (a.root / 'evidence' / (cell['id'] + '.json')).exists(): print(json.dumps(cell))

if __name__ == '__main__': main()
