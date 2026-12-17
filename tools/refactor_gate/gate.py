#!/usr/bin/env python3
"""Coordinator-owned orchestration; measurement stays in the existing tools."""
from __future__ import annotations
import argparse
import contextlib
import functools
import itertools
import datetime
import fcntl
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import random
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import tarfile
import time
import xml.etree.ElementTree as ET
from build_config import build_config
import reference_identity
sys.path.append(str(Path(__file__).resolve().parents[2] / "tools"))
from sglang_commit import SGLANG_COMMIT  # noqa: E402

HERE = Path(__file__).resolve().parent
PIN = SGLANG_COMMIT

def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')

def upstream_indices(total, first=0, stop=None):
    stop = total if stop is None else stop
    if not 0 <= first < stop <= total:
        raise ValueError('upstream range must be inside the profile launch count')
    return range(first, stop)

def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def command(argv, log=None, **kw):
    argv = list(map(str, argv))
    print('+', ' '.join(argv), flush=True)
    if log:
        with open(log, 'w') as output:
            return subprocess.run(argv, stdout=output, stderr=subprocess.STDOUT, **kw)
    return subprocess.run(argv, **kw)

def capture(argv, **kw):
    return subprocess.check_output(list(map(str, argv)), text=True, **kw).strip()

def traffic_extra_args(common, profile):
    # traffic_parity.main injects the reference run's resolved seed into the
    # native argv.
    return (['--native-arg='+arg for arg in common+profile['native']] +
            ['--upstream-arg='+arg for arg in ['--random-seed','1234',*common,*profile['upstream']]])


def cpu_regressions(base, candidate):
    lost_passes = {n for n, status in base.items() if status == 'passed' and candidate.get(n) != 'passed'}
    new_failures = {n for n, status in candidate.items() if status == 'failed' and base.get(n) != 'failed'}
    return sorted(lost_passes | new_failures)

def measured_ratio(candidate, base):
    values = [*candidate, *base]
    if not candidate or not base or any(not math.isfinite(v) or v <= 0 for v in values):
        raise ValueError('missing, nonfinite or nonpositive performance measurement')
    return statistics.mean(candidate) / statistics.mean(base)

def performance_verdict(candidate, base, throughput=False, peak=False, noise_spread=0.):
    measured_ratio(candidate, base)  # Validate every observation before aggregation.
    aggregate = max if peak else statistics.median
    reference = aggregate(base)
    observed = aggregate(candidate)
    observed_spread = max(base) - min(base)
    if not math.isfinite(noise_spread) or noise_spread < 0: raise ValueError("invalid base noise spread")
    spread = max(observed_spread, noise_spread)
    delta = reference-observed if throughput else observed-reference
    ratio = observed/reference
    beyond = ratio < .95 if throughput else ratio > 1.05
    return dict(ratio=ratio, base=base, candidate=candidate, base_spread=spread,
                base_observed_spread=observed_spread, base_uncertainty_spread=noise_spread,
                outside_spread=delta>spread, passed=not (beyond and delta>spread),
                informative=bool(beyond and delta<=spread))

def tail_spreads(records, quantiles, resamples=2000):
    """Base-only 95% intervals; bootstrap whole concurrent rounds, never tokens."""
    if len(records) < 2: raise ValueError('expected at least two base recordings')
    fields = {'ttft':'ttft_seconds', 'e2e':'e2e_seconds', 'itl':'intervals_seconds'}
    intervals = {}
    for metric, field in fields.items():
        limits = {q: [] for q in ('p95','p99')}
        for record in records:
            blocks = [[v for request in run['requests']
                       for v in (request[field] if metric=='itl' else [request[field]])]
                      for run in record['runs']]
            if len(blocks)<2 or any(not b for b in blocks): raise ValueError('missing base rounds')
            if any(not math.isfinite(v) or v<0 for b in blocks for v in b): raise ValueError('invalid base latency')
            rng = random.Random(0)
            draws = {q: [] for q in limits}
            for _ in range(resamples):
                sample = quantiles([v for block in rng.choices(blocks,k=len(blocks)) for v in block])
                for q in limits: draws[q].append(sample[q])
            for q in limits:
                ordered = sorted(draws[q])
                # Equal-tailed 95% interval with conservative outward rounding.
                limits[q].append([ordered[math.floor(.025*(resamples-1))],
                                  ordered[math.ceil(.975*(resamples-1))]])
        for q, bounds in limits.items():
            intervals[metric+'.'+q] = dict(intervals=bounds,
                spread=max(b[1] for b in bounds)-min(b[0] for b in bounds),
                confidence=.95, resamples=resamples, unit='concurrent round')
    return intervals


def performance_from_raw(root, quantiles, additional_roots=(), cells=('C1','C8','prefill4K')):
    def flatten(d, prefix=''):
        result = {}
        for k,v in d.items():
            if isinstance(v,dict): result.update(flatten(v,prefix+k+'.'))
            else: result[prefix+k]=v
        return result
    roots=[root,*additional_roots]
    metrics = [{} for _ in range(4*len(roots))]
    base_indices=[i for i in range(len(metrics)) if i%4 in (0,3)]
    candidate_indices=[i for i in range(len(metrics)) if i%4 in (1,2)]
    uncertainty = {}
    for label in cells:
        records = [json.loads((directory/f'{i}-{side}'/(label+'.json')).read_text())
                   for directory in roots for i,side in enumerate(('base','candidate','candidate','base'))]
        for i,record in enumerate(records):
            if not same_workload(record['workload'], records[0]['workload']) or record['prompt_sha256'] != records[0]['prompt_sha256']:
                raise ValueError('ABBA workloads differ')
            if sum(len(r['requests']) for r in record['runs']) < 50:
                raise ValueError('fewer than 50 requests in performance cell')
            values = record['metrics'].copy()
            values['aggregate_output_tokens_per_second'] = statistics.median(
                sum(len(r['output_ids']) for r in run['requests'])/run['wall_seconds'] for run in record['runs'])
            metrics[i].update(flatten(values,label+'.'))
        uncertainty.update({label+'.'+k:v for k,v in tail_spreads([records[i] for i in base_indices],quantiles).items()})
    if any(m.keys()!=metrics[0].keys() for m in metrics): raise ValueError('ABBA metrics differ')
    comparisons = {k:performance_verdict([metrics[i][k] for i in candidate_indices],
        [metrics[i][k] for i in base_indices], 'tokens_per_second' in k,
        noise_spread=uncertainty.get(k,{}).get('spread',0.)) for k in metrics[0]}
    return comparisons, uncertainty


def same_workload(a, b):
    strip = lambda w: {k:v for k,v in w.items() if k!='gpu_indexes'}
    return strip(a) == strip(b)

QUICK_CELLS = (('C1',512,1),('C8',512,8),('prefill4K',4096,1))

def quick_verdict(candidate, base, peak=False):
    measured_ratio(candidate, base)
    aggregate = max if peak else statistics.median
    ratio = aggregate(candidate)/aggregate(base)
    return dict(base=base,candidate=candidate,ratio=ratio,
                passed=ratio<=1.01 if peak else ratio>=.95)

def quick_performance(bases, candidates):
    comparisons = {}
    for label,_,_ in QUICK_CELLS:
        records = [r['recordings'][label] for r in [*bases,*candidates]]
        for record in records:
            if not same_workload(record['workload'], records[0]['workload']) or record['prompt_sha256'] != records[0]['prompt_sha256']:
                raise ValueError('quick workloads differ')
            if sum(len(r['requests']) for r in record['runs']) < 20:
                raise ValueError('fewer than 20 requests in quick cell')
        metrics = []
        for record in records:
            values = {k:v for k,v in record['metrics'].items() if 'tokens_per_second' in k}
            expected = {'median_prefill_tokens_per_second','median_decode_tokens_per_second','aggregate_output_tokens_per_second'}
            if values.keys()!=expected: raise ValueError('missing quick throughput metrics')
            values['aggregate_output_tokens_per_second'] = statistics.median(
                sum(len(r['output_ids']) for r in run['requests'])/run['wall_seconds'] for run in record['runs'])
            metrics.append(values)
        for key in metrics[0]:
            comparisons[label+'.'+key] = quick_verdict(
                [m[key] for m in metrics[len(bases):]], [m[key] for m in metrics[:len(bases)]])
    return comparisons

GATE_CPUS = ''

def parse_cpus(text):
    cores = set()
    for part in text.split(','):
        if part:
            ends = list(map(int, part.split('-')))
            cores.update(range(ends[0], ends[-1]+1))
    return cores

def cpu_busy(cores, seconds=2.0):
    def sample():
        out = {}
        for row in Path('/proc/stat').read_text().splitlines():
            name, *vals = row.split()
            if name.startswith('cpu') and name[3:].isdigit() and int(name[3:]) in cores:
                v = list(map(int, vals)); out[int(name[3:])] = (v[3]+v[4], sum(v))
        return out
    a = sample(); time.sleep(seconds); b = sample()
    idle = sum(b[c][0]-a[c][0] for c in b); total = sum(b[c][1]-a[c][1] for c in b)
    return 1 - idle/total if total else 0.0

def wait_for_load(record):
    """Wait until the gate's own server cores are idle; builds and other gates use other cores."""
    observations = []
    cores = parse_cpus(GATE_CPUS)
    while True:
        busy = cpu_busy(cores)
        observations.append(dict(time=time.time(), server_cpus=GATE_CPUS, busy_fraction=busy, loadavg=os.getloadavg()[0]))
        write(record, observations)
        # SCHED_IDLE builds may fill these cores; servers preempt them, so record only.
        return


def traffic_cases(upstream, native, expected=None):
    refs = {c['name']: c for c in upstream}
    candidates = {c['name']: c for c in native}
    if (not refs or len(refs) != len(upstream) or len(candidates) != len(native)
            or refs.keys() != candidates.keys()):
        raise ValueError('traffic coverage incomplete or duplicated')
    if expected is not None and refs.keys() != expected:
        raise ValueError('base and candidate traffic coverage differ')
    return refs, candidates

def distance(a, b):
    """Separate discrete mismatch count and maximum absolute numeric drift."""
    if isinstance(a, dict) and isinstance(b, dict):
        if a.keys() != b.keys(): return (1, 0.)
        parts = [distance(a[k], b[k]) for k in a]
    elif isinstance(a, list) and isinstance(b, list):
        parts = [distance(x, y) for x, y in zip(a, b)]
        parts.append((abs(len(a)-len(b)), 0.))
    elif isinstance(a, float) and isinstance(b, (float, int)):
        if not math.isfinite(a) or not math.isfinite(b): raise ValueError('nonfinite logprob')
        return (0, abs(a-b))
    else:
        return (int(a != b), 0.)
    return (sum(p[0] for p in parts), max((p[1] for p in parts), default=0.))

def parity(base0, base1, candidates, allow_spread, lp_tol=0.):
    return parity_references([base0, base1], candidates, allow_spread, lp_tol)


def parity_distance(field, a, b):
    """Logprob scores are numeric even when JSON serializes them as integers."""
    def record(value):
        if (not isinstance(value, list) or len(value) < 2
                or type(value[0]) not in (int, float)):
            raise ValueError('invalid logprob record')
        return [float(value[0]), *value[1:]]

    def normalize(value):
        if field == 'output_token_logprobs':
            return [record(row) for row in value]
        if field == 'output_top_logprobs':
            return [[record(row) for row in step] for step in value]
        return value

    return distance(normalize(a), normalize(b))


def parity_references(references, candidates, allow_spread, lp_tol=0.):
    """Same prompt-local criterion, using every independent reference launch."""
    if len(references) < 2 or not candidates:
        raise ValueError('expected at least two reference launches and one candidate')
    recordings = [*references, *candidates]
    if any('c8_partitions' in r or '8_async' in r for r in recordings):
        expected_partitions = [list(range(8)), [8, 9]]
        if any(r.get('c8_partitions') != expected_partitions for r in recordings):
            raise ValueError('C8 replay partitions missing or different')
    modes = ('1', '8')
    if any('8_async' in r for r in recordings):
        if any('8_async' not in r for r in recordings):
            raise ValueError('missing asynchronous C8 diagnostic')
        modes += ('8_async',)
    # Bound every prompt/field independently; stable prompts can never hide behind noisy ones.
    details = {}; passed = True
    for concurrency in modes:
        if any(len(r[concurrency]) != 10 for r in [*references, *candidates]):
            raise ValueError('expected ten prompts in both modes')
        for i in range(10):
            expected = {'output_ids', 'output_token_logprobs', 'output_top_logprobs'}
            if any(set(r[concurrency][i]) != expected for r in [*references, *candidates]):
                raise ValueError('missing or unexpected parity fields')
            for field in references[0][concurrency][i]:
                values = [r[concurrency][i][field] for r in references]
                pairs = [parity_distance(field, a, b) for a, b in itertools.combinations(values, 2)]
                spread = tuple(max(d[j] for d in pairs) for j in (0, 1))
                observed = [parity_distance(field, c[concurrency][i][field], r) for c in candidates for r in values]
                limit = (spread[0], max(spread[1], lp_tol)) if allow_spread else (0, 0.)
                ok = all(d[0] <= limit[0] and d[1] <= limit[1] for d in observed)
                informative = concurrency == '8_async' or (concurrency == '8' and spread != (0, 0.))
                if not informative: passed &= ok
                label = '8-async' if concurrency == '8_async' else concurrency
                details[f'C{label}/{i}/{field}'] = dict(base_spread=spread, candidate_distances=observed,
                                                            passed=ok, informative=informative)
    return passed, details

def prompt_outcomes(fields):
    """A launch passes a prompt only when all three original fields pass."""
    return {f'C{c}/{i}': all(fields[f'C{c}/{i}/{field}']['passed'] for field in
                ('output_ids', 'output_token_logprobs', 'output_top_logprobs'))
            for c in ('1', '8') for i in range(10)}


def upstream_leave_one_out(references, lp_tol=0.):
    if len(references) < 3:
        raise ValueError('leave-one-out needs at least three upstream launches')
    outcomes = [prompt_outcomes(parity_references(references[:i] + references[i+1:],
                   [reference], True, lp_tol)[1]) for i, reference in enumerate(references)]
    return {key: dict(passes=sum(row[key] for row in outcomes), total=len(outcomes),
                     rate=sum(row[key] for row in outcomes)/len(outcomes),
                     launch_passes=[row[key] for row in outcomes]) for key in outcomes[0]}


def cached_upstream_rates(cache, references, lp_tol):
    # Rates depend on N, every recording and the unchanged distance/tolerance policy.
    source = dict(schema=1, logprob_tol=lp_tol, references=references)
    digest = hashlib.sha256(json.dumps(source, sort_keys=True).encode()).hexdigest()
    target = cache/f'leave-one-out-{len(references)}-{digest}.json'
    rates = upstream_leave_one_out(references, lp_tol)
    # Recompute the small statistic so stale/edited cache summaries cannot decide PASS.
    write(target, dict(schema=1, source_sha256=digest, reference_launches=len(references),
                       logprob_tol=lp_tol, prompts=rates))
    return target, rates


def parity_pass_rates(references, candidates, lp_tol=0., upstream_rates=None):
    if not candidates: raise ValueError('expected at least one candidate launch')
    rates = upstream_leave_one_out(references, lp_tol) if upstream_rates is None else upstream_rates
    outcomes = [prompt_outcomes(parity_references(references, [candidate], True, lp_tol)[1])
                for candidate in candidates]
    prompts = {}
    for key, upstream in rates.items():
        passes = sum(row[key] for row in outcomes)
        prompts[key] = dict(upstream=upstream,
            candidate=dict(passes=passes, total=len(outcomes), rate=passes/len(outcomes),
                           launch_passes=[row[key] for row in outcomes]),
            passed=passes*upstream['total'] >= upstream['passes']*len(outcomes),
            informative=key.startswith('C8/'))
    return all(row['passed'] for key, row in prompts.items() if key.startswith('C1/')), prompts


def candidate_launches(args, profile):
    count = getattr(args, 'candidate_repeats', None)
    count = profile.get('candidate_repeats', 1) if count is None else count
    if type(count) is not int or count < 1: raise ValueError('candidate repeats must be positive')
    return count


def parity_distributions(bases, candidates):
    """Exact launch-label permutation, controlling all prompt/field comparisons.

    Overlapping pair distances are not independent samples. Permute whole
    launches, recompute every pair, and use the maximum field statistic.
    Four launches per side permit a two-sided separation at p=2/70 < .05.
    """
    if len(bases)<4 or len(bases)!=len(candidates):
        raise ValueError('distribution parity requires four launches or more per side, with equal counts')
    count=len(bases); total=count*2
    parity(bases[0], bases[1], [*bases[2:], *candidates], False)
    launches=[*bases,*candidates]
    pairs=list(itertools.combinations(range(total),2))
    distances={}; lengths={}
    for concurrency in ('1','8'):
        for i in range(10):
            for field in bases[0][concurrency][i]:
                name=f'C{concurrency}/{i}/{field}'
                values=[r[concurrency][i][field] for r in launches]
                lengths[name]=len(values[0])
                distances[name]={}
                for a,b in pairs:
                    x,y=values[a],values[b]
                    if len(x)!=len(y): raise ValueError('parity output lengths differ')
                    first=next((j for j,(u,v) in enumerate(zip(x,y)) if u!=v),len(x))
                    distances[name][a,b]=(*parity_distance(field,x,y),len(x)-first)
    # Pooled scales are label invariant, not candidate-defined acceptance bounds.
    scales={name:[(max(v[j] for v in table.values()) or 1.) for j in range(3)]
            for name,table in distances.items()}
    def statistics_for(base_ids):
        base_ids=set(base_ids)
        base_pairs=[p for p in pairs if p[0] in base_ids and p[1] in base_ids]
        cross=[p for p in pairs if (p[0] in base_ids)!=(p[1] in base_ids)]
        scores={}
        for name,table in distances.items():
            scores[name]=max((statistics.median(table[p][j] for p in cross)-
                             max(table[p][j] for p in base_pairs))/scales[name][j]
                            for j in range(3))
        return scores,base_pairs,cross
    observed,base_pairs,cross=statistics_for(range(count))
    null=[max(statistics_for(ids)[0].values()) for ids in itertools.combinations(range(total),count)]
    details={}
    for name,table in distances.items():
        def display(pair):
            d=table[pair]
            return [d[0],d[1],lengths[name]-d[2]]
        reference=[display(p) for p in base_pairs]
        comparisons=[display(p) for p in cross]
        probability=sum(v>=observed[name] for v in null)/len(null)
        outside=observed[name]>0
        details[name]=dict(base_pairs=reference,candidate_base_pairs=comparisons,
            candidate_medians=[statistics.median(v[j] for v in comparisons) for j in range(3)],
            base_ranges=[[min(v[j] for v in reference),max(v[j] for v in reference)] for j in range(3)],
            outside_base_range=outside,adjusted_p=probability,permutations=len(null),alpha=.05,
            informative=outside and probability>.05,passed=not(outside and probability<=.05))
    return all(v['passed'] for v in details.values()),details


def upstream_verdict(candidate, base, upstream, throughput=False, noise_spread=0., peak=False):
    main=performance_verdict(candidate,base,throughput,peak,noise_spread)
    current=performance_verdict(candidate,upstream,throughput,peak)
    previous=performance_verdict(base,upstream,throughput,peak)
    within=previous['ratio']>=.95 if throughput else previous['ratio']<=1.05
    beyond=current['ratio']<.95 if throughput else current['ratio']>1.05
    # The threshold against SGLang is absolute; existing debt uses main's noise-aware guard.
    passed=not (beyond and main['outside_spread']) if within else main['passed']
    return dict(passed=passed,informative=bool(within and beyond and not main['outside_spread']),
                candidate_main=main['ratio'],candidate_upstream=current['ratio'],
                main_upstream=previous['ratio'],main_within_five_percent=within,
                policy='upstream threshold' if within else 'no regression against main',
                main_comparison=main)


def upstream_performance(root, comparisons, additional_roots=(), cells=('C1','C8','prefill4K')):
    def flatten(d,prefix=''):
        result={}
        for k,v in d.items():
            if isinstance(v,dict): result.update(flatten(v,prefix+k+'.'))
            else: result[prefix+k]=v
        return result
    roots=[root,*additional_roots]
    upstream=[{} for _ in range(2*len(roots))]
    for label in cells:
        base=json.loads((root/'0-base'/(label+'.json')).read_text())
        for i in range(len(upstream)):
            record=json.loads((roots[i//2]/f'upstream-{i%2}'/(label+'.json')).read_text())
            if record['workload']!=base['workload'] or record['prompt_sha256']!=base['prompt_sha256']:
                raise ValueError('upstream/native workloads differ')
            if sum(len(r['requests']) for r in record['runs'])<50:
                raise ValueError('fewer than 50 upstream requests')
            metrics=record['metrics'].copy()
            metrics['aggregate_output_tokens_per_second']=statistics.median(
                sum(len(r['output_ids']) for r in run['requests'])/run['wall_seconds'] for run in record['runs'])
            upstream[i].update(flatten(metrics,label+'.'))
    if any(m.keys()!=comparisons.keys() for m in upstream): raise ValueError('upstream metrics differ')
    return {k:upstream_verdict(v['candidate'],v['base'],[m[k] for m in upstream],
        'tokens_per_second' in k,v['base_uncertainty_spread']) for k,v in comparisons.items()}


def native_flags(build, flags):
    """Drop --cuda-graph for builds that reject it (CUDA graphs are on by default)."""
    removed = False
    try:
        for f in (Path(build).parent / "src" / "entrypoints").rglob("*.cpp"):
            t = f.read_text(errors="ignore")
            if "removed native option" in t and 'option == "--cuda-graph"' in t:
                removed = True
                break
    except Exception:
        removed = False
    return [f for f in flags if not (removed and f == "--cuda-graph")]


def claimed_gpus(text):
    occupied = set()
    for row in text.splitlines():
        match = re.search(r'GPUs?\s+([0-9, -]+)', row, re.I)
        if not match:
            match = re.match(r'([0-9, -]+)\s+held for', row, re.I)
        if not match:
            if 'RESERVED' in row: raise RuntimeError('unparseable reservation: '+row)
            continue
        for item in re.findall(r'\d+(?:\s*-\s*\d+)?', match[1]):
            ends = list(map(int, re.split(r'\s*-\s*', item)))
            occupied.update(range(ends[0], ends[-1]+1))
    return occupied

def reject_conflicting_claims(text, gpus):
    for row in text.splitlines():
        match = re.search(r'GPUs?\s+([0-9, -]+)', row, re.I)
        if not match:
            match = re.match(r'([0-9, -]+)\s+held for', row, re.I)
        if not match:
            if 'RESERVED' in row: raise RuntimeError('unparseable reservation: '+row)
            continue
        occupied = set()
        for item in re.findall(r'\d+(?:\s*-\s*\d+)?', match[1]):
            ends = list(map(int, re.split(r'\s*-\s*', item)))
            occupied.update(range(ends[0], ends[-1]+1))
        if occupied.intersection(gpus): raise RuntimeError('GPU already claimed: '+row)

def idle_gpus():
    """GPUs with no compute process, 0% utilization and under 512 MiB used.

    Idle H100s report a few MiB of driver reservation, so requiring exactly
    zero memory would refuse every free GPU."""
    rows = capture(['nvidia-smi','--query-gpu=index,uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits']).splitlines()
    busy = {r.strip() for r in capture(['nvidia-smi','--query-compute-apps=gpu_uuid','--format=csv,noheader']).splitlines() if r.strip()}
    idle = {}
    for r in rows:
        index, uuid, memory, util = [x.strip() for x in r.split(',')]
        idle[int(index)] = uuid not in busy and int(util) == 0 and int(memory) < 512
    return idle

@contextlib.contextmanager
def claim(path, gpus, owner, timeout=6*3600, pick=0, allowed_gpus=None, priority_dir=None):
    if allowed_gpus is not None:
        allowed_gpus = set(allowed_gpus)
        if pick > len(allowed_gpus) or (not pick and not set(gpus) <= allowed_gpus):
            raise ValueError('requested GPUs exceed the host profile allowed_gpus')
    priority = Path(priority_dir) if priority_dir is not None else Path.home()/'gate'/'priority'
    held = {'gpus': list(gpus)}
    def make_line(): return f'{datetime.date.today()} {owner} {socket.gethostname()} GPUs {",".join(map(str,held["gpus"]))} refactor gate pid={os.getpid()}\n'
    line = make_line()
    path.touch(exist_ok=True)
    def edit(add):
        with path.open('r+') as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            text = f.read()
            if add:
                nonlocal line
                idle = idle_gpus()
                if pick:
                    taken = claimed_gpus(text)
                    if priority.is_dir():
                        for pending in priority.iterdir():
                            try: taken.update(claimed_gpus(pending.read_text()))
                            except FileNotFoundError: pass
                    free = [g for g in sorted(idle) if idle[g] and g not in taken
                            and (allowed_gpus is None or g in allowed_gpus)]
                    if len(free) < pick: raise RuntimeError(f'fewer than {pick} free GPUs (free: {free})')
                    held['gpus'] = free[:pick]; line = make_line()
                else:
                    reject_conflicting_claims(text, gpus)
                    if not all(idle.get(g, False) for g in gpus): raise RuntimeError('requested GPUs are not idle')
                text += line
            else:
                text = text.replace(line, '')
            f.seek(0); f.write(text); f.truncate(); f.flush(); os.fsync(f.fileno())
    deadline = time.monotonic() + timeout
    while True:
        try:
            edit(True)
            break
        except RuntimeError as error:
            if time.monotonic() >= deadline: raise
            print(f'waiting for GPUs {"any "+str(pick) if pick else gpus}: {error}', flush=True)
            priority.mkdir(parents=True,exist_ok=True)
            if not pick: (priority/str(os.getpid())).write_text(f'GPUs {",".join(map(str,gpus))} {owner}\n')
            time.sleep(60)
    try: (priority/str(os.getpid())).unlink()
    except FileNotFoundError: pass
    def verify():
        with path.open() as f:
            fcntl.flock(f, fcntl.LOCK_SH)
            text = f.read()
        if line not in text: raise RuntimeError('own GPU claim was removed')
        reject_conflicting_claims(text.replace(line,''),held['gpus'])
    verify.gpus = held['gpus']
    try: yield verify
    finally: edit(False)

def tree_lock(method):
    """Serialize mutable build/CTest state, never GPU measurements."""
    @functools.wraps(method)
    def locked(self, *args, **kwargs):
        with (self.a.root/'.build.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            return method(self, *args, **kwargs)
    return locked

class Gate:
    def __init__(self, args):
        self.profiles = json.loads(args.profiles.read_text())
        deployment = json.loads(getattr(args, 'hosts', HERE/'hosts.json').read_text())[args.host_profile]
        self.cuda_home = deployment.get('cuda_home')
        self.build_preset = getattr(args, 'build_preset', None) or deployment.get('build_preset', 'release-sm90')
        if (args.profiles.resolve() == (HERE/'profiles.json').resolve()
                and not getattr(args, 'exact_profiles', False)):
            for name, path in deployment['models'].items():
                if name in self.profiles:
                    self.profiles[name]['model'] = str(Path(path).expanduser())
            for name, overrides in deployment.get('profiles', {}).items():
                self.profiles[name].update(overrides)
        for profile in self.profiles.values():
            # Opt-in qualification profiles can share a deployed checkpoint
            # while freezing different ordinary/speculative launch contracts.
            if 'checkpoint' in profile:
                profile['model'] = deployment['models'].get(profile['checkpoint'], profile['model'])
            profile['model'] = str(Path(profile['model']).expanduser())
        self.a = args; self.out = args.out.resolve(); self.out.mkdir(parents=True, exist_ok=False)
        self.checks = {}; self.trees = {}
        # Use the same deployment prefix for configure, CPU tests and servers.
        environment = subprocess.check_output(
            ['bash', '-ec', 'source "$1"; env -0', 'bash', str(HERE/'build-env.sh')])
        self.env = dict(item.decode().split('=', 1) for item in environment.split(b'\0') if item)
        self.env.update(OMP_NUM_THREADS='16', CUDA_DISABLE_PTX_JIT='1', PYTHONDONTWRITEBYTECODE='1', MAX_JOBS='32')
        self.a.root.mkdir(parents=True, exist_ok=True)
        self.report = dict(schema_version=1, host=socket.gethostname(), argv=sys.argv, upstream_revision=getattr(args, 'upstream_revision', PIN),
                           checks=self.checks, trees=self.trees, raw_root=str(self.out),
                           deployment=deployment, build_preset=self.build_preset, cpu_affinity=args.cpus,
                           harness_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in HERE.iterdir() if p.suffix in ('.py','.sh','.json')})
    def reference_identity(self):
        if not hasattr(self, '_reference_identity'):
            sp = self.a.toolchain/'venv/lib/python3.12/site-packages'
            cuda = Path(getattr(self, 'cuda_home', None) or sp/'nvidia/cu13')
            env = dict(self.env, CUDA_HOME=str(cuda), PATH=str(cuda/'bin')+':'+self.env['PATH'])
            self._reference_identity = reference_identity.collect(
                self.a.upstream_venv/'bin/python', self.a.upstream_source,
                self.report['upstream_revision'], getattr(self.a, 'upstream_tree_manifest', None), env)
            self._reference_identity['harness'] = self.report['harness_sha256']
            self._reference_identity['serve_upstream_sha256'] = reference_identity.file_hash(
                self.a.repo/'tools/upstream_reference/serve_upstream.sh')
            self.report['reference_identity'] = self._reference_identity
            self.save()
        return self._reference_identity

    def check(self, name, passed, **details):
        self.checks[name] = dict(status='PASS' if passed else 'FAIL', **details)
        self.save()
    def build_directory(self, tree):
        return Path(build_config(tree, self.build_preset)['directory'])
    def build_venv(self):
        return (getattr(self.a, 'build_venv', None) or
                getattr(self.a, 'upstream_venv', None) or self.a.toolchain/'venv')
    def build_command(self, tree):
        return ['chrt','--idle','0','taskset','-c',self.a.build_cpus,'bash',HERE/'build.sh',
                tree,self.a.toolchain,self.build_preset,self.cuda_home or '',self.build_venv()]
    def save(self):
        self.report['status'] = 'PASS' if self.report.get('complete') and self.checks and all(c['status']=='PASS' for c in self.checks.values()) else 'FAIL'
        write(self.out/'gate.json', self.report)
        lines = ['# Refactor gate: '+self.report['status'], '']
        for name, check in self.checks.items():
            detail = ''
            if 'ratios' in check:
                values = list(check['ratios'].values())
                detail = f"; ratios {min(values):.3f}–{max(values):.3f}; regressions: {', '.join(check['regressions']) or 'none'}"
            elif name.endswith('/perf-vs-upstream') and check.get('comparisons'):
                comparisons=list(check['comparisons'].values())
                main=[v['candidate_main'] for v in comparisons]
                upstream=[v['candidate_upstream'] for v in comparisons]
                detail=(f'; candidate/main {min(main):.3f}–{max(main):.3f}; '
                        f'candidate/upstream {min(upstream):.3f}–{max(upstream):.3f}; '
                        f"regressions: {', '.join(check['regressions']) or 'none'}")
            elif 'error' in check: detail = '; '+check['error']
            elif 'reason' in check: detail = '; '+check['reason']
            lines.append(f"- **{check['status']}** {name}{detail}")
            if 'prompts' in check:
                lines.extend(['', '| Prompt | Candidate passes | Upstream leave-one-out | Verdict |',
                              '|---|---:|---:|---|'])
                for prompt, row in check['prompts'].items():
                    c, u = row['candidate'], row['upstream']
                    verdict = 'PASS' if row['passed'] else 'FAIL'
                    if row['informative']: verdict += ' (informational)'
                    lines.append(f"| {prompt} | {c['passes']}/{c['total']} ({c['rate']:.1%}) | "
                                 f"{u['passes']}/{u['total']} ({u['rate']:.1%}) | {verdict} |")
                lines.append('')
        lines.extend(['', 'Detailed checks and raw evidence paths: `gate.json`.'])
        (self.out/'gate.md').write_text('\n'.join(lines)+'\n')
    @tree_lock
    def prepare(self, side, ref):
        if side == 'candidate' and getattr(self.a, 'slot', None) and not Path(ref).expanduser().is_dir():
            return self.prepare_slot(ref, self.a.slot)
        source = Path(ref).expanduser()
        archive = self.out/(side+'.tar')
        if source.is_dir():
            source = source.resolve()
            files = subprocess.check_output(['git','-C',str(source),'ls-files','-z'],text=True).split('\0')
            files += subprocess.check_output(['git','-C',str(source),'ls-files','--others','--exclude-standard','-z'],text=True).split('\0')
            digest = hashlib.sha256()
            with tarfile.open(archive, 'w') as tar:
                for name in sorted(set(filter(None, files))):
                    p = source/name
                    if not p.is_file(): continue
                    digest.update(name.encode()); digest.update(str(p.stat().st_mode).encode()); digest.update(p.read_bytes())
                    tar.add(p, arcname=name, recursive=False)
            revision = 'tree-'+digest.hexdigest()
        else:
            revision = capture(['git','-C',self.a.repo,'rev-parse',ref+'^{commit}'])
            command(['git','-C',self.a.repo,'archive','--format=tar','-o',archive,revision],check=True)
        tree = self.a.root/'trees'/side/revision
        prefix = self.env.get('QVAC_GRID_BUILD_DEPS_PREFIX', '')
        deps_manifest = Path(prefix)/'qvac-grid-build-deps.json'
        recipe = hashlib.sha256((HERE/'build.sh').read_bytes()+(HERE/'build-env.sh').read_bytes()
            +(HERE/'build_config.py').read_bytes()
            +json.dumps([str(self.a.toolchain), str(self.build_venv()), self.build_preset, self.cuda_home]).encode()+prefix.encode()
            +(deps_manifest.read_bytes() if prefix and deps_manifest.is_file() else b'')).hexdigest()
        marker = tree/'.gate-build.json'
        reusable = marker.exists() and json.loads(marker.read_text()).get('recipe')==recipe
        if not reusable:
            tree.mkdir(parents=True, exist_ok=True)
            source_marker=tree/'.gate-source.json'
            if not source_marker.exists():
                with tarfile.open(archive) as tar: tar.extractall(tree, filter='data')
                build = self.build_directory(tree)
                for p in tree.rglob('*'):
                    if p.is_file() and build not in p.parents: p.touch()
                write(source_marker,dict(revision=revision))
            command(self.build_command(tree),
                    self.out/(side+'-build.log'),env=self.env,check=True)
            write(marker, dict(revision=revision,recipe=recipe))
        archive.unlink()
        build = self.build_directory(tree)
        self.trees[side] = dict(revision=revision, source=str(tree), build=str(build), reused=reusable,
            binary_sha256=hashlib.sha256((build/'qvac_grid_server').read_bytes()).hexdigest())
        self.check('build/'+side,True,reused=reusable,revision=revision)
        return tree
    def prepare_slot(self, ref, slot):
        """Persistent per-queue build tree: copy in only files changed since its last revision."""
        revision = capture(['git','-C',self.a.repo,'rev-parse',ref+'^{commit}'])
        link = self.a.root/'slots'/slot; link.parent.mkdir(parents=True, exist_ok=True)
        fresh = False
        if not link.is_symlink():
            # Every slot owns its tree. A shared --slot-seed symlink let concurrent gates with
            # different candidates build into, and measure, the same tree (2026-11-01).
            seed = self.a.root/'trees'/'slot-trees'/slot; seed.mkdir(parents=True, exist_ok=True); fresh = True
            link.symlink_to(seed.resolve())
        tree = link.resolve(); marker = tree/'.gate-slot.json'
        # Hold the slot for this whole gate run (build, CPU tests and measurements).
        self._slot_lock = open(tree/'.gate-run.lock', 'a+')
        try: fcntl.flock(self._slot_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(f'waiting for slot {slot} ({tree}), held by another gate', flush=True)
            fcntl.flock(self._slot_lock, fcntl.LOCK_EX)
        if not fresh and not marker.exists() and not (tree/'.gate-source.json').exists(): fresh = True
        old = None
        if marker.exists(): old = json.loads(marker.read_text())['revision']
        elif (tree/'.gate-source.json').exists(): old = json.loads((tree/'.gate-source.json').read_text())['revision']
        if fresh or old is None or old.startswith('tree-'):
            archive = self.out/'candidate.tar'
            command(['git','-C',self.a.repo,'archive','--format=tar','-o',archive,revision],check=True)
            with tarfile.open(archive) as tar: tar.extractall(tree, filter='data')
            build = self.build_directory(tree)
            for q in tree.rglob('*'):
                if q.is_file() and build not in q.parents: q.touch()
            archive.unlink(); changed = ['*']
        elif old != revision:
            rows = capture(['git','-C',self.a.repo,'diff','--no-renames','--name-status',old,revision]).splitlines()
            deleted = [r.split('\t',1)[1] for r in rows if r.startswith('D')]
            changed = [r.split('\t',1)[1] for r in rows if r and not r.startswith('D')]
            for name in deleted:
                q = tree/name
                if q.is_file() or q.is_symlink(): q.unlink()
            if changed:
                archive = self.out/'candidate-delta.tar'
                command(['git','-C',self.a.repo,'archive','--format=tar','-o',archive,revision,'--',*changed],check=True)
                with tarfile.open(archive) as tar: tar.extractall(tree, filter='data')
                for name in changed:
                    if (tree/name).is_file(): (tree/name).touch()
                archive.unlink()
        else:
            changed = []
        write(self.out/'slot.json', dict(slot=slot, tree=str(tree), previous=old, revision=revision, changed=len(changed)))
        command(self.build_command(tree),
                self.out/'candidate-build.log',env=self.env,check=True)
        write(marker, dict(revision=revision))
        build = self.build_directory(tree)
        self.trees['candidate'] = dict(revision=revision, source=str(tree), build=str(build), slot=slot,
            previous=old, changed_files=len(changed),
            binary_sha256=hashlib.sha256((build/'qvac_grid_server').read_bytes()).hexdigest())
        self.check('build/candidate', True, slot=slot, revision=revision, changed_files=len(changed))
        return tree
    @tree_lock
    def cpu(self, side, tree):
        # Keep Unix socket paths below sockaddr_un's limit despite full-SHA trees.
        scratch = self.a.root/'scratch'; scratch.mkdir(exist_ok=True)
        env = dict(self.env,TMPDIR=str(scratch),CUDA_VISIBLE_DEVICES='')
        build = self.build_directory(tree)
        result = command(['chrt','--idle','0','taskset','-c',self.a.build_cpus,'ctest','--test-dir',build,'-L','cpu','-j','8',
                          '--output-on-failure','--output-junit',self.out/(side+'-cpu.xml')],
                          self.out/(side+'-cpu.log'),env=env)
        tests = {}
        for row in ET.parse(self.out/(side+'-cpu.xml')).getroot().iter('testcase'):
            tests[row.attrib['name']] = ('failed' if row.find('failure') is not None else
                                        'skipped' if row.find('skipped') is not None else 'passed')
        if not tests or result.returncode not in (0,8): raise RuntimeError('CPU harness failed')
        write(self.out/(side+'-cpu.json'),tests)
        return tests
    def environment(self, tree, gpus, profile):
        # Keep Unix socket paths below sockaddr_un's limit despite full-SHA trees.
        scratch = self.a.root/'scratch'; scratch.mkdir(exist_ok=True)
        sp = self.a.toolchain/'venv/lib/python3.12/site-packages'
        cuda = Path(getattr(self, 'cuda_home', None) or sp/'nvidia/cu13')
        cache = self.a.root/'cache'/getattr(self.a, 'upstream_revision', PIN)
        cache.mkdir(parents=True, exist_ok=True)
        if 'CUDA_VISIBLE_DEVICES' in profile.get('environment', {}):
            raise ValueError('profile environment cannot override the GPU lease')
        return dict(self.env,TMPDIR=str(scratch),CUDA_VISIBLE_DEVICES=reference_identity.leased_devices(gpus,self.env),
            CUDA_HOME=str(cuda),CUDA_PATH=str(cuda),
            PATH=str(cuda/'bin')+':'+str(self.build_venv()/'bin')+':'+self.env['PATH'],
            XDG_CACHE_HOME=str(cache), FLASHINFER_WORKSPACE_BASE=str(cache/'flashinfer'),
            TRITON_CACHE_DIR=str(cache/'triton'), DG_JIT_CACHE_DIR=str(cache/'deep-gemm'),
            TORCH_EXTENSIONS_DIR=str(cache/'torch-extensions'),
            TORCHINDUCTOR_CACHE_DIR=str(cache/'inductor'), CUDA_CACHE_PATH=str(cache/'cuda'),
            QVAC_GRID_TRITON_COMPILE_CACHE_DIR=str(cache/'native-triton'), **profile.get('environment',{}))
    def model(self, name, profile, tp, trees):
        profile=dict(profile,spread=profile['spread'] or tp in profile.get('spread_tp',[]))
        root = self.out/f'{name}-tp{tp}'; root.mkdir()
        gpus = self.a.gpus[:tp]
        common = ['--tp-size',str(tp),*profile['common']]
        self.report.setdefault('profiles', {})[root.name] = dict(profile, tp=tp,gpus=gpus,performance_windows=self.a.windows)
        tools = self.a.repo/'tools'
        sys.path.insert(0,str(tools/'benchmark'))
        benchmark = load_module('benchmark_gate',tools/'benchmark/benchmark_gate.py')
        traffic = load_module('traffic_parity',tools/'upstream_reference/traffic_parity.py')
        http_benchmark = load_module('benchmark_gate_http',tools/'benchmark/benchmark_gate_http.py')
        compare = load_module('compare_traffic',tools/'upstream_reference/compare_traffic.py')
        probe = load_module('refactor_probe',HERE/'probe.py')
        fixture = root/'prompts.json'; corpus = root/'corpus.json'
        # Freeze once using the pinned tokenizer, never independently per side.
        code = ('import json,sys; from transformers import AutoTokenizer; '
                't=AutoTokenizer.from_pretrained(sys.argv[1],trust_remote_code=True); '
                'texts=json.loads(sys.argv[2]); '
                'json.dump([t.encode(s) for s in texts],open(sys.argv[3],"w")); '
                'json.dump(t.encode(" ".join(texts)*200),open(sys.argv[4],"w"))')
        command([self.a.upstream_venv/'bin/python','-c',code,profile['model'],json.dumps(probe.TEXTS),fixture,corpus],
                root/'tokenizer.log',env=self.environment(trees['base'],gpus,profile),check=True)
        runs = []
        sequence=[('upstream-0','upstream')]
        for window in range(self.a.windows):
            prefix=f'repeat{window}/' if window else ''
            sequence.extend((prefix+f'{i}-{side}',side) for i,side in
                            enumerate(('base','candidate','candidate','base')))
        sequence.append(('upstream-1','upstream'))
        if profile['spread'] and self.a.windows==1:
            sequence += [('4-candidate','candidate'),('5-base','base'),
                         ('6-candidate','candidate'),('7-base','base')]
        upstream_runs=[]
        upstream_info=None
        for run_name, side in sequence:
            tree = trees.get(side,trees['base']); build = self.build_directory(tree); out = root/run_name; out.mkdir(parents=True)
            self.verify_claim()
            wait_for_load(out/'host-load-launch.json')
            env = self.environment(tree,gpus,profile)
            argv = [str(build/'qvac_grid_server'),'--model',profile['model'],'--artifacts',str(build/'artifacts'),
                    '--host','127.0.0.1','--port',str(self.a.port),'--random-seed','1234',*common,*native_flags(build,profile['native'])]
            if side=='upstream':
                env.pop('CUDA_DISABLE_PTX_JIT',None)
                argv=[str(tools/'upstream_reference/serve_upstream.sh'),str(self.a.upstream_venv),
                      profile['model'],str(self.a.port),str(out/'upstream'),
                      '--random-seed','1234',*common,*profile['upstream']]
            else:
                argv=traffic.matched_native_args(upstream_info,argv)
            write(out/'command.json',dict(argv=argv,environment={k:v for k,v in env.items() if k not in os.environ or os.environ[k]!=v}))
            url = f'http://127.0.0.1:{self.a.port}'
            if traffic.healthy(url): raise RuntimeError('port already occupied')
            with benchmark.MemorySampler(gpus, compute_processes=True) as memory:
                server = traffic.start(['taskset','-c',self.a.cpus,*argv],out/'server.log',env)
                try:
                    traffic.wait_healthy(server,url,out/'server.log',getattr(self.a,'startup_timeout',1800))
                    info=traffic.get_json(url+'/server_info')
                    write(out/'server-info.json',info)
                    if side=='upstream': upstream_info=info
                    result = probe.run(url,json.loads(fixture.read_text()),benchmark.flush_upstream)
                    write(out/'parity.json',result)
                    benchmark.flush_upstream(url)
                    command([sys.executable,HERE/'qbench_record.py',str(self.a.port)],out/'qbench.json',env=env,check=True)
                    perf = {}
                    cells=[] if run_name in ('4-candidate','5-base','6-candidate','7-base') else [('C1',512,1),('C8',512,8),('prefill4K',4096,1)]
                    for label,length,concurrency in cells:
                        self.verify_claim()
                        wait_for_load(out/(label+'-host-load.json'))
                        target = out/(label+'.json')
                        command([sys.executable,tools/'benchmark/benchmark_gate.py','--http','--url',url,
                            '--prompt-token-file',corpus,'--prompt-tokens',str(length),'--generated-tokens','256',
                            '--concurrency',str(concurrency),'--gpu-indexes',','.join(map(str,gpus)),
                            '--repeats',str(max(self.a.repeats, math.ceil(50/concurrency))),
                            '--output',target,'upstream' if side=='upstream' else 'native'],out/(label+'.log'),env=env,check=True)
                        recording = json.loads(target.read_text())
                        if sum(len(r['requests']) for r in recording['runs']) < 50:
                            raise ValueError('fewer than 50 requests in performance cell')
                        perf[label] = recording['metrics']
                        perf[label]['aggregate_output_tokens_per_second'] = statistics.median(
                            sum(len(r['output_ids']) for r in run['requests'])/run['wall_seconds']
                            for run in recording['runs'])
                    if profile['spread']:
                        self.verify_claim(); wait_for_load(out/'traffic-host-load.json')
                        states=(upstream_info.get('internal_states') or [{}])[0]
                        maximum=states.get('effective_max_running_requests_per_dp') or upstream_info.get('max_running_requests')
                        traffic.drive(url,out/'traffic.json',maximum)
                finally: traffic.stop(server)
            self.verify_claim()
            (upstream_runs if side=='upstream' else runs).append(dict(side=side,parity=result,perf=perf,memory=memory.peak_mib,qbench=json.loads((out/'qbench.json').read_text())))
            write(out/'memory.json',memory.peak_mib)
        base_runs=[r for r in runs if r['side']=='base']
        candidate_runs=[r for r in runs if r['side']=='candidate']
        if profile['spread']:
            ok,detail=parity_distributions([r['parity'] for r in base_runs],
                                           [r['parity'] for r in candidate_runs])
        else:
            ok,detail=parity(base_runs[0]['parity'],base_runs[1]['parity'],
                [r['parity'] for r in [*base_runs[2:],*candidate_runs]],False)
        write(root/'parity-comparison.json',detail)
        self.check(root.name+'/tokens-logprobs',ok,mode='four-launch permutation distributions' if profile['spread'] else 'exact',raw=str(root/'parity-comparison.json'))
        comparisons, uncertainty = performance_from_raw(root,http_benchmark.quantiles,
            [root/f'repeat{i}' for i in range(1,self.a.windows)])
        # Keep the evidence recipe unchanged; its small sample is informative only.
        perf_runs=runs[:4*self.a.windows]
        perf_base=[r for r in perf_runs if r['side']=='base']
        perf_candidate=[r for r in perf_runs if r['side']=='candidate']
        qbench = {}
        for key in ('c1','c8'):
            qbench[key] = performance_verdict(
                [statistics.median(r['qbench'][key]) for r in perf_candidate],
                [statistics.median(r['qbench'][key]) for r in perf_base], True)
        failures = [k for k,v in comparisons.items() if not v['passed']]
        self.check(root.name+'/performance',not failures,
            ratios={k:v['ratio'] for k,v in comparisons.items()}, comparisons=comparisons,
            regressions=failures, base_tail_uncertainty=uncertainty, minimum_requests_per_cell=50,
            minimum_repeats=self.a.repeats, qbench_informative=qbench)
        upstream_checks=upstream_performance(root,comparisons)
        for g in gpus:
            upstream_checks['peak_memory.rank'+str(g)]=upstream_verdict(
                [r['memory'][str(g)] for r in perf_candidate],
                [r['memory'][str(g)] for r in perf_base],
                [r['memory'][str(g)] for r in upstream_runs],peak=True)
        self.check(root.name+'/perf-vs-upstream',all(v['passed'] for v in upstream_checks.values()),
                   comparisons=upstream_checks,regressions=[k for k,v in upstream_checks.items() if not v['passed']])
        peaks = {str(g):[r['memory'][str(g)] for r in perf_runs] for g in gpus}
        memory_comparisons = {g:performance_verdict(
            [x for i,x in enumerate(v) if i%4 in (1,2)],
            [x for i,x in enumerate(v) if i%4 in (0,3)],peak=True) for g,v in peaks.items()}
        self.check(root.name+'/peak-memory',all(v['passed'] for v in memory_comparisons.values()),
                   rank_peaks_mib=peaks, comparisons=memory_comparisons)
        if profile['spread']:
            stats=load_module('refactor_traffic_stats',HERE/'traffic_stats.py')
            recordings={side:[] for side in ('upstream','base','candidate')}
            for run_name,side in sequence:
                recordings[side].append(json.loads((root/run_name/'traffic.json').read_text()))
            passed,details=stats.compare(recordings['upstream'],recordings['base'],recordings['candidate'],
                                         compare.view,traffic.UPSTREAM_NONDETERMINISTIC)
            write(root/'traffic-comparison.json',details)
            self.check(root.name+'/http-traffic',passed,cases=len(details),
                mode='four-launch distributions against pooled upstream references',
                regressions=[k for k,v in details.items() if not v['passed']],raw=str(root/'traffic-comparison.json'))
        else:
            traffic_failures = []
            coverage = None
            for side in ('base','candidate'):
                tree=trees[side]; build=self.build_directory(tree); out=root/('traffic-'+side)
                self.verify_claim()
                wait_for_load(root/('traffic-'+side+'-host-load.json'))
                argv=[sys.executable,tools/'upstream_reference/traffic_parity.py','--upstream-venv',self.a.upstream_venv,
                    '--model',profile['model'],'--server',build/'qvac_grid_server','--artifacts',build/'artifacts','--out',out,
                    '--native-port',str(self.a.port),'--upstream-port',str(self.a.port+1)]
                argv.extend(traffic_extra_args(common, profile))
                # In-process orchestration preserves the harness's server finally blocks on
                # coordinator SIGTERM; killing a wrapper subprocess would orphan its servers.
                previous_argv=sys.argv; previous_env=os.environ.copy()
                write(root/('traffic-'+side+'-command.json'),dict(argv=list(map(str,argv))))
                try:
                    sys.argv=list(map(str,argv[1:])); os.environ.update(self.environment(tree,gpus,profile))
                    with (root/('traffic-'+side+'.log')).open('w') as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                        returncode=traffic.main()
                finally:
                    sys.argv=previous_argv; os.environ.clear(); os.environ.update(previous_env)
                upstream=json.loads((out/'traffic-upstream.json').read_text()); native=json.loads((out/'traffic-native.json').read_text())
                refs, candidates = traffic_cases(upstream, native, coverage)
                coverage = refs.keys()
                failed={n for n,r in refs.items() if not candidates[n]['ok'] or
                        (n not in traffic.UPSTREAM_NONDETERMINISTIC and compare.view(r['result'])!=compare.view(candidates[n]['result']))}
                if returncode not in (0,1): raise RuntimeError('traffic harness failed')
                traffic_failures.append(failed)
            self.verify_claim()
            self.check(root.name+'/http-traffic',traffic_failures[1]<=traffic_failures[0],base_failures=sorted(traffic_failures[0]),candidate_failures=sorted(traffic_failures[1]),cases=len(coverage))
        if self.a.kernel_trace:
            tracer = load_module('refactor_trace',HERE/'trace.py')
            sequences=[]
            for side in ('base','candidate'):
                self.verify_claim()
                wait_for_load(root/('trace-'+side+'-host-load.json'))
                tree=trees[side]; build=self.build_directory(tree)
                argv=['taskset','-c',self.a.cpus,str(build/'qvac_grid_server'),
                    '--model',profile['model'],'--artifacts',str(build/'artifacts'),
                    '--host','127.0.0.1','--port',str(self.a.port),'--random-seed','1234',*common,*native_flags(build,profile['native'])]
                sequences.append(tracer.collect(self.a.nsys,argv,self.environment(tree,gpus,profile),
                    root/('trace-'+side),url,json.loads(fixture.read_text())[0],traffic,probe,benchmark.flush_upstream))
            self.verify_claim()
            self.check(root.name+'/kernel-trace',sequences[0]==sequences[1] and len(sequences[0])==tp,
                kernels_per_rank=[{k:len(v) for k,v in seq.items()} for seq in sequences])
    def quick_model(self, name, profile, tp, trees):
        revision = self.report.get('upstream_revision', PIN)
        if profile.get('oracle_revision', revision) != revision:
            raise ValueError('profile oracle revision differs from --upstream-revision')
        root = self.out/f'{name}-tp{tp}'; root.mkdir()
        gpus = self.a.gpus[:tp]
        common = ['--tp-size',str(tp),*profile['common']]
        self.report.setdefault('profiles', {})[root.name] = dict(profile, tp=tp, gpus=gpus, mode='quick')
        tools = self.a.repo/'tools'
        sys.path.insert(0,str(tools/'benchmark'))
        benchmark = load_module('benchmark_gate',tools/'benchmark/benchmark_gate.py')
        traffic = load_module('traffic_parity',tools/'upstream_reference/traffic_parity.py')
        probe = load_module('refactor_probe',HERE/'probe.py')
        fixture = root/'prompts.json'; corpus = root/'corpus.json'
        # Freeze once using the pinned tokenizer, never independently per side.
        code = ('import json,sys; from transformers import AutoTokenizer; '
                't=AutoTokenizer.from_pretrained(sys.argv[1],trust_remote_code=True); '
                'texts=json.loads(sys.argv[2]); '
                'json.dump([t.encode(s) for s in texts],open(sys.argv[3],"w")); '
                'json.dump(t.encode(" ".join(texts)*200),open(sys.argv[4],"w"))')
        command([self.a.upstream_venv/'bin/python','-c',code,profile['model'],json.dumps(probe.TEXTS),fixture,corpus],
                root/'tokenizer.log',env=self.environment(trees['candidate'],gpus,profile),check=True)
        runs = []
        # Only profiles explicitly marked nondeterministic get two launches.
        # TP-specific full-gate statistical waivers do not relax quick exactness.
        launches = 2 if profile['spread'] else 1
        vs = getattr(self.a,'vs_upstream',False)
        reference_launches = getattr(self.a, 'upstream_launches', None) or profile.get('upstream_launches', 2)
        if reference_launches < 2: raise ValueError('upstream launches must be at least two')
        reference_only = getattr(self.a, 'upstream_only', False)
        first = getattr(self.a, 'upstream_start', 0)
        indices = upstream_indices(reference_launches, first, getattr(self.a, 'upstream_stop', None))
        rate_mode = vs and profile.get('parity_pass_rate', False)
        if rate_mode and reference_launches < 3:
            raise ValueError('leave-one-out needs at least three upstream launches')
        repeats = candidate_launches(self.a, profile) if vs else launches
        self.report['profiles'][root.name].update(candidate_repeats=repeats, parity_pass_rate=rate_mode)
        order = ([('upstream', i) for i in indices] if reference_only else
                 [('upstream', i) for i in range(reference_launches)] + [('candidate',i) for i in range(repeats)] if vs else
                 [(s,i) for s in ('base','candidate') for i in range(launches)])
        upstream_info = None
        parity_schema = ([probe.PARITY_SCHEMA, 'acceptance-v2'] if profile.get('speculative_counters') else probe.PARITY_SCHEMA)
        identity = self.reference_identity()
        key = reference_identity.cache_key(identity, [profile['model'],common,profile.get('upstream',[]),
            QUICK_CELLS,probe.TEXTS,parity_schema,profile.get('environment',{}),getattr(self.a,'host_profile',None)])
        if True:
            for side,index in order:
                out = root/f'{side}-{index}'
                cached = (self.a.root/'upstream-cache'/f'{name}-tp{tp}-{key}'/f'upstream-{index}') if side=='upstream' else None
                if cached and (cached/'done.json').exists() and json.loads((cached/'done.json').read_text()) == dict(
                        pin=self.report.get('upstream_revision',PIN), key=key, identity_sha256=reference_identity.digest(identity)):
                    reference_identity.validate_collective_reference(cached)
                    shutil.copytree(cached,out)
                    upstream_info = json.loads((out/'server-info.json').read_text())
                    runs.append(dict(side=side,cached=str(cached),parity=json.loads((out/'parity.json').read_text()),
                        recordings={label:json.loads((out/(label+'.json')).read_text()) for label,_,_ in QUICK_CELLS},
                        memory=json.loads((out/'memory-ranks.json').read_text())))
                    continue
                tree = trees.get(side,trees['candidate']); build = self.build_directory(tree)
                out.mkdir()
                self.verify_claim()
                env = self.environment(tree,gpus,profile)
                argv = [str(build/'qvac_grid_server'),'--model',profile['model'],
                    '--artifacts',str(build/'artifacts'),'--host','127.0.0.1',
                    '--port',str(self.a.port),'--random-seed','1234',*common,*native_flags(build,profile['native'])]
                if side=='upstream':
                    env.pop('CUDA_DISABLE_PTX_JIT',None)
                    argv=[str(tools/'upstream_reference/serve_upstream.sh'),str(self.a.upstream_venv),
                          profile['model'],str(self.a.port),str(out/'upstream'),
                          '--random-seed','1234',*common,*profile['upstream']]
                elif vs:
                    argv=traffic.matched_native_args(upstream_info,argv)
                write(out/'command.json',dict(argv=argv,environment={k:v for k,v in env.items() if os.environ.get(k)!=v}))
                url = f'http://127.0.0.1:{self.a.port}'
                if traffic.healthy(url): raise RuntimeError('port already occupied')
                with benchmark.MemorySampler(gpus, compute_processes=True) as memory:
                    server = traffic.start(['taskset','-c',self.a.cpus,*argv],out/'server.log',env)
                    try:
                        traffic.wait_healthy(server,url,out/'server.log',getattr(self.a,'startup_timeout',1800))
                        if side == 'upstream':
                            reference_identity.validate_collective_reference(out)
                        info = traffic.get_json(url+'/server_info')
                        write(out/'server-info.json',info)
                        if side=='upstream': upstream_info = info
                        acceptance = []
                        result = probe.run(url,json.loads(fixture.read_text()),benchmark.flush_upstream, acceptance=acceptance)
                        write(out/'parity.json',result)
                        write(out/'acceptance.json',acceptance)
                        if profile.get('speculative_counters') and (any(sum(row.get('cell') == cell for row in acceptance) != len(result[cell])
                                    for cell in ('1', '8_async', '8')) or
                                any(row.get('spec_verify_ct', 0) <= 0 or
                                    not math.isfinite(row.get('spec_accept_length', float('nan')))
                                    for row in acceptance)):
                            raise ValueError('missing speculative acceptance counters')
                        recordings = {}
                        for label,length,concurrency in QUICK_CELLS:
                            self.verify_claim()
                            target = out/(label+'.json')
                            command([sys.executable,tools/'benchmark/benchmark_gate.py','--http','--url',url,
                                '--prompt-token-file',corpus,'--prompt-tokens',str(length),'--generated-tokens','256',
                                '--concurrency',str(concurrency),'--gpu-indexes',','.join(map(str,gpus)),
                                '--repeats',str(math.ceil(20/concurrency)),
                                '--output',target,'upstream' if side=='upstream' else 'native'],out/(label+'.log'),env=env,check=True)
                            recordings[label] = json.loads(target.read_text())
                    finally: traffic.stop(server)
                self.verify_claim()
                write(out/'memory.json',memory.peak_mib)
                ranks = [memory.peak_mib[str(g)] for g in gpus]
                if any(peak <= 0 for peak in ranks):
                    raise RuntimeError('missing per-rank process memory samples; reference is incomplete')
                write(out/'memory-gpus.json', memory.gpu_identity)
                write(out/'memory-ranks.json',ranks)
                runs.append(dict(side=side,parity=result,recordings=recordings,memory=ranks))
                if side=='upstream':
                    write(out/'reference-identity.json',identity)
                    write(out/'done.json',dict(pin=self.report.get('upstream_revision',PIN),key=key,
                        identity_sha256=reference_identity.digest(identity)))
                    if cached.exists(): shutil.rmtree(cached)
                    shutil.copytree(out,cached)
        if reference_only:
            self.check(root.name+'/upstream-reference', True, indices=list(indices),
                       cache_key=key, launches=len(runs))
            return
        bases = [r for r in runs if r['side'] in ('base','upstream')]
        candidates = [r for r in runs if r['side']=='candidate']
        passed, details = parity_references([r['parity'] for r in bases] if len(bases)>1 else [bases[0]['parity']]*2,
                                 [r['parity'] for r in candidates],profile['spread'] or vs,
                                 self.a.logprob_tol if vs else 0.)
        rate_details = {}
        if rate_mode:
            references = [r['parity'] for r in bases]
            cache, rates = cached_upstream_rates(self.a.root/'upstream-cache'/f'{name}-tp{tp}-{key}',
                                                 references, self.a.logprob_tol)
            passed, prompts = parity_pass_rates(references, [r['parity'] for r in candidates],
                                                self.a.logprob_tol, rates)
            rate_details = dict(prompts=prompts, upstream_rates_cache=str(cache),
                                criterion='candidate-pass-rate >= upstream-leave-one-out')
        informative = profile.get('parity_informational', False)
        self.check(root.name+'/tokens-logprobs',passed or informative,reference_launches=len(bases),
                   candidate_repeats=len(candidates),fields=details, informative=informative,
                   observed_passed=passed, **rate_details)
        comparisons = quick_performance(bases,candidates)
        self.check(root.name+'/performance',all(v['passed'] for v in comparisons.values()),
            comparisons=comparisons,ratios={k:v['ratio'] for k,v in comparisons.items()},
            regressions=[k for k,v in comparisons.items() if not v['passed']])
        comparisons = {}
        for rank,g in enumerate(gpus):
            verdict = quick_verdict([r['memory'][rank] for r in candidates],[r['memory'][rank] for r in bases],peak=True)
            if vs: verdict['passed'] = verdict['ratio'] <= self.a.memory_tol
            comparisons[f'rank{rank}'] = verdict
        self.check(root.name+'/peak-memory',all(v['passed'] for v in comparisons.values()),comparisons=comparisons)

    def run(self):
        started = time.monotonic()
        if getattr(self.a, 'upstream_only', False):
            return self.collect_upstream(started)
        quick = getattr(self.a,'quick',False)
        vs = getattr(self.a,'vs_upstream',False)
        self.report['mode'] = 'vs-upstream' if vs else 'quick' if quick else 'full'
        profiles=self.profiles
        if not self.a.models or len(set(self.a.models.split(',')))!=len(self.a.models.split(',')):
            raise ValueError('model list must be nonempty and unique')
        for name in self.a.models.split(','):
            profile=profiles[name]
            if not Path(profile['model']).is_dir(): raise ValueError('missing checkpoint: '+profile['model'])
            for tp in ([self.a.tp] if self.a.tp else profile['tp']):
                if tp not in profile['tp'] or tp>len(self.a.gpus): raise ValueError('unsupported TP or too few GPUs')
        for check in ((['build/candidate','cpu'] if vs else ['build/base','build/candidate','cpu']) + ([] if quick else ['shared-code-count'])):
            self.checks[check]=dict(status='FAIL',reason='not run')
        for name in self.a.models.split(','):
            for tp in ([self.a.tp] if self.a.tp else profiles[name]['tp']):
                checks=['tokens-logprobs','performance','perf-vs-upstream','peak-memory','http-traffic']
                if quick: checks=['tokens-logprobs','performance','peak-memory']
                if self.a.kernel_trace: checks.append('kernel-trace')
                for check in checks: self.checks[f'{name}-tp{tp}/{check}']=dict(status='FAIL',reason='not run')
        self.save()
        if quick: wait_for_load(self.out/'host-load-initial.json')
        sides=[('candidate',self.a.candidate)] if vs else [('base',self.a.base),('candidate',self.a.candidate)]
        trees={side:self.prepare(side,ref) for side,ref in sides}
        tests={side:self.cpu(side,tree) for side,tree in trees.items()}
        regressions=([k for k,v in tests['candidate'].items() if v=='failed'] if vs else cpu_regressions(tests['base'],tests['candidate']))
        self.check('cpu',not regressions,regressions=regressions,counts={s:{k:list(t.values()).count(k) for k in ('passed','failed','skipped')} for s,t in tests.items()})
        if not quick:
            counts=[]
            for side,tree in trees.items():
                p=load_module('policy_'+side,self.a.repo/'tests/runtime/shared_code_policy_test.py')
                p.ROOT=tree
                policy=json.loads((trees['base']/'tests/runtime/shared_code_policy.json').read_text())
                counts.append(sum(p.counts(set(policy.get('registries',{}))).values()))
            self.check('shared-code-count',counts[1]<=counts[0],base=counts[0],candidate=counts[1])
        self.reference_identity()
        profiles=self.profiles
        for name in self.a.models.split(','):
            profile=profiles[name]
            for tp in ([self.a.tp] if self.a.tp else profile['tp']):
                if tp not in profile['tp'] or tp>len(self.a.gpus): raise ValueError('unsupported TP or too few GPUs')
                with claim(self.a.claims,self.a.gpus,self.a.owner,pick=getattr(self.a,'any_gpus',0),
                           allowed_gpus=getattr(self.a,'allowed_gpus',None),
                           priority_dir=getattr(self.a,'priority_dir',None)) as verify_claim:
                    self.verify_claim = verify_claim
                    if getattr(self.a,'any_gpus',0):
                        self.a.gpus = list(verify_claim.gpus)
                        if getattr(self.a,'auto_cpus',False): self.a.cpus = gpu_cpus(self.a.gpus, self.a.server_half)
                        global GATE_CPUS; GATE_CPUS = self.a.cpus
                        print(f'claimed GPUs {self.a.gpus}, server CPUs {self.a.cpus}', flush=True)
                    (self.quick_model if quick else self.model)(name,profile,tp,trees)
        self.report['elapsed_seconds'] = time.monotonic() - started
        self.report['complete'] = True
        self.save()
        return int(self.report['status']!='PASS')

    def collect_upstream(self, started):
        """Populate disjoint cache ranges without building or running native code."""
        self.report['mode'] = 'upstream-reference-only'
        self.reference_identity()
        names = self.a.models.split(',')
        if not names or len(set(names)) != len(names): raise ValueError('model list must be nonempty and unique')
        for name in names:
            profile = self.profiles[name]
            upstream_indices(self.a.upstream_launches or profile.get('upstream_launches',2),
                             self.a.upstream_start,self.a.upstream_stop)
            if not Path(profile['model']).is_dir(): raise ValueError('missing checkpoint: '+profile['model'])
            for tp in ([self.a.tp] if self.a.tp else profile['tp']):
                if tp not in profile['tp'] or tp > len(self.a.gpus): raise ValueError('unsupported TP or too few GPUs')
                with claim(self.a.claims,self.a.gpus,self.a.owner,pick=self.a.any_gpus,
                           allowed_gpus=getattr(self.a,'allowed_gpus',None),
                           priority_dir=getattr(self.a,'priority_dir',None)) as verify:
                    self.verify_claim = verify
                    self.a.gpus = list(verify.gpus)
                    if self.a.auto_cpus: self.a.cpus = gpu_cpus(self.a.gpus,self.a.server_half)
                    global GATE_CPUS; GATE_CPUS = self.a.cpus
                    self.quick_model(name,profile,tp,{'candidate':self.a.repo})
        self.report.update(complete=True,elapsed_seconds=time.monotonic()-started)
        self.save()
        return int(self.report['status'] != 'PASS')

def gpu_cpus(gpus, server_half):
    """Eight server cores per GPU inside the host's server half."""
    if any(g < 0 or server_half[0]+8*g+8 > server_half[1] for g in gpus):
        raise ValueError('GPU CPU affinity exceeds the host profile server_cpu_range')
    return ','.join(f'{server_half[0]+8*g}-{server_half[0]+8*g+7}' for g in sorted(gpus))

def host_resources(args, deployment):
    """Resolve deployment limits before creating files, changing affinity or claiming GPUs."""
    args.allowed_gpus = deployment.get('allowed_gpus')
    if args.allowed_gpus is not None:
        allowed = set(args.allowed_gpus)
        if (args.any_gpus > len(allowed) or
                (not args.any_gpus and not set(args.gpus) <= allowed)):
            raise ValueError('requested GPUs exceed the host profile allowed_gpus')
    args.server_half = tuple(deployment.get('server_cpu_range', (64,128)))
    args.auto_cpus = args.cpus is None
    if args.auto_cpus:
        args.cpus = (f'{args.server_half[0]}-{args.server_half[1]-1}' if args.any_gpus
                     else gpu_cpus(args.gpus, args.server_half))
    if args.build_cpus is None:
        args.build_cpus = deployment.get('build_cpus', '0-63')
    if args.claims is None:
        args.claims = Path(deployment.get('claims', Path.home()/'gpu-claims.txt')).expanduser()
    if args.priority_dir is None:
        args.priority_dir = Path(deployment.get('priority_dir', Path.home()/'gate/priority')).expanduser()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for flag in ('models','gpus','out'): p.add_argument('--'+flag,required=True)
    p.add_argument('--candidate')
    p.add_argument('--base')
    p.add_argument('--slot',help='Persistent incremental build tree name for the candidate (one per queue)')
    p.add_argument('--slot-seed',help='Existing built tree to adopt as the slot on first use')
    p.add_argument('--vs-upstream',action='store_true',help='Candidate only, compared to cached pinned-upstream runs')
    p.add_argument('--upstream-only',action='store_true',help='Collect cached upstream references; never build or run native code')
    p.add_argument('--upstream-start',type=int,default=0,help='First reference cache index (inclusive, upstream-only)')
    p.add_argument('--upstream-stop',type=int,help='Last reference cache index (exclusive, upstream-only)')
    p.add_argument('--upstream-launches',type=int,help='Independent cached upstream launches (DeepSeek/GLM default 10, other profiles 2)')
    p.add_argument('--candidate-repeats',type=int,help='Independent candidate launches in --vs-upstream (DeepSeek/GLM default 3, others 1)')
    p.add_argument('--logprob-tol',type=float,default=0.05)
    p.add_argument('--memory-tol',type=float,default=1.05)
    p.add_argument('--startup-timeout',type=float,default=1800,
                   help='Server readiness timeout in seconds, including cold upstream compilation (default: 1800)')
    p.add_argument('--repo',type=Path,default=(HERE/'repo' if (HERE/'repo').is_dir() else HERE.parents[1]))
    p.add_argument('--root',type=Path,default=Path.home()/'gate')
    p.add_argument('--toolchain',type=Path,default=Path.home()/'ds41/toolchain')
    p.add_argument('--build-venv', type=Path, help='Build/compile-sidecar environment; defaults to --upstream-venv')
    p.add_argument('--upstream-venv',type=Path,default=Path.home()/f'ds41/upstream-{PIN[:9]}-venv')
    p.add_argument('--upstream-revision', default=PIN, help='Explicit oracle revision; defaults to the production pin')
    p.add_argument('--upstream-tree-manifest', type=Path, help='git ls-tree -r of the explicit oracle revision for an archive')
    p.add_argument('--upstream-source',type=Path,default=Path.home()/f'ds41/sglang-{PIN[:9]}')
    p.add_argument('--profiles',type=Path,default=HERE/'profiles.json')
    p.add_argument('--exact-profiles',action='store_true',help='Use profiles.json as written, without the host profile\'s models and profiles overrides')
    p.add_argument('--hosts',type=Path,default=HERE/'hosts.json',help='Deployment resource and checkpoint locations')
    p.add_argument('--claims',type=Path,help='exclusive claims file; default from host profile')
    p.add_argument('--priority-dir',type=Path,help='waiting gate priority files; default from host profile')
    p.add_argument('--owner',default='codex-gate'); p.add_argument('--cpus',default=None,help='server cores; default: 8 cores per GPU inside the host profile server_cpu_range'); p.add_argument('--build-cpus',default=None,help='cores for builds and CPU ctest; default from host profile, separate from measured servers')
    p.add_argument('--port',type=int,default=31940); p.add_argument('--tp',type=int)
    p.add_argument('--host-profile',default='h100-node-a',help='Profile in --hosts (default: h100-node-a)')
    p.add_argument('--build-preset',help='CMake configure preset; default from host profile')
    p.add_argument('--quick',action='store_true',help='Native-only short regression check')
    p.add_argument('--windows',type=int,default=2,help='Complete ABBA windows; default two')
    p.add_argument('--repeats',type=int,default=1,help='Minimum repetitions per ABBA cell; raised to at least 50 requests')
    p.add_argument('--kernel-trace',action='store_true'); p.add_argument('--nsys',default='nsys')
    a=p.parse_args()
    if not math.isfinite(a.startup_timeout) or a.startup_timeout <= 0:
        p.error('--startup-timeout must be finite and positive')
    a.out=Path(a.out).expanduser()
    a.any_gpus=int(a.gpus.split(':')[1]) if a.gpus.startswith('any:') else 0
    a.gpus=list(range(a.any_gpus)) if a.any_gpus else list(map(int,a.gpus.split(',')))
    try: host_resources(a, json.loads(a.hosts.read_text())[a.host_profile])
    except (ValueError, KeyError, OSError) as error: p.error(str(error))
    global GATE_CPUS; GATE_CPUS = a.cpus
    if not a.gpus or len(set(a.gpus))!=len(a.gpus): p.error('GPU list must be nonempty and unique')
    if a.upstream_launches is not None and a.upstream_launches < 2: p.error('--upstream-launches must be at least two')
    if not a.upstream_only and not a.candidate: p.error('--candidate is required unless --upstream-only')
    if a.upstream_only and a.vs_upstream: p.error('--upstream-only and --vs-upstream are mutually exclusive')
    if not a.upstream_only and (a.upstream_start or a.upstream_stop is not None): p.error('reference ranges require --upstream-only')
    if a.candidate_repeats is not None and a.candidate_repeats < 1: p.error('--candidate-repeats must be positive')
    if a.candidate_repeats is not None and not a.vs_upstream: p.error('--candidate-repeats requires --vs-upstream')
    if a.upstream_only or a.vs_upstream: a.quick=True
    elif not a.base: p.error('--base is required unless --vs-upstream')
    if a.quick and a.kernel_trace: p.error('--quick cannot include --kernel-trace')
    if a.windows <= 0: p.error('--windows must be positive')
    if a.repeats <= 0: p.error('--repeats must be positive')
    if hasattr(os,'sched_setaffinity'):
        cores=set()
        for part in a.cpus.split(','):
            ends=list(map(int,part.split('-'))); cores.update(range(ends[0],ends[-1]+1))
        os.sched_setaffinity(0,cores)
    g=Gate(a)
    def interrupted(signum,frame): raise RuntimeError(f'interrupted by signal {signum}')
    signal.signal(signal.SIGTERM,interrupted)
    try: return g.run()
    except (Exception,KeyboardInterrupt) as error:
        g.check('execution',False,error=str(error)); raise

if __name__=='__main__': sys.exit(main())
