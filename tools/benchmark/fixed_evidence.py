"""Aggregate actual fixed-runner observations; never substitute HTTP latencies."""
from collections import Counter,defaultdict
import hashlib
import json
import math
from pathlib import Path
from compare_fixed_shape import FIELDS,compare
from summarize_execution import quantiles


def read_rows(path):
    with Path(path).open() as f:return [json.loads(line) for line in f]


def native_allocation_errors(rows):
    startup=next((r for r in rows if r.get('kind')=='startup'),{})
    errors=[]
    for key in ('decode_graph_shared_pool','decode_graph_shared_leader_inputs',
                'weight_load_allocator_released'):
        if startup.get(key) is not True:errors.append('missing production allocation evidence: '+key)
    if startup.get('collective_workspace_tokens',0)<=0:
        errors.append('missing collective workspace capacity')
    iterations=[r for r in rows if r.get('kind')=='iteration']
    if not iterations or any(not r.get('peak_reserved_bytes_per_rank') for r in iterations):
        errors.append('missing allocator reserved-memory observations')
    return errors


def summarize(fixture, ranks, native):
    job=fixture['job'];steps=fixture['steps'];errors=[]
    warmups=job['warmups'];repetitions=job['repetitions']
    if job.get('diagnostic_only'):errors.append('diagnostic-only fixture')
    if not ranks:raise ValueError('missing fixed-runner records')
    if native:errors.extend(native_allocation_errors(ranks[0]))
    if not native:
        profiles=[r.get('autotune_profiles') for rank in ranks for r in rank
                  if 'step' in r and r['iteration']>=warmups]
        if any(value is None for value in profiles):errors.append('missing autotune profiling observations')
        if any(value for value in profiles):errors.append('autotuning occurred during measured forwards')
    stages=[r for r in ranks[0] if 'step' in r and r['iteration']>=warmups]
    by_iteration=defaultdict(list)
    for row in stages:by_iteration[row['iteration']].append(row)
    if set(by_iteration)!=set(range(warmups,warmups+repetitions)):errors.append('incomplete measured iterations')
    duration=defaultdict(float);tokens=defaultdict(int);ttft=[];itl=[];e2e=[]
    decode_replays=prefill_replays=collectives=0
    collective_backends=Counter()
    for iteration,rows in by_iteration.items():
        if [r['step'] for r in rows]!=list(range(len(steps))):errors.append('missing or reordered fixed forwards')
        prefill=total=0.
        for row in rows:
            step=steps[row['step']]
            ms=row['forward_ms']
            if row.get('timing_backend')!='flashinfer_globaltimer':errors.append('unvalidated timing backend')
            if not math.isfinite(ms) or ms<=0:errors.append('invalid forward timing');continue
            if step['seed_prefix']:continue
            mode='decode' if step['decode'] else 'prefill'
            duration[mode]+=ms/1000;total+=ms/1000
            tokens[mode]+=step['real_batch'] if step['decode'] else len(step['input_ids'])
            count=row.get('cuda_graph_replays',int(row.get('decode_replayed',False)) if step['decode'] else row.get('piecewise_replays',0))
            if step['decode']:itl.append(ms/1000);decode_replays+=count
            else:prefill+=ms/1000;prefill_replays+=count
            observed=row.get('optimized_collectives',0)
            collectives+=sum(observed.values()) if isinstance(observed,dict) else observed
            collective_backends.update(observed if isinstance(observed,dict) else
                {row.get('configured_collective_backend','unrecorded'):observed} if observed else {})
        ttft.append(prefill);e2e.append(total)
    for mode in ('prefill','decode'):
        if duration[mode]<=0:errors.append('missing '+mode+' duration')
    if native:
        records=[r for r in ranks[0] if r.get('kind')=='iteration' and r['iteration']>=warmups]
        peaks=[max(r['peak_allocated_bytes_per_rank'][i] for r in records) for i in range(len(records[0]['peak_allocated_bytes_per_rank']))] if records else []
    else:
        peaks=[]
        for rank in ranks:
            observed=[r for r in rank if r.get('kind')=='iteration' and r['iteration']>=warmups]
            peaks.append(max((r['peak_allocated_bytes'] for r in observed),default=0))
            other=[(r['iteration'],r['step'],r['shape_sha256']) for r in rank if 'step' in r]
            root=[(r['iteration'],r['step'],r['shape_sha256']) for r in ranks[0] if 'step' in r]
            if other!=root:errors.append('rank computational shapes differ')
    metrics=dict(peak_gpu_bytes_per_rank=peaks,ttft=quantiles(ttft),itl=quantiles(itl),e2e=quantiles(e2e))
    for mode in duration:
        if duration[mode]>0:metrics[mode+'_forward_tokens_per_second']=tokens[mode]/duration[mode]
    shape=[{key:step[key] for key in FIELDS} for step in steps]
    digest=lambda value:hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    return dict(errors=sorted(set(errors)),metrics=metrics,
        latency_scope='production model runner; excludes HTTP, scheduling and CPU input preparation',
        warmups=warmups,repetitions=repetitions,
        execution_shape=dict(token_ids_sha256=digest([s['input_ids'] for s in steps]),
            real_batch=[s['real_batch'] for s in steps],padded_batch=[s['padded_batch'] for s in steps],
            sequence_lengths=[s['sequence_lengths'] for s in steps],
            kv_layout_sha256=digest([{k:s[k] for k in ('prefix_lengths','out_cache_loc','state_slots')} for s in steps]),
            prefill_chunks=[s['extend_lengths'] for s in steps if not s['decode']],observed_sha256=digest(shape)),
        optimization_evidence=dict(prefill_replays=prefill_replays,decode_replays=decode_replays,
            optimized_collectives=collectives,collective_backend_calls=dict(collective_backends),
            resident_prefix_tokens=job.get('resident_prefix_tokens',0)*len(job['input_ids']),
            cache_evidence_kind='preloaded KV and recurrent state; radix lookup is tested over HTTP'))


def correctness(reference_path, fixture_path, rows, native):
    reference_path=Path(reference_path);fixture_path=Path(fixture_path)
    reference=json.loads(reference_path.read_text());fixture=json.loads(fixture_path.read_text())
    if native:
        result=compare(reference,rows)
        return dict(greedy_tokens='pass' if not any('greedy' in e for e in result['errors']) else 'fail',
                    logprobs='pass' if not any('logprob' in e or 'logits' in e for e in result['errors']) else 'fail',
                    sampling_distribution='unqualified',shape='pass' if not result['shape_errors'] else 'fail',
                    details=result)
    errors=[];tokens=lps=True
    if len(reference['steps'])!=len(fixture['steps']):errors.append('forward count differs');tokens=lps=False
    for a,b in zip(reference['steps'],fixture['steps']):
        for key in FIELDS + (('kv_indices_dtype',) if 'kv_indices_dtype' in a else ()):
            if a[key]!=b.get(key):errors.append('shape differs: '+key)
        tokens &= a['output_ids']==b['output_ids'];lps &= a['output_logprobs']==b['output_logprobs']
        if a.get('logits_file'):
            if not b.get('logits_file'):lps=False
            else:lps &= (reference_path.parent/a['logits_file']).read_bytes()==(fixture_path.parent/b['logits_file']).read_bytes()
    # Every repetition must reproduce its observed fixture, not just the first.
    for row in rows:
        if 'step' not in row:continue
        expected=reference['steps'][row['step']]
        tokens &= row['output_ids']==expected['output_ids'];lps &= row['output_logprobs']==expected['output_logprobs']
    return dict(greedy_tokens='pass' if tokens else 'fail',logprobs='pass' if lps else 'fail',
                sampling_distribution='unqualified',shape='pass' if not errors else 'fail',errors=errors)
