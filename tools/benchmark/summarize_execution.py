#!/usr/bin/env python3
"""Join every production forward to frozen HTTP request IDs without guessing batches."""
from collections import Counter
import math
import statistics


def quantiles(values):
    if not values or any(not math.isfinite(x) or x<0 for x in values):
        raise ValueError('missing or invalid latency observations')
    values=sorted(values)
    def at(p):
        x=p*(len(values)-1);lo=int(x);hi=min(lo+1,len(values)-1)
        return values[lo]+(values[hi]-values[lo])*(x-lo)
    return {f'p{p}':at(p/100) for p in (50,90,95,99)}


def summarize(trace, http, ranks, engine):
    """`ranks` is one complete ordered forward-record list per observed rank.

    Native records all ranks' allocator peaks on the root, SGLang emits one
    file per rank. GPU-globaltimer forward spans are separate from HTTP latencies.
    Missing request identity, queueing, rank data or mixed timed/warmup batches
    makes the result unqualified; no concurrency label fills those gaps.
    """
    ids={rid for event in trace['events'] for rid in
         (event['payload']['rid'] if isinstance(event['payload']['rid'],list) else [event['payload']['rid']])}
    errors=[]
    if http['failures']:errors.append('HTTP failures')
    if http['completed_requests']<1000:errors.append('fewer than 1000 completed requests')
    if not ranks or any(not rank for rank in ranks):raise ValueError('missing rank forward observations')
    selected=[]
    for rank in ranks:
        if any(b['sequence']!=a['sequence']+1 for a,b in zip(rank,rank[1:])):errors.append('forward sequence gap')
        matches=[]
        for record in rank:
            observed=set(record.get('request_ids') or [])
            if observed&ids:
                if observed-ids:errors.append('forward mixed timed and other requests')
                matches.append(record)
        if not matches:errors.append('no identified timed forwards')
        selected.append(matches)
    if not selected[0]:return dict(errors=errors,optimization_evidence={},metrics={},
        queue_seconds=[],cache_hits={},actual_batch_histogram=[],performance_qualified=False)
    root=selected[0]
    if engine!='native':
        profiles=[r.get('autotune_profiles') for rank in selected for r in rank]
        if any(value is None for value in profiles):errors.append('missing autotune profiling observations')
        if any(value for value in profiles):errors.append('autotuning occurred during measured forwards')
    if any(r.get('timing_backend')!='flashinfer_globaltimer' for rank in selected for r in rank):
        errors.append('unvalidated timing backend')
    if any(r.get('memory_scope')!='forward_allocator_peak' for rank in selected for r in rank):
        errors.append('per-forward allocator peak scope is missing')
    if any(not math.isfinite(r['forward_ms']) or r['forward_ms'] <= 0 for rank in selected for r in rank):
        errors.append('non-positive or non-finite forward timing')
    histogram=Counter((r['mode'],r['real_batch'],r['padded_batch'],r.get('padded_tokens',r['padded_batch'])) for r in root)
    durations={mode:sum(r['forward_ms'] for r in root if r['mode']==mode)/1000 for mode in ('prefill','decode')}
    token_counts={mode:sum((r.get('real_tokens') or sum(r.get('extend_lengths',[]))) if mode=='prefill' else r['real_batch']
                          for r in root if r['mode']==mode) for mode in durations}
    requests={}
    for r in root:
        for i,rid in enumerate(r['request_ids']):
            item=requests.setdefault(rid,{})
            if 'queue_seconds' in r:item.setdefault('queue_seconds',r['queue_seconds'][i])
            if 'cached_tokens' in r:item['cached_tokens']=max(item.get('cached_tokens',0),r['cached_tokens'][i])
    for row in http['requests']:
        event=next(e for e in trace['events'] if e['id']==row['event_id'])
        rid=event['payload']['rid'];rid=rid[row['index']] if isinstance(rid,list) else rid
        item=requests.setdefault(rid,{})
        meta=row['meta_info']
        for src,dst in [('queue_time','queue_seconds'),('cached_tokens','cached_tokens')]:
            if src in meta:
                if src=='queue_time':
                    item.setdefault(dst,meta[src]);item['reported_queue_seconds']=meta[src]
                else:item[dst]=meta[src]
    if set(requests)!=ids:errors.append('request observation set differs')
    if any('queue_seconds' not in row or 'cached_tokens' not in row for row in requests.values()):errors.append('missing queue/cache observations')
    if engine=='native':
        peaks=[max(r['peak_allocated_bytes_per_rank'][i] for r in root) for i in range(len(root[0]['peak_allocated_bytes_per_rank']))]
    else:
        peaks=[max(r['peak_allocated_bytes'] for r in rank) if rank else 0 for rank in selected]
        if any([(r['mode'],r['request_ids'],r['real_batch'],r['padded_batch']) for r in rank]!=
               [(r['mode'],r['request_ids'],r['real_batch'],r['padded_batch']) for r in root] for rank in selected[1:]):
            errors.append('TP ranks observed different forwards')
    replays={mode:sum(r.get('cuda_graph_replays',r.get('piecewise_replays',0)) if mode=='prefill' else
                     r.get('cuda_graph_replays',int(r.get('graph_replay',False))) for r in root if r['mode']==mode) for mode in durations}
    collectives=sum(sum(r.get('optimized_collectives',{}).values())+r.get('collective_launches',0)+r.get('collective_graph_nodes_replayed',0) for r in root)
    collective_backends=Counter()
    for row in root:
        collective_backends.update(row.get('optimized_collectives',{}))
        native_calls=row.get('collective_launches',0)+row.get('collective_graph_nodes_replayed',0)
        if native_calls:collective_backends[row.get('configured_collective_backend','unrecorded')]+=native_calls
    metrics=dict(peak_gpu_bytes_per_rank=peaks,
                 ttft=quantiles([r['ttft_seconds'] for r in http['requests']]),
                 e2e=quantiles([r['e2e_seconds'] for r in http['requests']]),
                 itl=quantiles([t for r in http['requests'] for t in r['itl_seconds']]))
    if http.get('wall_seconds') and http['wall_seconds']>0:
        metrics['requests_per_second']=http['completed_requests']/http['wall_seconds']
        metrics['output_tokens_per_second']=http['completed_output_tokens']/http['wall_seconds']
    else:errors.append('missing HTTP wall-clock throughput interval')
    for mode in durations:
        if durations[mode]<=0:errors.append(f'missing {mode} timing')
        else:metrics[f'{mode}_forward_tokens_per_second']=token_counts[mode]/durations[mode]
    prompt_tokens=0
    for event in trace['events']:
        inputs=event['payload']['input_ids']
        prompt_tokens+=sum(map(len,inputs)) if inputs and isinstance(inputs[0],list) else len(inputs)
    cached=sum(r.get('cached_tokens',0) for r in requests.values())
    if prompt_tokens<=0 or not 0<=cached<=prompt_tokens:errors.append('invalid cache-hit denominator or count')
    return dict(errors=errors,metrics=metrics,memory_scope='maximum allocator peak across identified forwards in this cell',actual_batch_histogram=[dict(mode=k[0],real_batch=k[1],padded_batch=k[2],padded_tokens=k[3],forwards=v) for k,v in sorted(histogram.items())],
        queue_seconds=[r['queue_seconds'] for r in requests.values() if 'queue_seconds' in r],
        cache_hits={rid:r.get('cached_tokens') for rid,r in requests.items()},
        cache_hit_rates=dict(tokens=cached/prompt_tokens if prompt_tokens else None,
            requests=sum(r.get('cached_tokens',0)>0 for r in requests.values())/len(ids),
            requested_prompt_tokens=prompt_tokens),
        forward_seconds=durations,optimization_evidence=dict(prefill_replays=replays['prefill'],decode_replays=replays['decode'],
            optimized_collectives=collectives,collective_backend_calls=dict(collective_backends),cache_hit_tokens=cached),
        coalesced_http_tokens=sum(r['coalesced_tokens'] for r in http['requests']),performance_qualified=False)
