#!/usr/bin/env python3
"""Replay a frozen open-loop arrival trace through an unmodified HTTP server.

Events contain arrival_s and an ordinary /generate payload. Explicit batch
requests use lists of input_ids. Offered concurrency is a workload label;
actual server batches come from execution traces, never from that label.
Raw records are append-only; this runner does not retry failed requests.
"""
import argparse
import asyncio
import hashlib
import gzip
import importlib.metadata
import json
import math
from pathlib import Path
import time



async def execute(url, events, output, timeout):
    import aiohttp

    origin = time.perf_counter()
    lock = asyncio.Lock()
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=timeout),
                                    connector=aiohttp.TCPConnector(limit=0)) as session:
        async def request(event):
            await asyncio.sleep(max(0, origin + event['arrival_s'] - time.perf_counter()))
            sent = time.perf_counter()
            record = dict(event_id=event['id'], planned_arrival_s=event['arrival_s'],
                          actual_arrival_s=sent-origin, arrival_lag_s=sent-origin-event['arrival_s'],
                          request_sha256=hashlib.sha256(json.dumps(event['payload'], sort_keys=True).encode()).hexdigest(),
                          chunks=[], status='failed')
            inputs = event['payload']['input_ids']
            record['expected_requests'] = len(inputs) if inputs and isinstance(inputs[0], list) else 1
            sampling = event['payload']['sampling_params']
            record['expected_output_tokens'] = sampling['max_new_tokens'] if sampling.get('ignore_eos') else None
            try:
                async with session.post(url.rstrip('/') + '/generate', json=event['payload']) as response:
                    record['http_status'] = response.status
                    response.raise_for_status()
                    if event['payload'].get('stream'):
                        async for line in response.content:
                            if not line.startswith(b'data:'): continue
                            data = line[5:].strip()
                            if not data or data == b'[DONE]': continue
                            record['chunks'].append(dict(seconds=time.perf_counter()-sent, data=json.loads(data)))
                    else:
                        record['chunks'].append(dict(seconds=time.perf_counter()-sent, data=await response.json()))
                    record['status'] = 'completed'
            except Exception as error:
                record['error'] = repr(error)
            record['e2e_seconds'] = time.perf_counter() - sent
            async with lock:
                output.write(json.dumps(record) + '\n')
                output.flush()
        await asyncio.gather(*(request(event) for event in events))


def summarize(records):
    requests = []
    failures = []
    first_arrival=last_completion=None
    for record in records:
        if 'actual_arrival_s' in record:
            arrival=record['actual_arrival_s'];completion=arrival+record['e2e_seconds']
            first_arrival=arrival if first_arrival is None else min(first_arrival,arrival)
            last_completion=completion if last_completion is None else max(last_completion,completion)
        if record['status'] != 'completed':
            failures.append(record);continue
        per_index = {}
        for chunk in record['chunks']:
            data = chunk['data']
            items = data if isinstance(data, list) else [data]
            for default_index, item in enumerate(items):
                index = item.get('index', default_index)
                row = per_index.setdefault(index, {'output_ids': [], 'token_times': []})
                ids = item.get('output_ids') or [entry[1] for entry in
                    item.get('meta_info', {}).get('output_token_logprobs', [])]
                # Some SGLang versions omit token IDs unless requested. Do
                # not invent token boundaries from text or completion counts.
                if len(ids) < len(row['output_ids']): raise ValueError('non-cumulative output IDs')
                row['token_times'].extend([chunk['seconds']] * (len(ids)-len(row['output_ids'])))
                row['output_ids'] = ids
                row['meta_info'] = item.get('meta_info', {})
                if row['meta_info'].get('finish_reason') is not None:
                    row.setdefault('finished_seconds',chunk['seconds'])
        expected_count = record.get('expected_requests')
        expected_tokens = record.get('expected_output_tokens')
        if ((expected_count is not None and len(per_index) != expected_count) or
                not per_index or any(not row['output_ids'] or
                    (expected_tokens is not None and len(row['output_ids']) != expected_tokens)
                    for row in per_index.values())):
            failures.append(dict(event_id=record['event_id'], error='incomplete output despite successful HTTP status'))
            continue
        for index, row in per_index.items():
            row.update(event_id=record['event_id'], index=index,
                       e2e_seconds=row.get('finished_seconds',row['token_times'][-1]),
                       http_batch_e2e_seconds=record['e2e_seconds'],
                       completion_observation='finish_reason' if 'finished_seconds' in row else 'last_token')
            row['ttft_seconds'] = row['token_times'][0] if row['token_times'] else None
            row['itl_seconds'] = [b-a for a,b in zip(row['token_times'], row['token_times'][1:])]
            # Several tokens can arrive in one SSE chunk. Those timestamps
            # cannot establish a GPU token-latency distribution.
            row['coalesced_tokens'] = sum(x == 0 for x in row['itl_seconds'])
            row['mean_itl_seconds'] = ((row['token_times'][-1] - row['token_times'][0]) /
                                       (len(row['token_times']) - 1)) if len(row['token_times']) > 1 else None
            requests.append(row)
    return dict(completed_requests=len(requests), failures=failures, requests=requests,
                wall_seconds=last_completion-first_arrival if first_arrival is not None else None,
                completed_output_tokens=sum(len(r["output_ids"]) for r in requests),
                request_p99_eligible=len(requests) >= 1000 and not failures,
                warning='HTTP concurrency does not establish batch equality; coalesced SSE tokens do not provide individual token timings')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--url', required=True)
    p.add_argument('--trace', type=Path, required=True)
    p.add_argument('--corpus', type=Path, help='frozen token JSONL for schema-2 traces')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--timeout', type=float, default=7200)
    a = p.parse_args()
    raw = a.trace.read_bytes()
    trace = json.loads(raw)
    if not trace['events']: raise ValueError('empty trace')
    if len({e['id'] for e in trace['events']}) != len(trace['events']): raise ValueError('duplicate event IDs')
    if any(not math.isfinite(e['arrival_s']) or e['arrival_s'] < 0 for e in trace['events']):
        raise ValueError('invalid arrival')
    if trace.get('schema') == 2:
        if a.corpus is None: raise ValueError('schema-2 trace requires --corpus')
        from freeze_http_trace import materialize
        corpus_hash = hashlib.sha256()
        rows = []
        with a.corpus.open('rb') as f:
            for line in f:
                corpus_hash.update(line)
                rows.append(json.loads(line))
        if corpus_hash.hexdigest() != trace['corpus_sha256']:
            raise ValueError('corpus hash differs from frozen arrival trace')
        trace['events'] = materialize(trace, rows)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    metadata = dict(trace_sha256=hashlib.sha256(raw).hexdigest(), argv={k: str(v) if isinstance(v, Path) else v for k,v in vars(a).items()},
                    aiohttp=importlib.metadata.version('aiohttp'), started_unix=time.time())
    with a.output.with_suffix('.metadata.json').open('x') as f: json.dump(metadata, f, indent=2)
    opener=gzip.open if a.output.suffix=='.gz' else open
    with opener(a.output,'xt') as output: asyncio.run(execute(a.url, trace['events'], output, a.timeout))
    def records():
        with opener(a.output,'rt') as raw:
            for line in raw:yield json.loads(line)
    with a.output.with_suffix('.summary.json').open('x') as f: json.dump(summarize(records()), f)

if __name__ == '__main__': main()
