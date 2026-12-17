#!/usr/bin/env python3
"""Freeze arrivals and corpus references; payload expansion is deterministic.

The calibration is an immutable, separately recorded pinned-reference service
latency. Nominal concurrency defines offered load, not actual server batches.
Explicit-batch traces offer one batch per calibrated batch service interval.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random


def make_trace(corpus_sha256, suite, size, input_tokens, output_tokens, cache,
               service_seconds, calibration_sha256, completions=1000, seed=104729):
    if suite not in ('http-batch','http-trace') or cache not in ('miss','repeated','shared-prefix'):
        raise ValueError('invalid suite or cache workload')
    if min(size,input_tokens,output_tokens,completions)<=0 or not math.isfinite(service_seconds) or service_seconds<=0:
        raise ValueError('positive dimensions and calibration latency are required')
    batch=size if suite=='http-batch' else 1
    count=math.ceil(completions/batch)
    period=service_seconds if suite=='http-batch' else service_seconds/size
    rng=random.Random(seed)
    events=[]
    arrival=0.0
    for event in range(count):
        events.append(dict(id=f'{event:06d}',arrival_s=arrival,
                           corpus_rows=list(range(event*batch,(event+1)*batch))))
        # Frozen bounded jitter avoids phase locking to decode intervals.
        arrival+=period*rng.uniform(.8,1.2)
    return dict(schema=2,corpus_sha256=corpus_sha256,suite=suite,size=size,
                input_tokens=input_tokens,output_tokens=output_tokens,cache=cache,
                calibration_sha256=calibration_sha256,service_seconds=service_seconds,
                seed=seed,minimum_completions=completions,events=events)


def materialize(trace, rows):
    from freeze_token_corpus import workload_prompt
    events=[]
    for event in trace['events']:
        prompts=[workload_prompt(rows,index,trace['input_tokens'],trace['cache'],trace['size'])
                 for index in event['corpus_rows']]
        rids=[f'qvac-{event["id"]}-{i}' for i in range(len(prompts))]
        payload=dict(rid=rids if trace['suite']=='http-batch' else rids[0],input_ids=prompts if trace['suite']=='http-batch' else prompts[0],
                     sampling_params=dict(temperature=0,ignore_eos=True,max_new_tokens=trace['output_tokens']),
                     stream=True,return_logprob=True,logprob_start_len=-1)
        events.append(dict(id=event['id'],arrival_s=event['arrival_s'],payload=payload))
    return events


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--corpus-manifest',type=Path,required=True)
    p.add_argument('--calibration',type=Path,required=True)
    p.add_argument('--suite',choices=['http-batch','http-trace'],required=True)
    p.add_argument('--size',type=int,required=True)
    p.add_argument('--input-tokens',type=int,required=True)
    p.add_argument('--output-tokens',type=int,required=True)
    p.add_argument('--cache',choices=['miss','repeated','shared-prefix'],required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    corpus=json.loads(a.corpus_manifest.read_text())
    raw=a.calibration.read_bytes();calibration=json.loads(raw)
    for key in ('command','revision','service_seconds','raw_files'):
        if not calibration.get(key): raise ValueError(f'missing calibration provenance: {key}')
    trace=make_trace(corpus['corpus_sha256'],a.suite,a.size,a.input_tokens,a.output_tokens,a.cache,
                     calibration['service_seconds'],hashlib.sha256(raw).hexdigest())
    if corpus['rows'] <= max(i for e in trace['events'] for i in e['corpus_rows']):
        raise ValueError('insufficient corpus rows')
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('x') as f: json.dump(trace,f,sort_keys=True,separators=(',',':'))
    print(hashlib.sha256(a.output.read_bytes()).hexdigest())


if __name__=='__main__': main()
