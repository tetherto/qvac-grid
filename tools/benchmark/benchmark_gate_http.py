"""Normal-text production HTTP mode for benchmark_gate (both runtimes)."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import statistics
import struct
import threading
import time
import urllib.request


def quantiles(values):
    ordered = sorted(values)
    if not ordered: raise ValueError('missing latency observations')
    def percentile(p):
        at = (len(ordered)-1)*p
        low = int(at)
        return ordered[low] + (ordered[min(low+1,len(ordered)-1)]-ordered[low])*(at-low)
    return {f'p{p}':percentile(p/100) for p in (50,95,99)}


def digest(tokens):
    return hashlib.sha256(struct.pack('<'+'I'*len(tokens),*tokens)).hexdigest()


def request(url, prompt, outputs, barrier):
    payload = dict(input_ids=prompt, sampling_params=dict(temperature=0,
        max_new_tokens=outputs, ignore_eos=True), stream=True)
    barrier.wait()
    start = time.perf_counter()
    events=[]; ids=[]; times=[]; final={}
    req=urllib.request.Request(url+'/generate',data=json.dumps(payload).encode(),
                              headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(req,timeout=3600) as response:
        for line in response:
            if not line.startswith(b'data:'): continue
            body=line[5:].strip()
            if not body or body==b'[DONE]':continue
            elapsed=time.perf_counter()-start
            event=json.loads(body)
            if 'error' in event:raise RuntimeError(event)
            current=event.get('output_ids') or [r[1] for r in event.get('meta_info',{}).get('output_token_logprobs',[])]
            if len(current)<len(ids):raise ValueError('non-cumulative token IDs')
            emitted = current[len(ids):]
            times.extend([elapsed]*len(emitted));ids=current
            events.append(dict(seconds=elapsed, output_ids=emitted,
                               finish_reason=event.get('meta_info',{}).get('finish_reason')))
            final=event
    end=time.perf_counter()-start
    if len(ids)!=outputs or not times:
        raise ValueError(f'expected {outputs} output tokens, got {len(ids)}')
    intervals=[b-a for a,b in zip(times,times[1:])]
    return dict(prompt_sha256=digest(prompt),output_ids=ids,output_sha256=digest(ids),
                ttft_seconds=times[0],e2e_seconds=end,
                decode_seconds=times[-1]-times[0],intervals_seconds=intervals,
                finish_reason=final.get('meta_info',{}).get('finish_reason'),events=events)


def run(args, flush):
    raw=json.loads(args.prompt_token_file.read_text())
    tokens=raw.get('input_ids',raw.get('tokens')) if isinstance(raw,dict) else raw
    if not isinstance(tokens,list) or any(not isinstance(t,int) for t in tokens):
        raise ValueError('prompt-token-file must contain token IDs')
    required=args.prompt_tokens+(args.concurrency-1)*args.prompt_stride
    if len(tokens)<required:raise ValueError(f'corpus needs at least {required} tokens')
    prompts=[tokens[i*args.prompt_stride:i*args.prompt_stride+args.prompt_tokens]
             for i in range(args.concurrency)]
    runs=[]
    for repeat in range(args.repeats+1):
        flush(args.url)
        barrier=threading.Barrier(args.concurrency)
        started=time.perf_counter()
        with ThreadPoolExecutor(args.concurrency) as pool:
            rows=list(pool.map(lambda prompt:request(args.url,prompt,args.generated_tokens,barrier),prompts))
        elapsed=time.perf_counter()-started
        if repeat:runs.append(dict(wall_seconds=elapsed,requests=rows))
    rows=[row for run in runs for row in run['requests']]
    itl=[v for row in rows for v in row['intervals_seconds']]
    metrics=dict(
        median_prefill_tokens_per_second=statistics.median(args.prompt_tokens/r['ttft_seconds'] for r in rows),
        median_decode_tokens_per_second=statistics.median((args.generated_tokens-1)/r['decode_seconds'] for r in rows),
        median_ttft_seconds=statistics.median(r['ttft_seconds'] for r in rows),
        median_inter_token_latency_seconds=statistics.median(itl),
        median_total_seconds=statistics.median(r['e2e_seconds'] for r in rows),
        aggregate_output_tokens_per_second=sum(len(r['output_ids']) for r in rows)/sum(r['wall_seconds'] for r in runs),
        ttft=quantiles([r['ttft_seconds'] for r in rows]),itl=quantiles(itl),e2e=quantiles([r['e2e_seconds'] for r in rows]))
    return dict(url=args.url,runs=runs,metrics=metrics,
        latency_scope='production HTTP; includes frontend and scheduling costs',
        prompt_sha256=[digest(p) for p in prompts],correctness=dict(passed=True,
        output_sha256=[[r['output_sha256'] for r in run['requests']] for run in runs]))


def compare(report, baseline_path):
    if not baseline_path:return dict(passed=report['correctness']['passed'],qualification='reference only')
    baseline=json.loads(Path(baseline_path).read_text())
    fields=('prompt_tokens','generated_tokens','sampling','ignore_eos','warmups','measured_repeats','concurrency')
    if any(report['workload'][k]!=baseline['workload'][k] for k in fields) or report['prompt_sha256']!=baseline['prompt_sha256']:
        raise ValueError('baseline workload does not match')
    def flatten(values,prefix=''):
        out={}
        for key,value in values.items():
            name=prefix+key
            if isinstance(value,dict):out.update(flatten(value,name+'.'))
            else:out[name]=value
        return out
    current=flatten(report['metrics']);previous=flatten(baseline['metrics'])
    ratios={k:current[k]/previous[k] for k in previous if previous[k]>0}
    regressions=[k for k,r in ratios.items() if (r<1 if 'tokens_per_second' in k else r>1)]
    observed=report['peak_gpu_memory_mib']; reference=baseline['peak_gpu_memory_mib']
    if not reference or observed.keys()!=reference.keys() or any(v<=0 for v in [*observed.values(),*reference.values()]):
        raise ValueError('missing per-GPU memory evidence')
    memory={k:observed[k]/v for k,v in reference.items()}
    regressions += ['peak_gpu_memory_mib.'+k for k,r in memory.items() if r>1]
    exact=(report['correctness']['passed'] and baseline['correctness']['passed'] and
           report['correctness']['output_sha256']==baseline['correctness']['output_sha256'])
    return dict(passed=exact and not regressions,exact_greedy_outputs=exact,
                native_to_baseline_ratios=ratios,peak_gpu_memory_ratios=memory,regressions=regressions)
