"""Untimed ordinary requests covering every admitted decode batch size.

Capture does not necessarily invoke a graph runner's replay-input copies.
Exercise those paths before measurement without patching the server, forcing
its scheduler, or assuming an explicit HTTP batch becomes one model batch.
The normal execution traces retain the actual shapes selected by the server.
"""
import hashlib
import json
from pathlib import Path
import time
import urllib.request

from evidence_contract import validate_warmup


def post(url,path,payload,timeout):
    raw=None if payload is None else json.dumps(payload).encode()
    request=urllib.request.Request(url+path,data=raw,method='POST',
                                   headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(request,timeout=timeout) as response:
        data=response.read()
    try:return json.loads(data)
    except ValueError:return data.decode()


def warmup(url,corpus,max_requests,prompt_tokens,output,timeout,flush_fn=None):
    flush_fn=flush_fn or (lambda endpoint:post(endpoint,'/flush_cache',None,timeout))
    output=Path(output)
    if output.exists():
        result=json.loads((output/'result.json').read_text())
        if result.get('status')!='pass':raise RuntimeError('previous graph-shape warmup failed; not retried')
        if result['max_requests']!=max_requests or result['prompt_tokens']!=prompt_tokens:
            raise ValueError('graph-shape warmup configuration changed')
        return result
    if min(max_requests,prompt_tokens)<=0 or len(corpus)<max_requests:
        raise ValueError('invalid warmup dimensions or insufficient corpus')
    prompts=[row['input_ids'][:prompt_tokens] for row in corpus[:max_requests]]
    if any(len(row)!=prompt_tokens for row in prompts):raise ValueError('warmup corpus rows too short')
    output.mkdir(parents=True,exist_ok=False)
    began=time.monotonic();result=dict(status='fail',max_requests=max_requests,prompt_tokens=prompt_tokens,
        output_tokens=2,completed_cases=0,scope='untimed HTTP startup; actual batches remain scheduler-selected')
    try:
        with (output/'requests.jsonl').open('x') as log:
            for size in range(1,max_requests+1):
                flush_fn(url)
                payload=dict(rid=[f'graph-shape-warmup-{size}-{i}' for i in range(size)],
                    input_ids=prompts[:size],sampling_params=dict(temperature=0,ignore_eos=True,max_new_tokens=2),
                    return_logprob=True,logprob_start_len=-1,stream=False)
                started=time.time()
                response=post(url,'/generate',payload,timeout)
                log.write(json.dumps(dict(batch=size,started_unix=started,finished_unix=time.time(),
                    request=payload,response=response))+'\n');log.flush()
                validate_warmup(response,size,2)
                result['completed_cases']+=1
        flush_fn(url)
        result['status']='pass'
    except BaseException as error:
        result['error']=repr(error)
        raise
    finally:
        result['seconds']=time.monotonic()-began
        path=output/'requests.jsonl'
        if path.is_file():result['requests_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
        with (output/'result.json').open('x') as f:json.dump(result,f,indent=2)
    return result
