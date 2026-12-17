#!/usr/bin/env python3
"""Verify frozen host inputs and restore the explicitly recorded native server."""
import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import subprocess
import time
import urllib.request


def inspect(name):
    result=subprocess.run(['docker','inspect',name],capture_output=True,text=True)
    return json.loads(result.stdout)[0] if result.returncode==0 else None


def verify_inputs(configuration):
    for source in configuration['files']:
        h=hashlib.sha256()
        with Path(source['path']).open('rb') as f:
            for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
        if h.hexdigest()!=source['sha256']:raise ValueError('frozen input changed: '+source['path'])


def prepare(configuration,output):
    verify_inputs(configuration)
    state=inspect(configuration['restore_name'])
    if state and state['State']['Running']:
        subprocess.run(['docker','stop','--time','30',configuration['restore_name']],check=True)
    result=subprocess.run(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,process_name',
        '--format=csv,noheader,nounits'],capture_output=True,text=True,check=True)
    (output/'compute-processes.csv').write_text(result.stdout)
    active=[row for row in csv.reader(io.StringIO(result.stdout)) if row and row[0].strip() in configuration['device_uuids']]
    if active:raise RuntimeError('campaign GPUs are occupied: '+repr(active))


def restore(configuration,output):
    command=json.loads(Path(configuration['restore_argv']).read_text())
    state=inspect(configuration['restore_name'])
    if state is None:subprocess.run(command,check=True)
    elif not state['State']['Running']:subprocess.run(['docker','start',configuration['restore_name']],check=True)
    deadline=time.monotonic()+configuration['startup_timeout_seconds']
    while time.monotonic()<deadline:
        try:
            with urllib.request.urlopen(configuration['restore_url']+'/health',timeout=5) as response:
                if response.status==200:break
        except OSError:pass
        state=inspect(configuration['restore_name'])
        if not state or not state['State']['Running']:raise RuntimeError('restored server exited')
        time.sleep(1)
    else:raise TimeoutError('restored server health check timed out')
    payload=configuration['generation_request']
    request=urllib.request.Request(configuration['restore_url']+'/generate',
        data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(request,timeout=300) as response:raw=response.read()
    (output/'generation.json').write_bytes(raw)
    row=json.loads(raw);entries=row.get('meta_info',{}).get('output_token_logprobs',[])
    tokens=row.get('output_ids') or [x[1] for x in entries]
    if len(tokens)!=payload['sampling_params']['max_new_tokens'] or not entries or any(
            not isinstance(x[0],(int,float)) or not math.isfinite(x[0]) for x in entries):
        raise RuntimeError('restored server generation check failed')
    (output/'health.json').write_text(json.dumps(dict(status='pass',tokens=tokens)))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('operation',choices=['prepare','restore']);p.add_argument('--configuration',type=Path,required=True)
    p.add_argument('--evidence',type=Path,required=True)
    a=p.parse_args();configuration=json.loads(a.configuration.read_text())
    output=a.evidence/(a.operation+'-'+str(time.time_ns()));output.mkdir(parents=True,exist_ok=False)
    (output/'configuration.json').write_bytes(a.configuration.read_bytes())
    try:
        globals()[a.operation](configuration,output)
        (output/'result.json').write_text(json.dumps(dict(status='pass')))
    except BaseException as error:
        (output/'result.json').write_text(json.dumps(dict(status='fail',error=repr(error))))
        raise


if __name__=='__main__':main()
