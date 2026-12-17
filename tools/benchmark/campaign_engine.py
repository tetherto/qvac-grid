#!/usr/bin/env python3
"""Docker lifecycle for frozen fixed-shape production-runner cells.

Commands, images, mounts, devices and paths come from the hashed plan. This
adapter never changes an inference scheduler. Fixed jobs run sequentially in
one production model. HTTP campaign adapters were retired with the native trace.
"""
import argparse
import os
import signal
import json
from pathlib import Path
import subprocess
import time

from qualification_campaign import read_plan
from freeze_token_corpus import workload_prompt
from run_campaign import expand,run_command


def shape_key(cell):
    return f'b{cell["size"]}-i{cell["input_tokens"]}-o{cell["output_tokens"]}-{cell["cache"]}'


def run_directory(root,cell):
    return Path(root)/'runs'/f'r{cell["round"]}'/f'tp{cell["tp"]}'/cell['engine']


def reference_directory(root,cell):
    return run_directory(root,dict(cell,round=0,engine='pinned-matched'))/'fixed'/shape_key(cell)


def settings(root,cell):
    plan=read_plan(Path(root));run=run_directory(root,cell)
    profile=plan['configuration']['engine_profiles'][cell['engine']]
    values=dict(root=str(root),run=str(run),round=cell['round'],tp=cell['tp'],engine=cell['engine'],
                jobs=str(run/'jobs.json'),devices=plan['configuration']['host']['device_sets'][str(cell['tp'])],fixed_name=f'qvac-fixed-{plan["sha256"][:8]}-{cell["round"]}-{cell["tp"]}-{cell["engine"]}')
    return plan,run,profile,values


def container_status(name):
    result=subprocess.run(['docker','inspect','--format','{{json .State}}',name],capture_output=True,text=True)
    if result.returncode:return None
    return json.loads(result.stdout)


def start(root,cell):
    plan,run,profile,values=settings(root,cell)
    # Existing observations are immutable. Resumption reuses completed jobs;
    # it never launches an already attempted fixed job for a better result.
    if run.exists():
        state=json.loads((run/'state.json').read_text())
        if state['campaign_sha256']!=plan['sha256']:raise ValueError('run belongs to another plan')
        return
    run.mkdir(parents=True)
    corpus=[]
    with Path(plan['configuration']['corpus_path']).open() as f:
        for line in f:corpus.append(json.loads(line))
    jobs=[]
    cells=[c for c in plan['cells'] if all(c[k]==cell[k] for k in ('round','tp','engine')) and c['suite']=='fixed']
    for current in cells:
        output=run/'fixed'/shape_key(current)
        reference=reference_directory(root,current)/'fixture-rank-0.json'
        if current['engine']=='native':
            if not reference.is_file():raise ValueError(f'missing pinned computational fixture: {reference}')
            jobs.append(dict(fixture=str(reference),output=str(output/'native.jsonl')))
        else:
            prefix=0 if current['cache']=='miss' else current['input_tokens']-1 if current['cache']=='repeated' else current['input_tokens']*3//4
            job=dict(diagnostic_only=plan.get('diagnostic_only',False),input_ids=[workload_prompt(corpus,i,current['input_tokens'],current['cache'],current['size']) for i in range(current['size'])],
                output_tokens=current['output_tokens'],resident_prefix_tokens=prefix,
                chunked_prefill_size=plan['configuration']['resolved_settings']['chunked_prefill_size'],
                warmups=plan['warmups'],repetitions=plan['fixed_repetitions'],output=str(output),
                sampling_validation=dict(draws=plan['configuration'].get('sampling_draws',2048),seed=1234))
            if not (current['engine']=='pinned-matched' and current['round']==0):
                if not reference.is_file():raise ValueError(f'missing pinned computational fixture: {reference}')
                job['reference_fixture']=str(reference)
            jobs.append(job)
    with (run/'jobs.json').open('x') as f:json.dump(jobs,f)
    with (run/'state.json').open('x') as f:json.dump(dict(campaign_sha256=plan['sha256'],values=values),f)
    monitor=[plan['configuration']['host']['controller_python'],str(Path(__file__).with_name('observe_gpu_memory.py')),
             '--devices',values['devices'],'--output',str(run/'memory.jsonl'),
             '--interval-ms',str(plan['configuration']['memory_sample_interval_ms'])]
    with (run/'memory-monitor.log').open('x') as log:
        process=subprocess.Popen(monitor,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    with (run/'memory-monitor.json').open('x') as f:json.dump(dict(pid=process.pid,command=monitor),f)
    deadline=time.monotonic()+30
    while not (run/'memory.jsonl.ready').exists():
        if process.poll() is not None or time.monotonic()>=deadline:raise RuntimeError('device memory observer did not become ready')
        time.sleep(.05)
    result=run_command(expand(profile['fixed_launch'],values),run,'fixed-start',plan['configuration']['executor']['startup_timeout_seconds'])
    if result['returncode']:raise RuntimeError('fixed runner failed to launch')


def wait_fixed(root,cell,timeout):
    plan,run,profile,values=settings(root,cell)
    output=run/'fixed'/shape_key(cell)
    done=([output/'native.jsonl.done'] if cell['engine']=='native' else
          [output/f'rank-{rank}.done' for rank in range(cell['tp'])])
    deadline=time.monotonic()+timeout
    while not all(path.is_file() for path in done):
        state=container_status(values['fixed_name'])
        if state is None or not state['Running']:
            raise RuntimeError(f'fixed runner ended before the cell completed: {state}')
        if time.monotonic()>=deadline:raise TimeoutError('fixed cell did not finish')
        time.sleep(1)
    return output


def stop(root,cell):
    _,run,_,values=settings(root,cell)
    for key in ('fixed_name',):
        state=container_status(values[key])
        if state and state['Running']:subprocess.run(['docker','stop','--time','30',values[key]],check=True)
        if state:
            path=run/(key+'-shutdown.log')
            if not path.exists():
                with path.open('x') as f:subprocess.run(['docker','logs',values[key]],stdout=f,stderr=subprocess.STDOUT,check=True)

    monitor=run/'memory-monitor.json'
    if monitor.exists() and not (run/'memory.jsonl.done').exists():
        pid=json.loads(monitor.read_text())['pid']
        process_args=Path(f'/proc/{pid}/cmdline')
        if process_args.exists():
            actual=process_args.read_bytes().rstrip(b'\0').split(b'\0')
            expected=[part.encode() for part in json.loads(monitor.read_text())['command']]
            if actual!=expected:raise RuntimeError('memory observer PID belongs to another process')
            try:os.kill(pid,signal.SIGTERM)
            except ProcessLookupError:pass
        deadline=time.monotonic()+10
        while not (run/'memory.jsonl.done').exists() and time.monotonic()<deadline:time.sleep(.05)
        if not (run/'memory.jsonl.done').exists():raise RuntimeError('device memory observer did not finish cleanly')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('operation',choices=['start','stop'])
    p.add_argument('--root',type=Path,required=True);p.add_argument('--round',type=int,required=True)
    p.add_argument('--tp',type=int,required=True);p.add_argument('--engine',required=True)
    a=p.parse_args();globals()[a.operation](a.root.resolve(),dict(round=a.round,tp=a.tp,engine=a.engine))
if __name__=='__main__':main()
