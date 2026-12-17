#!/usr/bin/env python3
"""Run a frozen qualification campaign without replacing any attempt.

All executable argv templates live in the hashed plan configuration. A cell
adapter writes evidence.json; this controller preserves its raw command log,
validates its evidence through the ledger, and keeps failures. No shell is
used. An interrupted attempt becomes an explicit failed cell on resumption.
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import time

from qualification_campaign import read_plan, record, compare


def expand(command, values):
    if not isinstance(command,list) or not command or any(not isinstance(x,str) for x in command):
        raise ValueError('commands must be nonempty argv arrays')
    return [part.format_map(values) for part in command]


def run_command(command, directory, name, timeout):
    metadata=dict(command=command,started_unix=time.time())
    with (directory/f'{name}.command.json').open('x') as f: json.dump(metadata,f,indent=2)
    with (directory/f'{name}.log').open('x') as log:
        child=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            code=child.wait(timeout=timeout)
        except BaseException:
            os.killpg(child.pid,signal.SIGTERM)
            try: child.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid,signal.SIGKILL);child.wait()
            raise
    result=dict(**metadata,returncode=code,finished_unix=time.time())
    with (directory/f'{name}.exit.json').open('x') as f: json.dump(result,f,indent=2)
    return result


def finalize_interrupted(root, cell):
    directory=root/'attempts'/cell['id']
    if directory.exists() and not (root/'evidence'/f'{cell["id"]}.json').exists():
        record(root,cell['id'],dict(status='failed',error='interrupted attempt; not retried',
                                   raw_files=[str(directory)]))
        return True
    return False


def run(root):
    plan=read_plan(root)
    config=plan['configuration']['executor']
    for engine in {c['engine'] for c in plan['cells']}:
        adapter=config['engines'][engine]
        suites={c['suite'] for c in plan['cells'] if c['engine']==engine}
        if 'supported_suites' in adapter and not suites <= set(adapter['supported_suites']):
            raise ValueError(f'{engine} adapter does not support requested suites: {sorted(suites)}')
        for operation in ('start','stop','cell'):
            expand(config['engines'][engine][operation],dict(round=0,tp=1,engine=engine,
                root=str(root),job='job.json',output='evidence.json',cell_id='validation'))
    root.mkdir(parents=True,exist_ok=True)
    with (root/'runner.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        attempts=root/'attempts';attempts.mkdir(exist_ok=True)
        session=root/f'controller-{time.time_ns()}';session.mkdir()
        active=None
        operation=0
        try:
            prepared=run_command(config['prepare'],session,'prepare',config['startup_timeout_seconds'])
            if prepared['returncode']: raise RuntimeError('host preparation failed; timing was not started')
            for cell in plan['cells']:
                if (root/'evidence'/f'{cell["id"]}.json').exists(): continue
                if finalize_interrupted(root,cell): continue
                key=(cell['round'],cell['tp'],cell['engine'])
                values=dict(round=cell['round'],tp=cell['tp'],engine=cell['engine'],root=str(root),
                            cell_id=cell['id'],job=str(attempts/cell['id']/'job.json'),
                            output=str(attempts/cell['id']/'evidence.json'))
                if active is None or active[0]!=key:
                    if active is not None:
                        old,old_values=active
                        stopped=run_command(expand(config['engines'][old[2]]['stop'],old_values),
                                            session,f'{operation:04d}-stop',config['startup_timeout_seconds'])
                        if stopped['returncode']: raise RuntimeError('failed to stop previous engine')
                    operation+=1
                    # Retain active before launch so a partial startup is cleaned up.
                    active=(key,values)
                    started=run_command(expand(config['engines'][cell['engine']]['start'],values),
                                        session,f'{operation:04d}-start',config['startup_timeout_seconds'])
                    if started['returncode']: raise RuntimeError('engine startup failed; raw log retained')
                directory=attempts/cell['id'];directory.mkdir(exist_ok=False)
                with (directory/'job.json').open('x') as f:
                    json.dump(dict(campaign_sha256=plan['sha256'],cell=cell,
                        configuration=plan['configuration'],warmups=plan['warmups'],
                        fixed_repetitions=plan['fixed_repetitions'],http_completions=plan['http_completions']),f,indent=2)
                try:
                    completed=run_command(expand(config['engines'][cell['engine']]['cell'],values),
                                          directory,'cell',config['cell_timeout_seconds'])
                    evidence_path=directory/'evidence.json'
                    if evidence_path.is_file(): evidence=json.loads(evidence_path.read_text())
                    else: evidence=dict(status='failed',error='adapter did not write evidence')
                    if completed['returncode']:
                        evidence['status']='failed';evidence['exit_code']=completed['returncode']
                    evidence.setdefault('command',completed['command'])
                    evidence.setdefault('raw_files',[]).append(str(directory/'cell.log'))
                    saved=record(root,cell['id'],evidence)
                    print(json.dumps(dict(cell=cell['id'],errors=saved['qualification_errors'])),flush=True)
                except BaseException as error:
                    if not (root/'evidence'/f'{cell["id"]}.json').exists():
                        record(root,cell['id'],dict(status='failed',error=repr(error),raw_files=[str(directory)]))
                    raise
        finally:
            try:
                if active is not None:
                    old,values=active
                    run_command(expand(config['engines'][old[2]]['stop'],values),session,
                                'final-stop',config['startup_timeout_seconds'])
            finally:
                restored=run_command(config['restore'],session,'restore',config['startup_timeout_seconds'])
                if restored['returncode']: raise RuntimeError('validated server restoration or health check failed')
                with (session/'comparison.json').open('x') as f:json.dump(compare(root),f,indent=2)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    a=p.parse_args()
    signal.signal(signal.SIGTERM,lambda *_: (_ for _ in ()).throw(KeyboardInterrupt('SIGTERM')))
    run(a.root.resolve())

if __name__=='__main__': main()
