"""Trace a warmed request containing one prefill and exactly one decode step.

Compare the complete per-device kernel sequence, including eager metadata and
sampling kernels outside graphs. Prefill graph segments are retained too.
"""
import json
import os
from pathlib import Path
import sqlite3
import signal
import sys
import subprocess
import time


def collect(nsys, argv, env, out, url, prompt, traffic, probe, flush):
    out.mkdir()
    session = 'qvac_gate_'+str(os.getpid())+'_'+out.name
    report = out/'decode'
    log = out/'server.log'
    # The child creates an owned process group and records its PID before exec.
    # nsys stop may terminate the profiling session while leaving the app alive.
    pidfile=out/'server.pid'
    wrapper=('import os,sys; os.setsid(); '
             'open(sys.argv[1],"w").write(str(os.getpid())); '
             'os.execvp(sys.argv[2],sys.argv[2:])')
    try:
        with log.open('w') as handle:
            subprocess.run([nsys,'launch','--session-new='+session,'--trace=cuda',
                            '--cuda-graph-trace=node','--sample=none',sys.executable,
                            '-c',wrapper,str(pidfile),*argv],env=env,stdout=handle,stderr=subprocess.STDOUT,check=True)
        deadline=time.monotonic()+1800
        while not traffic.healthy(url):
            if time.monotonic()>deadline: raise RuntimeError('trace server startup timeout')
            time.sleep(2)
        probe.request(url,prompt,outputs=2)
        flush(url)
        subprocess.run([nsys,'start','--session='+session,'--output='+str(report)],env=env,check=True)
        probe.request(url,prompt,outputs=2)
        subprocess.run([nsys,'stop','--session='+session],env=env,check=True)
    finally:
        subprocess.run([nsys,'shutdown','--session='+session,'--kill=sigterm'],env=env,check=False)
        if pidfile.exists():
            pid=int(pidfile.read_text())
            for sig in (signal.SIGTERM,signal.SIGKILL):
                try: os.killpg(pid,sig)
                except ProcessLookupError: break
                deadline=time.monotonic()+30
                while traffic.group_alive(pid) and time.monotonic()<deadline: time.sleep(1)
                if not traffic.group_alive(pid): break
            if traffic.group_alive(pid): raise RuntimeError('owned trace server did not exit')
    database=out/'decode.sqlite'
    subprocess.run([nsys,'export','--type=sqlite','--output='+str(database),str(report)+'.nsys-rep'],env=env,check=True)
    result=kernel_sequence(database)
    (out/'kernel-sequence.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


def kernel_sequence(database):
    with sqlite3.connect(database) as db:
        rows=db.execute('SELECT k.deviceId,s.value '
            'FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.demangledName '
            'ORDER BY k.deviceId,k.start,k.correlationId').fetchall()
    result={}
    for device,name in rows:
        result.setdefault(str(device),[]).append(name)
    if not result:
        raise RuntimeError('empty kernel trace; use CUDA graph node tracing')
    return result
