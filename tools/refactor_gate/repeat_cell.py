#!/usr/bin/env python3
"""Repeat one noisy cell as U-ABBA-U and pool it with its original measurements."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import sys
from gate import (Gate, HERE, claim, command, load_module, parity, parity_distributions,
                  performance_from_raw, performance_verdict, upstream_performance,
                  upstream_verdict, wait_for_load, write)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--report',type=Path,required=True); p.add_argument('--out',type=Path,required=True)
    p.add_argument('--additional-measurements',action='append',type=Path,default=[])
    p.add_argument('--cell',choices=('C1','C8','prefill4K'),required=True)
    p.add_argument('--repo',type=Path,default=(HERE/'repo' if (HERE/'repo').is_dir() else HERE.parents[1]))
    p.add_argument('--root',type=Path,default=Path.home()/'gate')
    p.add_argument('--toolchain',type=Path,default=Path.home()/'ds41/toolchain')
    p.add_argument('--claims',type=Path,default=Path.home()/'gpu-claims.txt')
    p.add_argument('--owner',default='codex-gate')
    a=p.parse_args(); report=json.loads(a.report.read_text())
    if not report.get('complete') or any(k in report for k in ('cell_extension','combined_repetitions')):
        raise ValueError('requires an original complete run')
    if len(report['profiles'])!=1: raise ValueError('repeat a single model/TP report')
    name,profile=next(iter(report['profiles'].items()))
    if profile.get('performance_windows',1)!=1: raise ValueError('source must have one ABBA window')
    a.out.mkdir(parents=True,exist_ok=False); root=a.out/name; root.mkdir()
    prior=Path(report['raw_root'])/name
    cpus=report['cpu_affinity']; cores=set()
    for part in cpus.split(','):
        ends=list(map(int,part.split('-'))); cores.update(range(ends[0],ends[-1]+1))
    os.sched_setaffinity(0,cores)
    def interrupted(signum,frame): raise RuntimeError(f'interrupted by signal {signum}')
    signal.signal(signal.SIGTERM,interrupted)
    provenance=dict(source=str(a.report),source_sha256=hashlib.sha256(a.report.read_bytes()).hexdigest(),
        cell=a.cell,raw_root=str(root),policy_sha256=hashlib.sha256((HERE/'gate.py').read_bytes()).hexdigest(),raw_sha256={})
    report['cell_extension']=provenance
    additional=[]
    for index,path in enumerate(a.additional_measurements):
        previous=json.loads((path/'gate.json').read_text())
        extension=previous.get('cell_extension',{})
        if (extension.get('source_sha256')!=provenance['source_sha256'] or extension.get('cell')!=a.cell
                or extension.get('additional_measurements') or not previous.get('complete')
                or 'cell-extension' in previous['checks']):
            raise ValueError('additional measurements do not match the original run')
        additional.append(Path(extension['raw_root']))
        if len(set(additional))!=len(additional): raise ValueError('duplicate additional measurements')
        report['checks'][name+'/'+a.cell+'-prior-repeat-memory-'+str(index)]=previous['checks'][name+'/'+a.cell+'-repeat-memory']
    provenance['additional_measurements']={str(path):hashlib.sha256((path/'gate.json').read_bytes()).hexdigest() for path in a.additional_measurements}
    g=Gate.__new__(Gate);g.a=a;g.env=os.environ.copy()
    g.env.update(OMP_NUM_THREADS='16',CUDA_DISABLE_PTX_JIT='1',PYTHONDONTWRITEBYTECODE='1',MAX_JOBS='32')
    sys.path.insert(0,str(a.repo/'tools/benchmark'))
    bench=load_module('benchmark_gate',a.repo/'tools/benchmark/benchmark_gate.py')
    http=load_module('benchmark_gate_http',a.repo/'tools/benchmark/benchmark_gate_http.py')
    traffic=load_module('traffic_parity',a.repo/'tools/upstream_reference/traffic_parity.py')
    probe=load_module('probe',HERE/'probe.py')
    try:
        for side,tree in report['trees'].items():
            if hashlib.sha256((Path(tree['build'])/'qvac_grid_server').read_bytes()).hexdigest()!=tree['binary_sha256']:
                raise ValueError('tested binary changed: '+side)
        workload=json.loads((prior/'0-base'/(a.cell+'.json')).read_text())['workload']
        with claim(a.claims,profile['gpus'],a.owner) as verify:
            sequence=[('upstream-0','upstream'),('0-base','base'),('1-candidate','candidate'),
                      ('2-candidate','candidate'),('3-base','base'),('upstream-1','upstream')]
            for label,side in sequence:
                out=root/label;out.mkdir();verify();wait_for_load(out/'host-load-launch.json')
                argv=json.loads((prior/label/'command.json').read_text())['argv']
                env=g.environment(Path(report['trees']['base' if side=='upstream' else side]['source']),profile['gpus'],profile)
                if side=='upstream':
                    argv[4]=str(out/'upstream'); port=argv[3];env.pop('CUDA_DISABLE_PTX_JIT',None)
                else: port=argv[argv.index('--port')+1]
                url='http://127.0.0.1:'+port
                write(out/'command.json',dict(argv=argv,environment={k:v for k,v in env.items() if k not in os.environ or os.environ[k]!=v}))
                if traffic.healthy(url):raise RuntimeError('port already occupied')
                with bench.MemorySampler(profile['gpus'],compute_processes=True) as memory:
                    server=traffic.start(['taskset','-c',cpus,*argv],out/'server.log',env)
                    try:
                        traffic.wait_healthy(server,url,out/'server.log',1800)
                        write(out/'parity.json',probe.run(url,json.loads((prior/'prompts.json').read_text()),bench.flush_upstream))
                        bench.flush_upstream(url)
                        command([sys.executable,HERE/'qbench_record.py',port],out/'qbench.json',env=env,check=True)
                        verify();wait_for_load(out/'host-load-cell.json')
                        command([sys.executable,a.repo/'tools/benchmark/benchmark_gate.py','--http','--url',url,
                            '--prompt-token-file',prior/'corpus.json','--prompt-tokens',str(workload['prompt_tokens']),
                            '--generated-tokens',str(workload['generated_tokens']),'--concurrency',str(workload['concurrency']),
                            '--gpu-indexes',','.join(map(str,profile['gpus'])),'--repeats',str(workload['measured_repeats']),
                            '--output',out/(a.cell+'.json'),'upstream' if side=='upstream' else 'native'],
                            out/(a.cell+'.log'),env=env,check=True)
                    finally:traffic.stop(server)
                write(out/'memory.json',memory.peak_mib);verify()
        comparisons,uncertainty=performance_from_raw(prior,http.quantiles,[*additional,root],cells=[a.cell])
        check=report['checks'][name+'/performance'];check['comparisons'].update(comparisons)
        check['base_tail_uncertainty'].update(uncertainty)
        check['ratios']={k:v['ratio'] for k,v in check['comparisons'].items()}
        check['regressions']=[k for k,v in check['comparisons'].items() if not v['passed']]
        check['status']='FAIL' if check['regressions'] else 'PASS'
        upstream=upstream_performance(prior,comparisons,[*additional,root],cells=[a.cell])
        check=report['checks'][name+'/perf-vs-upstream'];check['comparisons'].update(upstream)
        check['regressions']=[k for k,v in check['comparisons'].items() if not v['passed']]
        check['status']='FAIL' if check['regressions'] else 'PASS'
        memory={};up_memory={}
        for gpu in map(str,profile['gpus']):
            values=[json.loads((root/f'{i}-{side}'/'memory.json').read_text())[gpu]
                    for i,side in enumerate(('base','candidate','candidate','base'))]
            up=[json.loads((root/f'upstream-{i}'/'memory.json').read_text())[gpu] for i in range(2)]
            memory[gpu]=performance_verdict(values[1:3],[values[0],values[3]],peak=True)
            up_memory[gpu]=upstream_verdict(values[1:3],[values[0],values[3]],up,peak=True)
        report['checks'][name+'/'+a.cell+'-repeat-memory']=dict(status='PASS' if all(v['passed'] for v in [*memory.values(),*up_memory.values()]) else 'FAIL',
            comparisons=memory,upstream_comparisons=up_memory)
        bases=[];candidates=[]
        for directory in (prior,*additional,root):
            for path in sorted(directory.glob('[0-9]*-*/parity.json')):
                (bases if path.parent.name.endswith('-base') else candidates).append(json.loads(path.read_text()))
            for path in directory.rglob('*.json'):provenance['raw_sha256'][str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
        if profile['spread']:passed,details=parity_distributions(bases,candidates)
        else:passed,details=parity(bases[0],bases[1],[*bases[2:],*candidates],False)
        target=root/'parity-comparison.json';write(target,details)
        report['checks'][name+'/tokens-logprobs']=dict(status='PASS' if passed else 'FAIL',raw=str(target))
    except (Exception,KeyboardInterrupt) as error:
        report['checks']['cell-extension']=dict(status='FAIL',error=str(error))
    report['status']='PASS' if all(v['status']=='PASS' for v in report['checks'].values()) else 'FAIL'
    write(a.out/'gate.json',report)
    (a.out/'gate.md').write_text('# Refactor gate: '+report['status']+'\n\n'+
        '\n'.join('- **'+v['status']+'** '+k for k,v in report['checks'].items())+'\n')
    return int(report['status']!='PASS')

if __name__=='__main__':raise SystemExit(main())
