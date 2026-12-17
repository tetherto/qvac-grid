#!/usr/bin/env python3
"""Complete four-launch parity from a finished three-launch gate; retain all evidence."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import sys
from gate import (Gate, HERE, claim, load_module, parity_distributions,
                  wait_for_load, write)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--repo',type=Path,default=(HERE/'repo' if (HERE/'repo').is_dir() else HERE.parents[1]))
    parser.add_argument('--root',type=Path,default=Path.home()/'gate')
    parser.add_argument('--toolchain',type=Path,default=Path.home()/'ds41/toolchain')
    parser.add_argument('--claims',type=Path,default=Path.home()/'gpu-claims.txt')
    parser.add_argument('--owner',default='codex-gate')
    args=parser.parse_args()
    report=json.loads(args.report.read_text())
    if not report.get('complete'): raise ValueError('source run must be complete')
    args.out.mkdir(parents=True,exist_ok=False)
    source_root=Path(report['raw_root'])
    provenance=dict(source=str(args.report.resolve()),source_sha256=hashlib.sha256(args.report.read_bytes()).hexdigest(),
                    policy_sha256=hashlib.sha256((HERE/'gate.py').read_bytes()).hexdigest(),raw_sha256={})
    report['parity_extension']=provenance
    g=Gate.__new__(Gate); g.a=args; g.env=os.environ.copy()
    g.env.update(OMP_NUM_THREADS='16',CUDA_DISABLE_PTX_JIT='1',PYTHONDONTWRITEBYTECODE='1',MAX_JOBS='32')
    sys.path.insert(0,str(args.repo/'tools/benchmark'))
    benchmark=load_module('benchmark_gate',args.repo/'tools/benchmark/benchmark_gate.py')
    traffic=load_module('traffic_parity',args.repo/'tools/upstream_reference/traffic_parity.py')
    probe=load_module('refactor_probe',HERE/'probe.py')
    cpus=report['cpu_affinity']
    cores=set()
    for part in cpus.split(','):
        ends=list(map(int,part.split('-'))); cores.update(range(ends[0],ends[-1]+1))
    os.sched_setaffinity(0,cores)
    def interrupted(signum,frame): raise RuntimeError(f'interrupted by signal {signum}')
    signal.signal(signal.SIGTERM,interrupted)
    try:
        for name,profile in report['profiles'].items():
            if not profile['spread']: continue
            root=source_root/name
            runs={}
            for index,side in enumerate(('base','candidate','candidate','base','candidate','base')):
                path=root/f'{index}-{side}'/'parity.json'
                runs[index]=json.loads(path.read_text())
                provenance['raw_sha256'][str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
            for side,tree in report['trees'].items():
                binary=Path(tree['build'])/'qvac_grid_server'
                if hashlib.sha256(binary.read_bytes()).hexdigest()!=tree['binary_sha256']:
                    raise ValueError('tested binary changed: '+side)
            with claim(args.claims,profile['gpus'],args.owner) as verify:
                for index,side,original in ((6,'candidate','1-candidate'),(7,'base','0-base')):
                    out=args.out/name/f'{index}-{side}'; out.mkdir(parents=True)
                    verify(); wait_for_load(out/'host-load-launch.json')
                    recorded=json.loads((root/original/'command.json').read_text())
                    argv=recorded['argv']
                    if Path(argv[0])!=Path(report['trees'][side]['build'])/'qvac_grid_server':
                        raise ValueError('recorded command does not use tested binary')
                    port=argv[argv.index('--port')+1]
                    url='http://127.0.0.1:'+port
                    env=g.environment(Path(report['trees'][side]['source']),profile['gpus'],profile)
                    write(out/'command.json',dict(argv=argv,environment={k:v for k,v in env.items() if k not in os.environ or os.environ[k]!=v},cpu_affinity=cpus))
                    if traffic.healthy(url): raise RuntimeError('port already occupied')
                    server=traffic.start(['taskset','-c',cpus,*argv],out/'server.log',env)
                    try:
                        traffic.wait_healthy(server,url,out/'server.log',1800)
                        write(out/'server-info.json',traffic.get_json(url+'/server_info'))
                        result=probe.run(url,json.loads((root/'prompts.json').read_text()),benchmark.flush_upstream)
                        write(out/'parity.json',result)
                        runs[index]=result
                    finally: traffic.stop(server)
                    verify()
                    path=out/'parity.json'
                    provenance['raw_sha256'][str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
            passed,detail=parity_distributions([runs[i] for i in (0,3,5,7)],[runs[i] for i in (1,2,4,6)])
            target=args.out/name/'parity-comparison.json'; write(target,detail)
            report['checks'][name+'/tokens-logprobs']=dict(status='PASS' if passed else 'FAIL',
                mode='four-launch permutation distributions',raw=str(target),
                informative_fields=[k for k,v in detail.items() if v['informative']],
                regressions=[k for k,v in detail.items() if not v['passed']])
    except (Exception,KeyboardInterrupt) as error:
        report['checks']['parity-extension']=dict(status='FAIL',error=str(error))
    report['status']='PASS' if report.get('complete') and all(v['status']=='PASS' for v in report['checks'].values()) else 'FAIL'
    write(args.out/'gate.json',report)
    (args.out/'gate.md').write_text('# Refactor gate: '+report['status']+'\n\n'+
        '\n'.join('- **'+v['status']+'** '+k for k,v in report['checks'].items())+'\n')
    return int(report['status']!='PASS')

if __name__=='__main__': raise SystemExit(main())
