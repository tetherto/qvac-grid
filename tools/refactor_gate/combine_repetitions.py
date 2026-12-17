#!/usr/bin/env python3
"""Pool complete, matched ABBA windows; never select the better window."""
import argparse
import hashlib
import json
from pathlib import Path
from gate import (HERE, load_module, parity, parity_distributions, performance_from_raw,
                  performance_verdict, upstream_performance, upstream_verdict, write)
import traffic_stats


def compatible(reports):
    first=reports[0]
    for report in reports:
        if not report.get('complete'): raise ValueError('incomplete repetition')
        if any(k in report for k in ('combined_repetitions','cell_extension','parity_extension')):
            raise ValueError('pool original reports, not derived repetitions')
        for key in ('host','cpu_affinity','upstream_revision'):
            if report[key]!=first[key]: raise ValueError('repetition configuration differs: '+key)
        if report['profiles'].keys()!=first['profiles'].keys(): raise ValueError('repetition scopes differ')
        for side in ('base','candidate'):
            for key in ('revision','binary_sha256'):
                if report['trees'][side][key]!=first['trees'][side][key]: raise ValueError('repetition binaries differ')
        for name,profile in report['profiles'].items():
            for key in ('model','tp','gpus','common','native','upstream'):
                if profile[key]!=first['profiles'][name][key]: raise ValueError('repetition profile differs: '+key)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report',action='append',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--repo',type=Path,default=(HERE/'repo' if (HERE/'repo').is_dir() else HERE.parents[1]))
    args=parser.parse_args()
    if len(args.report)<2: parser.error('at least two complete reports are required')
    reports=[json.loads(p.read_text()) for p in args.report]; compatible(reports)
    args.out.mkdir(parents=True,exist_ok=False)
    result=reports[-1]
    result['combined_repetitions']=dict(sources={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in args.report},
        policy_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (HERE/'gate.py',HERE/'traffic_stats.py',Path(__file__))},raw_sha256={})
    checks=result['checks']
    hard_failures=[name for r in reports for name,c in r['checks'].items() if c['status']!='PASS' and
                   not name.endswith(('/tokens-logprobs','/performance','/perf-vs-upstream','/peak-memory','/http-traffic'))]
    checks['repetition-invariants']=dict(status='FAIL' if hard_failures else 'PASS',failures=hard_failures)
    http=load_module('benchmark_gate_http',args.repo/'tools/benchmark/benchmark_gate_http.py')
    view=load_module('compare_traffic',args.repo/'tools/upstream_reference/compare_traffic.py').view
    traffic=load_module('traffic_parity',args.repo/'tools/upstream_reference/traffic_parity.py')
    for name,profile in result['profiles'].items():
        roots=[Path(r['raw_root'])/name for r in reports]
        perf_roots=[directory for r,root in zip(reports,roots) for directory in
                    [root,*[root/f'repeat{i}' for i in range(1,r['profiles'][name].get('performance_windows',1))]]]
        comparisons,uncertainty=performance_from_raw(perf_roots[0],http.quantiles,perf_roots[1:])
        failures=[k for k,v in comparisons.items() if not v['passed']]
        checks[name+'/performance']=dict(status='FAIL' if failures else 'PASS',comparisons=comparisons,
            ratios={k:v['ratio'] for k,v in comparisons.items()},regressions=failures,base_tail_uncertainty=uncertainty)
        upstream=upstream_performance(roots[0],comparisons,roots[1:]); memory={}; peaks={}
        for gpu in map(str,profile['gpus']):
            values=[v for r in reports for v in r['checks'][name+'/peak-memory']['rank_peaks_mib'][gpu]]
            peaks[gpu]=values
            base=[v for i,v in enumerate(values) if i%4 in (0,3)]
            cand=[v for i,v in enumerate(values) if i%4 in (1,2)]
            memory[gpu]=performance_verdict(cand,base,peak=True)
            up=[json.loads((root/f'upstream-{i}'/'memory.json').read_text())[gpu] for root in roots for i in range(2)]
            upstream['peak_memory.rank'+gpu]=upstream_verdict(cand,base,up,peak=True)
        checks[name+'/peak-memory']=dict(status='PASS' if all(v['passed'] for v in memory.values()) else 'FAIL',comparisons=memory,rank_peaks_mib=peaks)
        checks[name+'/perf-vs-upstream']=dict(status='PASS' if all(v['passed'] for v in upstream.values()) else 'FAIL',comparisons=upstream,
            regressions=[k for k,v in upstream.items() if not v['passed']])
        base=[]; cand=[]; references=[]; base_traffic=[]; cand_traffic=[]
        for root in roots:
            for path in sorted(p for p in root.rglob('parity.json') if p.parent.name.endswith(('-base','-candidate'))):
                (base if path.parent.name.endswith('-base') else cand).append(json.loads(path.read_text()))
            for side,recordings in (('base',base_traffic),('candidate',cand_traffic)):
                paths=[p for p in root.rglob('traffic.json') if p.parent.name.endswith('-'+side)]
                if not paths: paths=[root/('traffic-'+side)/'traffic-native.json']
                recordings.extend(json.loads(p.read_text()) for p in paths)
            paths=list(root.glob('upstream-*/traffic.json'))
            if not paths: paths=[root/('traffic-'+side)/'traffic-upstream.json' for side in ('base','candidate')]
            references.extend(json.loads(p.read_text()) for p in paths)
            for path in root.rglob('*.json'):
                result['combined_repetitions']['raw_sha256'][str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
        if profile['spread']:
            passed,details=parity_distributions(base,cand)
        else:
            passed,details=parity(base[0],base[1],[*base[2:],*cand],False)
        target=args.out/name/'parity-comparison.json'; write(target,details)
        checks[name+'/tokens-logprobs']=dict(status='PASS' if passed else 'FAIL',raw=str(target),
            regressions=[k for k,v in details.items() if not v['passed']])
        if profile['spread']:
            passed,details=traffic_stats.compare(references,base_traffic,cand_traffic,view,traffic.UPSTREAM_NONDETERMINISTIC)
            target=args.out/name/'traffic-comparison.json'; write(target,details)
            checks[name+'/http-traffic']=dict(status='PASS' if passed else 'FAIL',raw=str(target),
                regressions=[k for k,v in details.items() if not v['passed']])
        elif any(r['checks'][name+'/http-traffic']['status']!='PASS' for r in reports):
            checks[name+'/http-traffic']['status']='FAIL'
    result['status']='PASS' if all(v['status']=='PASS' for v in checks.values()) else 'FAIL'
    write(args.out/'gate.json',result)
    (args.out/'gate.md').write_text('# Refactor gate: '+result['status']+'\n\n'+
        '\n'.join('- **'+v['status']+'** '+k for k,v in checks.items())+'\n')
    return int(result['status']!='PASS')

if __name__=='__main__': raise SystemExit(main())
