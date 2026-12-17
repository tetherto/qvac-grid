#!/usr/bin/env python3
"""Recompute statistics from preserved raw ABBA evidence; never run a server."""
import argparse
import hashlib
import json
from pathlib import Path
from gate import upstream_performance, upstream_verdict, performance_from_raw, performance_verdict, load_module, write


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--report',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--repo',type=Path,required=True)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    report=json.loads(a.report.read_text())
    report['statistical_reanalysis']=dict(source=str(a.report.resolve()),
        source_sha256=hashlib.sha256(a.report.read_bytes()).hexdigest(),
        policy_sha256=hashlib.sha256(Path(__file__).with_name('gate.py').read_bytes()).hexdigest(),
        raw_sha256={})
    http=load_module('benchmark_gate_http',a.repo/'tools/benchmark/benchmark_gate_http.py')
    try:
        if any(k in report for k in ('combined_repetitions','cell_extension')):
            raise ValueError('recheck the original reports before pooling')
        for name in report.get('profiles',{}):
            root=Path(report['raw_root'])/name
            comparisons,uncertainty=performance_from_raw(root,http.quantiles,
                [root/f'repeat{i}' for i in range(1,report['profiles'][name].get('performance_windows',1))])
            check=report['checks'][name+'/performance']
            failures=[k for k,v in comparisons.items() if not v['passed']]
            check.update(status='FAIL' if failures else 'PASS',comparisons=comparisons,
                ratios={k:v['ratio'] for k,v in comparisons.items()},regressions=failures,
                base_tail_uncertainty=uncertainty)
            check=report['checks'][name+'/peak-memory']
            peaks=check['rank_peaks_mib']
            comparisons={k:performance_verdict([x for i,x in enumerate(v) if i%4 in (1,2)],
                [x for i,x in enumerate(v) if i%4 in (0,3)],peak=True) for k,v in peaks.items()}
            check.update(status='PASS' if comparisons and all(v['passed'] for v in comparisons.values()) else 'FAIL',comparisons=comparisons)
            if name+'/perf-vs-upstream' in report['checks']:
                upstream_checks=upstream_performance(root,report['checks'][name+'/performance']['comparisons'])
                for gpu,values in peaks.items():
                    upstream_peaks=[json.loads((root/f'upstream-{i}'/'memory.json').read_text())[gpu] for i in range(2)]
                    upstream_checks['peak_memory.rank'+gpu]=upstream_verdict(
                        [x for i,x in enumerate(values) if i%4 in (1,2)],
                        [x for i,x in enumerate(values) if i%4 in (0,3)],upstream_peaks,peak=True)
                failures=[k for k,v in upstream_checks.items() if not v['passed']]
                report['checks'][name+'/perf-vs-upstream'].update(
                    status='FAIL' if failures else 'PASS',comparisons=upstream_checks,regressions=failures)
            for f in root.rglob('*.json'):
                report['statistical_reanalysis']['raw_sha256'][str(f)]=hashlib.sha256(f.read_bytes()).hexdigest()
    except Exception as error:
        report['checks']['reanalysis']=dict(status='FAIL',error=str(error))
    report['status']='PASS' if report.get('complete') and report['checks'] and all(c['status']=='PASS' for c in report['checks'].values()) else 'FAIL'
    write(a.out/'gate.json',report)
    (a.out/'gate.md').write_text('# Refactor gate: '+report['status']+'\n\n'+
        '\n'.join('- **'+v['status']+'** '+k for k,v in report['checks'].items())+'\n')
    return int(report['status']!='PASS')

if __name__=='__main__': raise SystemExit(main())
