#!/usr/bin/env python3
"""Require complete, finite sampling observations at common logit/batch shapes."""
import argparse
from collections import Counter
import hashlib
import importlib.util
import json
from pathlib import Path

spec=importlib.util.spec_from_file_location('sampling_distribution',Path(__file__).parents[1]/'upstream_reference/sampling_distribution.py')
sampling=importlib.util.module_from_spec(spec);spec.loader.exec_module(sampling)


def compare(fixture,reference,candidate,alpha=.01):
    errors=[];results=[]
    expected={case['name'] for case in fixture['cases']}
    sides=[]
    for records in (reference,candidate):
        cases=records['cases'];mapping={case['name']:case for case in cases}
        if set(mapping)!=expected or len(mapping)!=len(cases):errors.append('sampling cases differ')
        for case in cases:
            values=case['histogram'].values()
            if (not case.get('sampled_logprobs_finite') or
                case['draws_per_row']!=fixture['draws'] or
                any(type(value)!=int or value<0 for value in values) or
                sum(values)!=fixture['draws']*fixture['batch']):errors.append('incomplete or non-finite sampling observations')
            rows=case.get('histograms_per_row',[])
            if len(rows)!=fixture['batch'] or any(sum(row.values())!=fixture['draws'] or
                    any(type(n)!=int or n<0 for n in row.values()) for row in rows):
                errors.append('incomplete per-row sampling observations')
            elif sum((Counter(row) for row in rows),Counter())!=Counter(case['histogram']):
                errors.append('aggregate histogram differs from its rows')
        sides.append(mapping)
    if not errors:
        for name in sorted(expected):
            for row,(a,b) in enumerate(zip(*(side[name]['histograms_per_row'] for side in sides))):
                chi,dof,p=sampling.homogeneity(a,b)
                results.append(dict(name=name,row=row,chi_squared=chi,degrees_of_freedom=dof,p=p,identical_histograms=a==b))
        for index,result in enumerate(sorted(results,key=lambda r:r['p'])):
            threshold=alpha/(len(results)-index)
            if result['p']>=threshold:break
            errors.append(f'{result["name"]}/row {result["row"]}: sampling distributions differ')
    return dict(status='fail' if errors else 'pass',errors=errors,alpha=alpha,
                correction='Holm across cases and batch rows',cases=results,performance_qualified=False)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('fixture',type=Path);p.add_argument('reference',type=Path);p.add_argument('candidate',type=Path)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();fixture=json.loads(a.fixture.read_text())
    if hashlib.sha256((a.fixture.parent/fixture['logits_file']).read_bytes()).hexdigest()!=fixture['logits_sha256']:
        raise ValueError('frozen logits hash differs')
    result=compare(fixture,json.loads(a.reference.read_text()),json.loads(a.candidate.read_text()))
    with a.output.open('x') as f:json.dump(result,f,indent=2)
    print(json.dumps(result));raise SystemExit(result['status']!='pass')

if __name__=='__main__':main()
