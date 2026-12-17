#!/usr/bin/env python3
"""Preserve a synchronized full-candidate probe verdict and its raw hashes."""
import argparse
import json
import math
from pathlib import Path
from evidence_contract import sha256


def verdict(log,expected_tactics,exit_code):
    timings=[];tactics=set()
    for line in log.splitlines():
        if line.startswith('TACTIC_OK '):
            tactic,value=line[len('TACTIC_OK '):].rsplit(' ',1)
            timings.append(float(value));tactics.add(tactic)
    passed=(exit_code==0 and any(line.startswith('AUTOTUNE_OK ') for line in log.splitlines())
        and len(tactics)==expected_tactics and expected_tactics>0
        and all(math.isfinite(value) and value>0 for value in timings))
    return dict(status='pass' if passed else 'fail',complete_candidate_set=len(tactics)==expected_tactics,
        expected_tactics=expected_tactics,unique_tactics=len(tactics),profiled_candidates=len(timings),
        exit_code=exit_code,minimum_tactic_ms=min(timings,default=None),maximum_tactic_ms=max(timings,default=None))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--log',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--probe-source',type=Path,required=True);p.add_argument('--expected-tactics',type=int,required=True)
    p.add_argument('--exit-code',type=int,required=True);p.add_argument('--image',required=True)
    a=p.parse_args();result=verdict(a.log.read_text(),a.expected_tactics,a.exit_code)
    result.update(image=a.image,raw_files=[dict(path=str(path.resolve()),sha256=sha256(path)) for path in (a.log,a.probe_source)])
    with a.output.open('x') as f:json.dump(result,f,indent=2)
    print(json.dumps(result));raise SystemExit(result['status']!='pass')
if __name__=='__main__':main()
