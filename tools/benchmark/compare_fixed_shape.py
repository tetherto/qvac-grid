#!/usr/bin/env python3
"""Check production-runner shapes and correctness before accepting timings."""
import argparse
import hashlib
import json
import math
from pathlib import Path

FIELDS=('input_ids','positions','out_cache_loc','state_slots','sequence_lengths',
        'prefix_lengths','extend_lengths','real_batch','padded_batch','padded_tokens')


def compare(fixture, records):
    errors=[]
    stages=[r for r in records if 'step' in r]
    observed=[r for r in stages if r['iteration']==-1]
    expected=fixture['steps']
    if len(observed)!=len(expected): errors.append('forward count differs')
    layouts=[[] for _ in expected[0]['sequence_lengths']]
    for i,(a,b) in enumerate(zip(expected,observed)):
        for field in FIELDS + (('kv_indices_dtype',) if 'kv_indices_dtype' in a else ()):
            if a.get(field)!=b.get(field): errors.append(f'step {i}: {field} differs')
        offset=0
        for row,(prefix,length) in enumerate(zip(b['prefix_lengths'],b['extend_lengths'])):
            layouts[row]=layouts[row][:prefix]+b['out_cache_loc'][offset:offset+length]
            offset+=length
        if 'kv_indices' in a and layouts!=a['kv_indices']:
            errors.append(f'step {i}: physical KV layout differs')
    shape_errors=list(errors)
    iterations=fixture['job']['warmups']+fixture['job']['repetitions']
    if len(stages)!=(iterations+1)*len(expected): errors.append('missing or extra forwards')
    for record in stages:
        if not record.get('greedy_match'): errors.append(f'{record["iteration"]}/{record["step"]}: greedy differs')
        if record.get('max_logprob_difference')!=0: errors.append(f'{record["iteration"]}/{record["step"]}: logprob differs')
        if not math.isfinite(record['forward_ms']) or record['forward_ms']<=0: errors.append('invalid device timing')
    full=[r['full_vocabulary_max_logit_difference'] for r in observed if 'full_vocabulary_max_logit_difference' in r]
    if not full or any(x!=0 for x in full): errors.append('full-vocabulary prefill logits differ or are missing')
    shape=[{k:r[k] for k in FIELDS} for r in observed]
    return dict(status='fail' if errors else 'pass',errors=errors,shape_errors=shape_errors,
                shape_sha256=hashlib.sha256(json.dumps(shape,sort_keys=True,separators=(',',':')).encode()).hexdigest(),
                complete_prefill_logits_equal=bool(full) and all(x==0 for x in full),
                performance_qualified=False)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('fixture',type=Path);p.add_argument('native',type=Path)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    result=compare(json.loads(a.fixture.read_text()),[json.loads(line) for line in a.native.read_text().splitlines()])
    with a.output.open('x') as f: json.dump(result,f,indent=2)
    print(json.dumps(result,indent=2))
    raise SystemExit(0 if result['status']=='pass' else 1)

if __name__=='__main__': main()
