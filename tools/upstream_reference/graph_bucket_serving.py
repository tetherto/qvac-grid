#!/usr/bin/env python3
"""Record real-server greedy/logprob behavior across changing graph buckets.

This is a correctness test, not a fixed-shape performance comparison. The
execution trace must independently establish the actual computational shapes.
"""
import argparse
import json
from pathlib import Path
import random
from prefix_cache_serving import call, flush, compare


def record(args):
    seed = json.loads(args.probe.read_text())
    vocabulary = sorted({t for c in seed['cases'] for t in c['input_ids']})
    rng = random.Random(8191)
    result = {'cases': [], 'batches': []}
    for step, size in enumerate(args.batches):
        flush(args.url)
        prompts = [rng.choices(vocabulary, k=63 + (i + step) % 4) for i in range(size)]
        response = call(args.url, '/generate', dict(input_ids=prompts, return_logprob=True,
            logprob_start_len=-1, sampling_params=dict(temperature=0, max_new_tokens=32, ignore_eos=True)))
        if not isinstance(response, list) or len(response) != size:
            raise ValueError('explicit batch response shape differs')
        result['batches'].append({'step': step, 'size': size, 'lengths': list(map(len, prompts))})
        for i, (prompt, row) in enumerate(zip(prompts, response)):
            meta = row['meta_info']
            result['cases'].append(dict(name=f'{step}/{size}/{i}', input_ids=prompt,
                output_ids=row.get('output_ids') or [x[1] for x in meta['output_token_logprobs']],
                logprobs=meta['output_token_logprobs'], cached_tokens=meta['cached_tokens']))
        args.out.write_text(json.dumps(result))
        print('completed batch', step, size, flush=True)
    result['status'] = 'completed'
    args.out.write_text(json.dumps(result))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--url', required=True)
    p.add_argument('--probe', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--batches', type=int, nargs='+', default=[1, 2, 3, 4, 5, 8, 2, 1])
    p.add_argument('--reference', type=Path)
    a = p.parse_args()
    record(a)
    if a.reference:
        verdict = compare(json.loads(a.reference.read_text()), json.loads(a.out.read_text()))
        print(json.dumps(verdict, indent=2))
        raise SystemExit(0 if verdict['status'] == 'pass' else 1)

if __name__ == '__main__': main()
