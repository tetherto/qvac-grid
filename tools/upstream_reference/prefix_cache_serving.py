#!/usr/bin/env python3
"""Full-model HTTP prefix-cache lifecycle parity at one controlled request at a time."""
import argparse
import json
import math
from pathlib import Path
import random
import time
import urllib.request
import urllib.error


def call(url, endpoint, payload):
    request = urllib.request.Request(url + endpoint, data=json.dumps(payload).encode(),
                                     headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(request, timeout=1800) as response:
        body = response.read()
    try: return json.loads(body)
    except json.JSONDecodeError: return {'text': body.decode()}


def flush(url, attempts=None):
    last = None
    for _ in range(100):
        try:
            last = call(url, '/flush_cache', {})
        except urllib.error.HTTPError as error:
            body = error.read().decode()
            if error.code not in (400, 409) or not any(
                    word in body.lower() for word in ('busy', 'running', 'pending', 'flush')): raise
            last = {'busy': body}
        if attempts is not None:
            attempts.append(last)
        text = json.dumps(last).lower()
        if 'false' not in text and 'busy' not in text and 'fail' not in text: return last
        time.sleep(.1)
    raise RuntimeError(f'cache failed to become idle: {last}')


def generate(url, ids, count=16):
    return call(url, '/generate', dict(input_ids=ids, return_logprob=True,
        logprob_start_len=-1, sampling_params=dict(temperature=0, max_new_tokens=count, ignore_eos=True)))


def record(args):
    rng = random.Random(104729)
    seed = json.loads(args.probe.read_text())
    vocabulary = sorted({token for case in seed['cases'] for token in case['input_ids']})
    def prompt(n): return rng.choices(vocabulary, k=n)
    result = dict(arguments=vars(args) | {'probe': str(args.probe), 'out': str(args.out)}, cases=[])
    def run(name, ids):
        response = generate(args.url, ids)
        meta = response['meta_info']
        ids_out = response.get('output_ids') or [x[1] for x in meta['output_token_logprobs']]
        result['cases'].append(dict(name=name, input_ids=ids, output_ids=ids_out,
                                    logprobs=meta['output_token_logprobs'], cached_tokens=meta['cached_tokens']))
        args.out.write_text(json.dumps(result, indent=1))
        print(name, 'cached=', meta['cached_tokens'], flush=True)
    flush(args.url)
    # Include one token after a recurrent checkpoint so an identical prompt
    # can reuse that checkpoint while still recomputing its final token.
    base = prompt(1025)
    run('cold', base); run('repeated', base)
    run('branch-a', base + prompt(64)); run('branch-b', base + prompt(64))
    long = prompt(args.chunk + 257)
    run('chunked', long); run('chunked-repeated', long)
    # Exceed the configured token capacity using unrelated prefixes.
    eviction_seed = prompt(1024)
    run('eviction-seed', eviction_seed)
    for i in range(args.kv_capacity // 1024 + 4): run(f'evict-{i}', prompt(1024))
    run('after-eviction', eviction_seed)
    # Closing an active stream exercises ordinary HTTP disconnect cancellation.
    payload = dict(input_ids=base, stream=True,
                   sampling_params=dict(temperature=0, max_new_tokens=512, ignore_eos=True))
    request = urllib.request.Request(args.url + '/generate', data=json.dumps(payload).encode(),
                                    headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(request, timeout=1800) as response:
        for line in response:
            if line.startswith(b'data:'):
                result['cancelled_first_chunk'] = line.decode().strip()
                break
    if getattr(args, 'cancel_reuse', False):
        # Exercise cached state before flushing it away. This is an ordinary
        # request after disconnect; execution traces establish its batch shape.
        run('after-cancel-reuse', base)
    flush(args.url)
    run('after-cancel-flush', base)
    run('after-cancel-repeat', base)
    flush(args.url)
    run('after-flush', base)
    assert result['cases'][-1]['cached_tokens'] == 0
    assert next(x for x in result['cases'] if x['name'] == 'repeated')['cached_tokens'] > 0
    assert next(x for x in result['cases'] if x['name'] == 'after-eviction')['cached_tokens'] == 0
    result['status'] = 'completed'
    args.out.write_text(json.dumps(result, indent=1))


def compare(a, b, logprob_atol=1e-5):
    if a.get('status') != 'completed' or b.get('status') != 'completed':
        raise ValueError('incomplete lifecycle evidence')
    if len(a['cases']) != len(b['cases']): raise ValueError('case count differs')
    errors = []
    differences = []
    for left, right in zip(a['cases'], b['cases']):
        for field in ('name', 'input_ids', 'output_ids', 'cached_tokens'):
            if left[field] != right[field]: errors.append(f"{left['name']}: {field} differs")
        if len(left['logprobs']) != len(right['logprobs']):
            errors.append(f"{left['name']}: logprob count differs")
        for x, y in zip(left['logprobs'], right['logprobs']):
            if x[0] is None or y[0] is None:
                errors.append(f"{left['name']}: null output logprob")
                continue
            difference = abs(x[0] - y[0])
            differences.append(difference)
            if not math.isfinite(difference) or difference > logprob_atol:
                errors.append(f"{left['name']}: logprob difference {difference} exceeds {logprob_atol}")
    return dict(status='pass' if not errors else 'fail', errors=errors,
                logprob_atol=logprob_atol, logprob_max_abs_diff=max(differences, default=0))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='action', required=True)
    r = sub.add_parser('record'); r.add_argument('--url', required=True)
    r.add_argument('--probe', type=Path, required=True); r.add_argument('--out', type=Path, required=True)
    r.add_argument('--kv-capacity', type=int, required=True); r.add_argument('--chunk', type=int, required=True)
    r.add_argument('--cancel-reuse', action='store_true',
                   help='also verify prefix reuse after cancellation before flushing')
    c = sub.add_parser('compare'); c.add_argument('upstream', type=Path); c.add_argument('native', type=Path)
    c.add_argument('--logprob-atol', type=float, default=1e-5)
    a = p.parse_args()
    if a.action == 'record': record(a)
    else:
        result = compare(json.loads(a.upstream.read_text()), json.loads(a.native.read_text()), a.logprob_atol)
        print(json.dumps(result, indent=2))
        raise SystemExit(0 if result['status'] == 'pass' else 1)

if __name__ == '__main__': main()
