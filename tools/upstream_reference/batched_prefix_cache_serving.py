#!/usr/bin/env python3
"""Compare cold, cached and flushed batched requests with the same SGLang phases.

A prefix hit changes the prefill length and may change recurrent-state rounding.
Cold-versus-cached equality is an observation, not a parity contract.
Every phase still requires matching greedy IDs, logprobs and cache-hit counts.
"""
import argparse
import json
from pathlib import Path
from prefix_cache_serving import call, flush, compare as compare_lifecycle

PHASES = ('cold', 'cached', 'after_flush')


def validate(record):
    if record.get('status') != 'completed':
        raise ValueError('incomplete batched prefix evidence')
    payload = record['request']
    prompts = payload['input_ids']
    if not prompts or any(not isinstance(row, list) or not row for row in prompts):
        raise ValueError('expected nonempty batch of token-ID prompts')
    if payload['sampling_params'].get('temperature') != 0:
        raise ValueError('prefix parity requires greedy sampling')
    count = payload['sampling_params']['max_new_tokens']
    batch = len(prompts)
    cases = record['cases']
    if len(cases) != batch * len(PHASES):
        raise ValueError('missing or extra prefix phase rows')
    for index, case in enumerate(cases):
        phase, row = PHASES[index // batch], index % batch
        if case['name'] != f'{phase}/{row}' or case['input_ids'] != prompts[row]:
            raise ValueError('prefix phase/input order differs')
        if len(case['output_ids']) != count or len(case['logprobs']) != count:
            raise ValueError('incomplete generated tokens or logprobs')
        if [entry[1] for entry in case['logprobs']] != case['output_ids']:
            raise ValueError('logprob token IDs differ from generated tokens')
        hits = case['cached_tokens']
        if not isinstance(hits, int) or hits < 0 or hits >= len(prompts[row]):
            raise ValueError('invalid prefix-hit count')
        if phase != 'cached' and hits != 0:
            raise ValueError('cache flush did not clear prefix hits')
    if not any(case['cached_tokens'] > 0 for case in cases[batch:2 * batch]):
        raise ValueError('cached phase has no prefix hits')


def observations(record):
    batch = len(record['request']['input_ids'])
    rows = record['cases']
    return dict(cold_cached_equal=[rows[i]['output_ids'] == rows[batch+i]['output_ids']
                                  for i in range(batch)],
                cached_tokens=[row['cached_tokens'] for row in rows[batch:2*batch]])


def record(url, payload, output):
    output = Path(output)
    result = dict(request=payload, cases=[], flush_attempts={}, status='incomplete')
    # Never overwrite a failed or unfavorable attempt.
    with output.open('x') as f:
        json.dump(result, f, indent=2)
    try:
        for phase in PHASES:
            if phase != 'cached':
                attempts = result['flush_attempts'][phase] = []
                flush(url, attempts)
            rows = call(url, '/generate', payload)
            if not isinstance(rows, list) or len(rows) != len(payload['input_ids']):
                raise ValueError('HTTP batch response shape differs')
            for i, row in enumerate(rows):
                meta = row['meta_info']
                ids = row.get('output_ids') or [x[1] for x in meta['output_token_logprobs']]
                result['cases'].append(dict(name=f'{phase}/{i}', input_ids=payload['input_ids'][i],
                    output_ids=ids, logprobs=meta['output_token_logprobs'], cached_tokens=meta['cached_tokens'],
                    request_id=meta.get('id')))
            output.write_text(json.dumps(result, indent=2))
        result['status'] = 'completed'
        validate(result)
        result['observations'] = observations(result)
    except BaseException as error:
        result.update(status='fail', error=repr(error))
        raise
    finally:
        output.write_text(json.dumps(result, indent=2))
    return result


def compare(reference, native, logprob_atol=1e-5):
    validate(reference)
    validate(native)
    if reference['request'] != native['request']:
        raise ValueError('requests/sampling settings differ')
    result = compare_lifecycle(reference, native, logprob_atol)
    result.update(reference_observations=observations(reference),
                  native_observations=observations(native), performance_qualified=False)
    return result


def execution_shapes(record, events):
    """Join actual prefill execution to HTTP IDs, including chunk/split order.

    These observations do not equate HTTP concurrency with internal shapes.
    They can detect a changed schedule across repeats; the fixed-shape
    fixtures remain the separate contract for computational shape parity.
    """
    names = {case.get('request_id'): case['name'] for case in record['cases']}
    if None in names or len(names) != len(record['cases']):
        raise ValueError('missing or duplicate HTTP request identity')
    result = {phase: [] for phase in PHASES}
    observed = set()
    fields = ('real_batch', 'padded_batch', 'real_tokens', 'padded_tokens',
              'extend_lengths', 'prefix_lengths')
    for event in events:
        if event.get('mode') != 'prefill':
            continue
        ids = event['request_ids']
        if not any(rid in names for rid in ids):
            continue
        if not all(rid in names for rid in ids):
            raise ValueError('prefill contains unrelated requests')
        rows = [names[rid] for rid in ids]
        phases = {row.split('/')[0] for row in rows}
        if len(phases) != 1:
            raise ValueError('prefill mixes HTTP lifecycle phases')
        shape = {field: event[field] for field in fields}
        shape['rows'] = rows
        result[next(iter(phases))].append(shape)
        observed.update(ids)
    if observed != set(names):
        raise ValueError('missing prefill execution evidence')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    record_parser = sub.add_parser('record')
    record_parser.add_argument('--url', required=True)
    record_parser.add_argument('--request', type=Path, required=True)
    record_parser.add_argument('--output', type=Path, required=True)
    compare_parser = sub.add_parser('compare')
    compare_parser.add_argument('reference', type=Path)
    compare_parser.add_argument('native', type=Path)
    compare_parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.action == 'record':
        record(args.url, json.loads(args.request.read_text()), args.output)
    else:
        result = compare(json.loads(args.reference.read_text()), json.loads(args.native.read_text()))
        with args.output.open('x') as f:
            json.dump(result, f, indent=2)
        print(json.dumps(result, indent=2))
        raise SystemExit(result['status'] != 'pass')


if __name__ == '__main__':
    main()
