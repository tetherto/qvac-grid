#!/usr/bin/env python3
"""Replay SGLang-stable natural-language cases against a running native server.

QVAC_GRID_TEST_QWEN_DETERMINISTIC_URL names a Qwen4Exp TP2 server with
--enable-deterministic-inference and the reference checkpoint/configuration.
QVAC_GRID_TEST_QWEN_LOGPROB_REFERENCE is the immutable reference
responses.json from repeated matched /generate requests, each repeat after a
cache flush. The replay flushes once and runs the cells in reference order.
Stability is selected solely from the reference repeats, never by native
agreement. Every stable cell is replayed.
"""
import collections
import json
import os
from pathlib import Path
import struct
import urllib.request


def fp32_logprobs(values):
    return [(struct.pack('f', value), token) for value, token, *_ in values]


def normalized(row):
    info = row['meta_info']
    return (row['output_ids'], fp32_logprobs(info['output_token_logprobs']),
            [fp32_logprobs(x) for x in info['output_top_logprobs']])


def main():
    url = os.environ.get('QVAC_GRID_TEST_QWEN_DETERMINISTIC_URL', '').rstrip('/')
    reference = Path(os.environ.get('QVAC_GRID_TEST_QWEN_LOGPROB_REFERENCE', ''))
    if not url or not reference.is_file():
        print('QVAC_GRID_TEST_SKIPPED: provide the native URL and upstream response file')
        return
    with reference.open() as f:
        records = json.load(f)
    groups = collections.defaultdict(list)
    for record in records:
        groups[(record['length'], record['count'])].append(record)
    # The reference repeats each start from an empty cache (the probe flushes
    # before every repeat) and run the cells in order, so later cells can hit
    # earlier prefixes. Replay from the same state: cached prefixes change
    # deterministic results.
    flush = urllib.request.Request(url + '/flush_cache?timeout=60', data=b'')
    with urllib.request.urlopen(flush, timeout=90) as response:
        response.read()
    checked = unstable = 0
    for (length, count), repeats in groups.items():
        if len(repeats) < 3:
            raise AssertionError('reference requires at least three identical-input repeats')
        first = repeats[0]
        if any(x['input_ids'] != first['input_ids'] for x in repeats):
            raise AssertionError('reference repeat inputs differ')
        expected = [normalized(x) for x in first['responses']]
        if any([normalized(x) for x in repeat['responses']] != expected for repeat in repeats):
            unstable += count
            continue
        prompts = first['input_ids']
        payload = dict(input_ids=prompts if count > 1 else prompts[0],
                       sampling_params=dict(temperature=0, max_new_tokens=128, ignore_eos=False),
                       return_logprob=True, top_logprobs_num=10, logprob_start_len=-1)
        request = urllib.request.Request(url + '/generate', json.dumps(payload).encode(),
                                         {'Content-Type': 'application/json'})
        with urllib.request.urlopen(request, timeout=600) as response:
            actual = json.load(response)
        actual = actual if isinstance(actual, list) else [actual]
        if [normalized(x) for x in actual] != expected:
            raise AssertionError(f'upstream token/logprob mismatch: prompt_length={length}, batch={count}')
        checked += count
    if checked == 0:
        raise AssertionError('reference contains no stable cases')
    print(f'exact_token_and_logprob_cases={checked} upstream_unstable_cases={unstable}')


if __name__ == '__main__':
    main()
