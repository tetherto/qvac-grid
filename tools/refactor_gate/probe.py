"""Fixed probe corpus and request, parameterized for the gate."""
import concurrent.futures
import json
import urllib.request

TEXTS = [
    'Explain why the sky appears blue in three sentences.',
    'What is 17 multiplied by 23? Show the calculation.',
    'Write a Python function that checks whether a string is a palindrome.',
    'List five vegetables commonly used in Italian cooking.',
    'Translate into French: The train arrives tomorrow morning.',
    'Describe the difference between a process and a thread.',
    'Complete this sequence and explain: 2, 4, 8, 16,',
    'Give two reasons to write automated software tests.',
    'Summarize the water cycle in a short paragraph.',
    'Write a short story about a cat finding a lost key.'
]

PARITY_SCHEMA = 'ordered-c8-v2'


def _response(result, outputs, prompt_ids=None, acceptance=None):
    meta = result.get('meta_info', {})
    ids = result.get('output_ids')
    logs = meta.get('output_token_logprobs')
    top = meta.get('output_top_logprobs')
    if not ids or len(ids) != outputs or not logs or len(logs) != outputs or not top or len(top) != outputs:
        raise ValueError('missing tokens/logprobs or incomplete generation')
    counters = {key: meta[key] for key in ("spec_verify_ct", "spec_accept_length",
        "spec_accept_rate", "spec_num_correct_drafts", "spec_num_proposed_drafts") if key in meta}
    if acceptance is not None and counters:
        acceptance.append(dict(input_ids=prompt_ids, output_ids=ids, **counters))
    return dict(output_ids=ids, output_token_logprobs=logs, output_top_logprobs=top)


def request(url, ids, outputs=64, acceptance=None, *, batch=False):
    payload = {'input_ids': ids, 'sampling_params': {'temperature': 0.0,
        'max_new_tokens': outputs, 'ignore_eos': True}, 'return_logprob': True,
        'logprob_start_len': -1, 'top_logprobs_num': 3, 'stream': False}
    req = urllib.request.Request(url + '/generate', data=json.dumps(payload).encode(),
                                headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=600) as response:
        result = json.load(response)
    if batch:
        if not isinstance(result, list) or len(result) != len(ids):
            raise ValueError('incomplete batch generation')
        return [_response(row, outputs, prompt_ids, acceptance) for row, prompt_ids in zip(result, ids)]
    return _response(result, outputs, ids, acceptance)


def run(url, prompts, flush, acceptance=None):
    result = {}
    for concurrency in (1, 8):
        flush(url)
        request(url, prompts[0])
        counters = [] if acceptance is not None else None
        with concurrent.futures.ThreadPoolExecutor(concurrency) as pool:
            key = '1' if concurrency == 1 else '8_async'
            result[key] = list(pool.map(lambda ids: request(url, ids, acceptance=counters), prompts))
        if acceptance is not None:
            acceptance.extend(dict(cell=key, concurrency=concurrency, **row) for row in counters)
    # A batched /generate is one ordered ingress message. Free-running HTTP
    # threads can reach scheduler epochs in different partitions even when
    # repeated references happen to agree. Keep those outputs as diagnostics;
    # compare C8 arithmetic with the same ordered partition on both engines.
    result['8'] = []
    result['c8_partitions'] = []
    for start in range(0, len(prompts), 8):
        partition = list(range(start, min(start + 8, len(prompts))))
        flush(url)
        request(url, prompts[0])
        counters = [] if acceptance is not None else None
        result['8'].extend(request(url, [prompts[i] for i in partition], batch=True, acceptance=counters))
        result['c8_partitions'].append(partition)
        if acceptance is not None:
            acceptance.extend(dict(cell='8', concurrency=8, **row) for row in counters)
    return result
