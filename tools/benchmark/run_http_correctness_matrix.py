#!/usr/bin/env python3
"""Finite HTTP correctness diagnostics; never a latency/performance qualification.

Replay the same explicit batches and arrival events on each real server. Keep
response differences separate from fixed-shape parity: HTTP schedules may differ.
No forward observer is required or execution-shape equivalence inferred.
"""
import argparse
import asyncio
import json
import math
from pathlib import Path
import subprocess
import sys
import time
import urllib.request

from campaign_engine import container_status
from freeze_token_corpus import workload_prompt
from replay_http_trace import execute, summarize
from run_campaign import expand
from run_correctness_matrix import cells, save, sha

sys.path.insert(0, str(Path(__file__).parents[1] / 'upstream_reference'))
from prefix_cache_serving import call, flush


def requests(corpus, cell, suite):
    size, length, cache = cell['size'], cell['input_tokens'], cell['cache']
    count = size if suite == 'http-batch' else 2 * size
    prompts = []
    for i in range(count):
        index = i % size if cache == 'repeated' else size + i
        prompts.append(workload_prompt(corpus, index, length, cache, size))
    sampling = dict(temperature=0, ignore_eos=True, max_new_tokens=cell['output_tokens'])
    events = []
    width = size if suite == 'http-batch' else 1
    for i in range(0, count, width):
        ids = [f'{suite}-{cell["key"]}-{j}' for j in range(i, i + width)]
        events.append(dict(id=str(i), arrival_s=0.01 * i,
            payload=dict(rid=ids if width == size and suite == 'http-batch' else ids[0],
                input_ids=prompts[i:i+width] if suite == 'http-batch' else prompts[i],
                sampling_params=sampling, stream=True, return_logprob=True, logprob_start_len=-1)))
    seeds = []
    if cache == 'repeated':
        seeds = [workload_prompt(corpus, i, length, 'repeated', size) for i in range(size)]
    elif cache == 'shared-prefix':
        seeds = [corpus[i]['input_ids'][:length] for i in range(min(8, size))]
    return events, seeds


def response_rows(summary):
    rows = {}
    for row in summary['requests']:
        meta = row['meta_info']
        logprobs = meta.get('output_token_logprobs', [])
        if (len(logprobs) != len(row['output_ids']) or
                [v[1] for v in logprobs] != row['output_ids'] or
                any(v[0] is None or not math.isfinite(v[0]) for v in logprobs)):
            raise ValueError('missing, nonfinite or misaligned output logprobs')
        if type(meta.get('cached_tokens')) is not int or meta['cached_tokens'] < 0:
            raise ValueError('missing or invalid prefix-cache hit count')
        rows[f'{row["event_id"]}/{row["index"]}'] = dict(output_ids=row['output_ids'],
            logprobs=[v[0] for v in logprobs], cached_tokens=meta.get('cached_tokens'))
    return rows


def run(config, root, engines):
    root.mkdir(parents=True, exist_ok=True)
    plan = dict(configuration=config, cells=cells(), engines=engines, tp=[1, 2],
                suites=['http-batch', 'http-trace'], tool_sha256=sha(__file__),
                diagnostic_only=True, performance_qualified=False,
                arrival_interval_seconds=0.01, continuous_requests_per_size=2)
    path = root / 'plan.json'
    if path.exists():
        if json.loads(path.read_text()) != plan:
            raise ValueError('frozen HTTP correctness plan differs')
    else:
        save(path, plan)
    if sha(config['corpus_path']) != config['corpus_sha256']:
        raise ValueError('frozen corpus changed')
    for record in config.get('files', []):
        if sha(record['path']) != record['sha256']:
            raise ValueError('recorded input changed: ' + record['path'])
    corpus = []
    with Path(config['corpus_path']).open() as stream:
        for line in stream:
            corpus.append(json.loads(line))
            if len(corpus) == 192:
                break
    for tp in plan['tp']:
        for engine in engines:
            directory = root / f'tp{tp}' / engine
            directory.mkdir(parents=True, exist_ok=True)
            profile = config['engine_profiles'][engine]
            name = f'qvac-http-correctness-{sha(path)[:8]}-tp{tp}-{engine}'
            values = dict(tp=tp, devices=config['host']['device_sets'][str(tp)],
                          run=str(directory), server_name=name)
            url = profile['url']
            try:
                if not (directory / 'command.json').exists():
                    command = expand(profile['server_launch'], values)
                    save(directory / 'command.json', command)
                    with (directory / 'launch.log').open('x') as log:
                        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
                # Resumption never restarts an attempted server or replaces cells.
                deadline = time.monotonic() + 3600
                while time.monotonic() < deadline:
                    if not (container_status(name) or {}).get('Running'):
                        raise RuntimeError('server ended; retained without restart')
                    try:
                        with urllib.request.urlopen(url + '/health', timeout=5) as response:
                            if response.status == 200:
                                break
                    except OSError:
                        pass
                    time.sleep(1)
                else:
                    raise TimeoutError('server did not become ready')
                for suite in plan['suites']:
                    for cell in plan['cells']:
                        output = directory / suite / cell['key']
                        if output.exists():
                            continue  # Failed/incomplete attempts are never silently retried.
                        output.mkdir(parents=True)
                        events, seeds = requests(corpus, cell, suite)
                        trace = dict(events=events, size=cell['size'], suite=suite)
                        save(output / 'trace.json', trace)
                        try:
                            flush(url)
                            if seeds:
                                seed_payload = dict(input_ids=seeds, sampling_params=dict(
                                    temperature=0, max_new_tokens=2, ignore_eos=True))
                                save(output / 'seed-request.json', seed_payload)
                                save(output / 'seed-response.json', call(url, '/generate', seed_payload))
                            with (output / 'http.jsonl').open('x') as stream:
                                asyncio.run(execute(url, events, stream, 7200))
                            summary = summarize([json.loads(line) for line in
                                                 (output / 'http.jsonl').read_text().splitlines()])
                            rows = response_rows(summary)
                            result = dict(status='fail' if summary['failures'] else 'completed',
                                failures=summary['failures'], responses=rows, execution_observed=False,
                                performance_qualified=False, request_p99_eligible=False)
                            reference = root / f'tp{tp}' / 'pinned-matched' / suite / cell['key'] / 'result.json'
                            if engine != 'pinned-matched' and reference.exists():
                                ref = json.loads(reference.read_text())
                                result['response_differences'] = [key for key in set(rows) | set(ref.get('responses', {}))
                                    if rows.get(key) != ref.get('responses', {}).get(key)]
                                for field in ('output_ids', 'logprobs', 'cached_tokens'):
                                    result[field + '_equal'] = set(rows) == set(ref.get('responses', {})) and all(
                                        row[field] == ref['responses'][key][field] for key, row in rows.items())
                                result['parity_verdict'] = 'unqualified: use controlled fixed-shape verdicts'
                        except Exception as error:
                            result = dict(status='fail', error=f'{type(error).__name__}: {error}',
                                          performance_qualified=False)
                        save(output / 'result.json', result)
            except Exception as error:
                if not (directory / 'failure.json').exists():
                    save(directory / 'failure.json', dict(error=f'{type(error).__name__}: {error}'))
            finally:
                state = container_status(name)
                if state and state['Running']:
                    subprocess.run(['docker', 'stop', '--timeout', '30', name], check=True)
                if not (directory / 'container.log').exists():
                    with (directory / 'container.log').open('x') as stream:
                        subprocess.run(['docker', 'logs', name], stdout=stream, stderr=subprocess.STDOUT)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--configuration', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--engines', nargs='+', default=['pinned-matched', 'native', 'latest-matched'])
    args = parser.parse_args()
    run(json.loads(args.configuration.read_text()), args.output.resolve(), args.engines)
