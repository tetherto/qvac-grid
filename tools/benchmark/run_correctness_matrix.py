#!/usr/bin/env python3
"""Resumable correctness-only matrix through the production fixed runners.

This deliberately does not emit performance metrics or qualify a benchmark.
Every attempted container and failed cell is retained. HTTP cache validation
is a separate suite; resident state here does not prove radix-cache hits.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

from campaign_engine import container_status
from compare_controlled_sampling import compare as compare_sampling
from fixed_evidence import correctness, read_rows
from freeze_token_corpus import workload_prompt
from run_campaign import expand

SIZES = (1, 2, 4, 8, 16, 32, 64)
PROFILES = ((128, 32), (1024, 256), (8192, 256), (32768, 512))
CACHES = ('miss', 'repeated', 'shared-prefix')


def cells():
    return [dict(size=size, input_tokens=n, output_tokens=m, cache=cache,
                 key=f'b{size}-i{n}-o{m}-{cache}')
            for size in SIZES for n, m in PROFILES for cache in CACHES]


def save(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def qualify_reference(candidate, reference):
    """A matching single fixture cannot qualify an unstable reference cell."""
    result = dict(candidate, candidate_status=candidate['status'],
                  reference_repeatability=reference.get('status', 'unqualified'))
    if result['reference_repeatability'] != 'pass':
        result.update(status='unqualified',
                      reference_error='pinned reference did not pass identical-shape repetitions')
    return result


def run(config, root, engines, tp_sizes=(1, 2)):
    if (not tp_sizes or len(set(tp_sizes)) != len(tp_sizes) or
            any(type(tp) != int or tp <= 0 for tp in tp_sizes)):
        raise ValueError('tensor parallel sizes must be unique positive integers')
    root.mkdir(parents=True, exist_ok=True)
    plan = dict(configuration=config, engines=engines, cells=cells(), tp=list(tp_sizes),
                diagnostic_only=True, performance_qualified=False, warmups=1, repetitions=1,
                tool_sha256=sha(__file__))
    path = root / 'plan.json'
    if path.exists():
        if json.loads(path.read_text()) != plan:
            raise ValueError('frozen correctness plan differs; use a new evidence directory')
    else:
        save(path, plan)
    if sha(config['corpus_path']) != config['corpus_sha256']:
        raise ValueError('frozen token corpus changed')
    for record in config.get('files', []):
        if sha(record['path']) != record['sha256']:
            raise ValueError('recorded input changed: ' + record['path'])
    # Only the first 64 frozen rows are required for explicit fixed batches.
    corpus = []
    with Path(config['corpus_path']).open() as stream:
        for line in stream:
            corpus.append(json.loads(line))
            if len(corpus) == max(SIZES):
                break
    for tp in plan['tp']:
        for engine in engines:
            directory = root / f'tp{tp}' / engine
            directory.mkdir(parents=True, exist_ok=True)
            reference = root / f'tp{tp}' / 'pinned-matched'
            native = engine == 'native'
            name = f'qvac-correctness-{sha(path)[:10]}-tp{tp}-{engine}'
            values = dict(tp=tp, devices=config['host']['device_sets'][str(tp)],
                          run=str(directory), jobs=str(directory / 'jobs.json'), fixed_name=name)
            command = expand(config['engine_profiles'][engine]['fixed_launch'], values)
            if not (directory / 'command.json').exists():
                jobs = []
                for cell in plan['cells']:
                    output = directory / 'fixed' / cell['key']
                    fixture = reference / 'fixed' / cell['key'] / 'fixture-rank-0.json'
                    if engine != 'pinned-matched' and not fixture.is_file():
                        continue  # Missing reference is recorded as an unqualified cell below.
                    if native:
                        output.mkdir(parents=True, exist_ok=True)
                        jobs.append(dict(fixture=str(fixture), output=str(output / 'native.jsonl')))
                    else:
                        length, cache = cell['input_tokens'], cell['cache']
                        job = dict(diagnostic_only=True,
                            input_ids=[workload_prompt(corpus, i, length, cache, cell['size'])
                                       for i in range(cell['size'])],
                            output_tokens=cell['output_tokens'],
                            resident_prefix_tokens=0 if cache == 'miss' else length - 1
                                if cache == 'repeated' else length * 3 // 4,
                            chunked_prefill_size=config['resolved_settings']['chunked_prefill_size'],
                            warmups=plan['warmups'], repetitions=plan['repetitions'], output=str(output),
                            sampling_validation=dict(draws=config.get('sampling_draws', 2048), seed=1234))
                        if engine != 'pinned-matched':
                            job['reference_fixture'] = str(fixture)
                        jobs.append(job)
                save(directory / 'jobs.json', jobs)
                save(directory / 'command.json', command)
                with (directory / 'launch.log').open('x') as log:
                    result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT) if jobs else None
                save(directory / 'launch.json', dict(returncode=result.returncode if result else None))
            if not (directory / 'exit.json').exists():
                state = container_status(name)
                if state and state['Running']:
                    subprocess.run(['docker', 'wait', name], check=True, stdout=subprocess.DEVNULL)
                    state = container_status(name)
                save(directory / 'exit.json', state)
                with (directory / 'container.log').open('x') as log:
                    subprocess.run(['docker', 'logs', name], stdout=log, stderr=subprocess.STDOUT)
            for cell in plan['cells']:
                result_path = directory / (cell['key'] + '.result.json')
                if result_path.exists():
                    continue
                output = directory / 'fixed' / cell['key']
                ref = reference / 'fixed' / cell['key']
                try:
                    fixture = (ref if native else output) / 'fixture-rank-0.json'
                    ranks = [read_rows(output / 'native.jsonl')] if native else [
                        read_rows(output / f'rank-{rank}.jsonl') for rank in range(tp)]
                    metadata = json.loads(fixture.read_text())
                    expected = [(iteration, step)
                        for iteration in range(-1, metadata['job']['warmups'] + metadata['job']['repetitions'])
                        for step in range(len(metadata['steps']))]
                    for rows in ranks:
                        if [(r['iteration'], r['step']) for r in rows if 'step' in r] != expected:
                            raise ValueError('missing, extra or reordered production forwards')
                    verdict = correctness(ref / 'fixture-rank-0.json', fixture, ranks[0], native)
                    if not native:
                        shapes = [[(r['iteration'], r['step'], r['shape_sha256'])
                                   for r in rows if 'step' in r] for rows in ranks]
                        if any(shape != shapes[0] for shape in shapes):
                            verdict['shape'] = 'fail'
                    sf = json.loads((ref / 'sampling-fixture.json').read_text())
                    if sha(ref / sf['logits_file']) != sf['logits_sha256']:
                        raise ValueError('reference sampling logits changed')
                    if not native:
                        candidate = json.loads((output / 'sampling-fixture.json').read_text())
                        if any(candidate[field] != sf[field] for field in ('logits_sha256', 'batch', 'vocab', 'cases')):
                            raise ValueError('controlled sampling inputs differ')
                    sampling = compare_sampling(sf, json.loads((ref / 'sampling-upstream.json').read_text()),
                        json.loads((output / ('native-sampling.json' if native else 'sampling-upstream.json')).read_text()))
                    verdict['sampling_distribution'] = sampling['status']
                    result = dict(status='pass' if all(verdict[k] == 'pass' for k in
                        ('greedy_tokens', 'logprobs', 'shape', 'sampling_distribution')) else 'fail',
                        verdict=verdict, sampling=sampling)
                except Exception as error:
                    result = dict(status='unqualified', error=f'{type(error).__name__}: {error}')
                if engine != 'pinned-matched':
                    reference_result = reference / (cell['key'] + '.result.json')
                    baseline = (json.loads(reference_result.read_text()) if reference_result.is_file()
                                else dict(status='unqualified'))
                    result = qualify_reference(result, baseline)
                save(result_path, dict(cell=cell, tp=tp, engine=engine,
                                      performance_qualified=False, **result))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--configuration', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--engines', nargs='+', default=['pinned-matched', 'native', 'latest-matched'])
    parser.add_argument('--tp-sizes', nargs='+', type=int, default=[1, 2])
    args = parser.parse_args()
    run(json.loads(args.configuration.read_text()), args.output.resolve(), args.engines, args.tp_sizes)
