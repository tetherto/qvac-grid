#!/usr/bin/env python3
"""Freeze deterministic, varied token IDs using the checkpoint's tokenizer.

The corpus is synthetic: independently sampled text fragments cover prose,
code, arithmetic, tables and several languages. It is not a quality dataset.
Every row has a distinct leading identifier; cache workloads are derived
explicitly from these rows rather than relying on accidental prompt overlap.
"""
import argparse
import hashlib
import json
from pathlib import Path
import random

FRAGMENTS = (
    'Explain how a water pump moves liquid through a pipe. Compare pressure, flow rate and energy loss.\n',
    'A library lends books for three weeks. Describe a fair policy for renewals, reservations and damaged items.\n',
    'def merge_sorted(left, right):\n    result = []\n    while left and right:\n        result.append((left if left[0] < right[0] else right).pop(0))\n    return result + left + right\n',
    'SELECT region, SUM(quantity * unit_price) AS revenue FROM orders GROUP BY region ORDER BY revenue DESC;\n',
    'For x in the interval [0, 1], integrate x squared and explain each step. Check the result by differentiation.\n',
    '| Material | Mass (kg) | Temperature (C) |\n| copper | 4.25 | 18.0 |\n| steel | 7.50 | 22.5 |\n',
    'Il treno attraversa la valle mentre il sole illumina le montagne. Riassumi la scena e descrivi il paesaggio.\n',
    'Le jardin contient des arbres fruitiers et des fleurs. Explique comment organiser un arrosage régulier.\n',
    'La ciudad construye un nuevo puente. Describe las etapas del proyecto y cómo medir su progreso.\n',
    '数列の最初の項と漸化式が与えられています。計算の手順を説明し、結果を確認してください。\n',
    '请比较两种整理会议记录的方法，并说明如何保留决定、负责人和截止日期。\n',
    '{"sensor":"weather","samples":[{"hour":6,"temperature":12.4},{"hour":12,"temperature":19.8}],"unit":"C"}\n',
    'A satellite follows an elliptical orbit. Explain what changes near its closest and farthest points from the planet.\n',
    'The experiment has a control group, three treatments and repeated measurements. List possible sources of measurement error.\n',
)


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode()


def corpus_rows(encode, rows, length, seed):
    if rows <= 0 or length <= 0:
        raise ValueError('rows and length must be positive')
    fragments = [encode(text) for text in FRAGMENTS]
    if any(not tokens for tokens in fragments):
        raise ValueError('tokenizer produced an empty fragment')
    rng = random.Random(seed)
    for index in range(rows):
        ids = encode(f'Document {index:08x}, record {rng.getrandbits(64):016x}.\n')
        while len(ids) < length:
            ids.extend(fragments[rng.randrange(len(fragments))])
        ids = ids[:length]
        if any(not isinstance(token, int) or token < 0 for token in ids):
            raise ValueError('invalid token IDs')
        yield dict(id=index, input_ids=ids, sha256=hashlib.sha256(canonical(ids)).hexdigest())


def workload_prompt(rows, index, length, cache, batch_size):
    if length <= 0 or batch_size <= 0:
        raise ValueError('length and batch size must be positive')
    if cache == 'repeated':
        index %= batch_size
    row = rows[index]['input_ids']
    if len(row) < length:
        raise ValueError('corpus row is shorter than the workload')
    if cache == 'shared-prefix':
        prefix = length * 3 // 4
        return rows[index % min(8, batch_size)]['input_ids'][:prefix] + row[prefix:length]
    if cache not in ('miss', 'repeated'):
        raise ValueError(f'unknown cache workload: {cache}')
    return row[:length]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tokenizer', type=Path, required=True)
    p.add_argument('--checkpoint-revision', required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--rows', type=int, default=1024)
    p.add_argument('--length', type=int, default=32768)
    p.add_argument('--seed', type=int, default=104729)
    a = p.parse_args()
    if len(a.checkpoint_revision) != 40:
        raise ValueError('use the full checkpoint revision')
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(a.tokenizer), local_files_only=True)
    a.output.mkdir(parents=True, exist_ok=False)
    corpus_hash = hashlib.sha256()
    with (a.output / 'tokens.jsonl').open('xb') as f:
        for row in corpus_rows(lambda text: tokenizer.encode(text, add_special_tokens=False),
                               a.rows, a.length, a.seed):
            raw = canonical(row) + b'\n'
            corpus_hash.update(raw)
            f.write(raw)
    tokenizer_hashes = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                        for pattern in ('tokenizer*', '*vocab*', 'merges*', '*special_tokens*')
                        for path in a.tokenizer.glob(pattern) if path.is_file()}
    manifest = dict(schema=1, kind='synthetic-varied-token-corpus', rows=a.rows,
                    length=a.length, seed=a.seed, checkpoint_revision=a.checkpoint_revision,
                    tokenizer_files=tokenizer_hashes, corpus_sha256=corpus_hash.hexdigest(),
                    generator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    fragments_sha256=hashlib.sha256(canonical(FRAGMENTS)).hexdigest())
    with (a.output / 'manifest.json').open('x') as f:
        json.dump(manifest, f, indent=2)
    print(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()
