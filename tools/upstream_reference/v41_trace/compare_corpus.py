"""First-divergence statistics plus positional agreement, with strict coverage.

Inputs are p4_validate responses.json files. Missing rows, changed prompt IDs
and truncated generations are errors, never omitted.
"""
import argparse
import itertools
import json
from pathlib import Path


def load(path, minimum=64):
    rows = {}
    for record in json.loads(Path(path).read_text()):
        if record['repeat'] < 0:
            continue
        if len(record['responses']) != len(record['input_ids']):
            raise ValueError('response/input count mismatch')
        for index, (prompt, response) in enumerate(zip(record['input_ids'], record['responses'])):
            key = (record['length'], record['count'], index, record['repeat'])
            if key in rows:
                raise ValueError('duplicate corpus row')
            tokens = response['output_ids']
            if not tokens or response.get('error'):
                raise ValueError('empty or failed generation')
            rows[key] = (prompt, tokens)
    if len({tuple(prompt) for prompt, _ in rows.values()}) < minimum:
        raise ValueError(f'fewer than {minimum} distinct prompts')
    return rows


def compare(reference, candidate):
    if reference.keys() != candidate.keys():
        raise ValueError('different corpus coverage')
    positions, exact, agreement, total = [], 0, 0, 0
    for key in sorted(reference):
        prompt, a = reference[key]
        other_prompt, b = candidate[key]
        if prompt != other_prompt:
            raise ValueError('different prompt token IDs')
        if len(a) != len(b):
            raise ValueError('different output lengths')
        d = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), len(a))
        positions.append(d)
        exact += a == b
        agreement += sum(x == y for x, y in zip(a, b))
        total += len(a)
    ordered = sorted(positions)
    return dict(rows=len(positions), exact_rows=exact, first_divergence=positions,
                first_divergence_mean=sum(positions)/len(positions),
                first_divergence_median=ordered[len(ordered)//2],
                matching_tokens=agreement, total_tokens=total, token_agreement=agreement/total)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--upstream', nargs='+', type=Path, required=True)
    parser.add_argument('--native', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if len(args.upstream) < 2 or len(set(p.resolve() for p in args.upstream)) != len(args.upstream):
        parser.error('at least two distinct upstream launches are required')
    upstream = [load(path) for path in args.upstream]
    native = load(args.native)
    report = dict(upstream_paths=list(map(str, args.upstream)), native_path=str(args.native),
                  upstream_pairs=[dict(pair=[i,j], **compare(upstream[i],upstream[j]))
                                  for i,j in itertools.combinations(range(len(upstream)),2)],
                  native_pairs=[dict(upstream=i, **compare(run,native)) for i,run in enumerate(upstream)])
    args.output.write_text(json.dumps(report, indent=2)+'\n')
    for kind in ('upstream_pairs', 'native_pairs'):
        for row in report[kind]:
            print(kind, {k:v for k,v in row.items() if k != 'first_divergence'})


if __name__ == '__main__':
    main()
