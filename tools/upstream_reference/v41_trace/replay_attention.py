"""Replay connected attention on independent captured inputs at every layer."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile


def main():
    p = argparse.ArgumentParser()
    for key in ('trace', 'checkpoint', 'package', 'executable', 'output'):
        p.add_argument('--' + key, type=Path, required=True)
    p.add_argument('--tp', type=int, required=True)
    p.add_argument('--graphs', action='store_true')
    p.add_argument('--graph-context', type=int, default=0)
    a = p.parse_args()
    if a.graph_context < 0 or (a.graph_context and not a.graphs):
        raise ValueError('graph context requires graph replay and a nonnegative capacity')
    import torch
    from safetensors.torch import save_file
    c = json.loads((a.checkpoint / 'config.json').read_text())
    c = {**c.get('text_config', {}), **c}
    records = [json.loads(line) for line in (a.trace / 'index.jsonl').read_text().splitlines()]
    calls = sorted({r['call'] for r in records if r['name'] == 'input_ids'})
    if not calls or calls != list(range(len(calls))):
        raise ValueError('connected replay requires contiguous captures starting at prefill')
    def tensor(name, call):
        return torch.load(a.trace / f'{name}.{call}.pt', weights_only=True)
    for call in calls[1:]:
        if tensor('input_ids', call).numel() != 1:
            raise ValueError('connected replay requires single-request decode captures')
    first_compressed = next(i for i, r in enumerate(c['compress_ratios']) if r)
    tensors = {
        'freqs_uncompressed': tensor('model.layers.0.self_attn.freqs_cis', 0),
        'freqs_compressed': tensor(f'model.layers.{first_compressed}.self_attn.freqs_cis', 0),
        'source_input': tensor(f'model.layers.{max(c["kv_source_layer_ids"])}.self_attn.compressor.project.input0', 0),
    }
    for call in calls:
        for layer in range(c['num_hidden_layers']):
            prefix = f'model.layers.{layer}.self_attn'
            tensors[f'{call}.{layer}.input'] = tensor(prefix + '.wqkv_a.input', call)
            tensors[f'{call}.{layer}.output'] = tensor(prefix + '.wo_b', call)
            if call == 0:
                for suffix in ('kv', 'indices', 'topk_length'):
                    if (a.trace / f'{prefix}.flash.{suffix}.{call}.pt').exists():
                        tensors[f'{call}.{layer}.{suffix}'] = tensor(prefix + '.flash.' + suffix, call)
    # Attention geometry stays unchanged. No unrelated model component executes.
    cfg = dict(c, vocab_size=64, n_routed_experts=8, n_shared_experts=1,
               moe_intermediate_size=256 * a.tp, engram_layer_ids=[],
               engram_num_embeddings=[], replay_tp=a.tp,
               replay_graph_context=a.graph_context)
    index = json.loads((a.checkpoint / 'model.safetensors.index.json').read_text())['weight_map']
    weights = {k: str((a.checkpoint / v).resolve()) for k, v in index.items()
               if k.startswith('layers.') and '.attn.' in k
               and int(k.split('.')[1]) < c['num_hidden_layers']}
    if not weights:
        raise ValueError('missing target attention checkpoint tensors')
    with tempfile.TemporaryDirectory(dir=os.environ['TMPDIR']) as directory:
        root = Path(directory)
        save_file({k: v.contiguous() for k, v in tensors.items()}, str(root / 'tensors.safetensors'))
        (root / 'model.safetensors.index.json').write_text(json.dumps({
            'weight_map': {k: 'tensors.safetensors' for k in tensors}}))
        (root / 'config.json').write_text(json.dumps(cfg))
        (root / 'checkpoint').mkdir()
        (root / 'checkpoint/model.safetensors.index.json').write_text(json.dumps({'weight_map': weights}))
        (root / 'cases.txt').write_text('\n'.join(map(str, calls)) + '\n')
        run = subprocess.run([str(a.executable), directory,
                              str(a.package / 'manifest.json'), str(a.package),
                              *(['graphs'] if a.graphs else [])],
                             text=True, capture_output=True)
    report = dict(layers=c['num_hidden_layers'], calls=calls, graphs=a.graphs,
                  graph_context=a.graph_context, returncode=run.returncode,
                  executable_sha256=hashlib.sha256(a.executable.read_bytes()).hexdigest(),
                  stdout=run.stdout, stderr=run.stderr)
    a.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report), flush=True)
    return run.returncode


if __name__ == '__main__':
    raise SystemExit(main())
