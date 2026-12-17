"""Run native Marlin on each captured SGLang input and alignment, one layer at a time."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile


def main():
    parser = argparse.ArgumentParser()
    for key in ('trace', 'checkpoint', 'package', 'executable', 'output'):
        parser.add_argument('--'+key, required=True, type=Path)
    parser.add_argument('--tp', required=True, type=int)
    parser.add_argument('--native-weights', action='store_true')
    args = parser.parse_args()
    import torch
    from safetensors.torch import save_file
    config = json.loads((args.checkpoint/'config.json').read_text())
    config = {**config.get('text_config', {}), **config}
    records = [json.loads(line) for line in (args.trace/'index.jsonl').read_text().splitlines()]
    calls = sorted({r['call'] for r in records if r['name'] == 'input_ids'})
    if not calls: raise ValueError('capture contains no forward inputs')
    checkpoint_index=json.loads((args.checkpoint/'model.safetensors.index.json').read_text())['weight_map']
    if args.native_weights:
        if 0 not in calls:raise ValueError('missing prefill capture')
        calls=[0]
    results = []
    for layer in range(config['num_hidden_layers']):
        prefix = f'model.layers.{layer}.mlp.experts'
        for call in calls:
            tensors = {}
            for key in ('w13', 'w2', 's13', 's2', 'x', 'weights', 'sorted', 'experts', 'count', 'activated', 'down'):
                step = 0 if key in ('w13', 'w2', 's13', 's2') else call
                tensors[key] = torch.load(args.trace/f'{prefix}.marlin.{key}.{step}.pt', weights_only=True)
            tensors['output'] = torch.load(args.trace/f'{prefix}.{call}.pt', weights_only=True)
            with tempfile.TemporaryDirectory(dir=os.environ['TMPDIR']) as directory:
                root = Path(directory)
                save_file({k: v.contiguous() for k,v in tensors.items()}, str(root/'tensors.safetensors'))
                (root/'model.safetensors.index.json').write_text(json.dumps({'weight_map': {k:'tensors.safetensors' for k in tensors}}))
                keys = ('hidden_size','moe_intermediate_size','n_routed_experts','num_experts_per_tok','n_shared_experts','swiglu_limit')
                (root/'shape.txt').write_text(' '.join(str(config[k]) for k in keys)+
                    f' {args.tp} {config["routed_scaling_factor"]}\n')
                if args.native_weights:
                    (root/'checkpoint').mkdir()
                    selected={k:str(args.checkpoint/v) for k,v in checkpoint_index.items() if k.startswith(f'layers.{layer}.ffn.experts.')}
                    if not selected:raise ValueError('missing checkpoint expert tensors')
                    (root/'checkpoint/model.safetensors.index.json').write_text(json.dumps({'weight_map':selected}))
                    (root/'layer.txt').write_text(str(layer)+'\n')
                run = subprocess.run([str(args.executable),directory,str(args.package/'manifest.json'),str(args.package),'native-weights' if args.native_weights else 'captured'],text=True,capture_output=True)
            row = dict(layer=layer,call=call,returncode=run.returncode,stdout=run.stdout,stderr=run.stderr)
            results.append(row)
            print(json.dumps(row),flush=True)
            args.output.write_text(json.dumps(results,indent=2)+'\n')
    return int(any(row['returncode'] for row in results))


if __name__ == '__main__':
    raise SystemExit(main())
