"""Native HC components on SGLang inputs, independently at every boundary."""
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
    parser.add_argument('--layer', type=int)
    args = parser.parse_args()
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file
    config = json.loads((args.checkpoint/'config.json').read_text())
    config = {**config.get('text_config', {}), **config}
    index = json.loads((args.checkpoint/'model.safetensors.index.json').read_text())['weight_map']
    def weight(name):
        with safe_open(str(args.checkpoint/index[name]), framework='pt') as f:
            return f.get_tensor(name)
    def tensor(name, call):
        return torch.load(args.trace/f'{name}.{call}.pt', weights_only=True)
    records = [json.loads(line) for line in (args.trace/'index.jsonl').read_text().splitlines()]
    calls = sorted({r['call'] for r in records if r['name'] == 'input_ids'})
    if not calls: raise ValueError('capture contains no forward inputs')
    results = []
    for layer in range(config['num_hidden_layers']):
        if args.layer is not None and layer!=args.layer:
            continue
        for part in ('attn', 'ffn'):
            prefix = f'model.layers.{layer}'
            tensors = {k:weight(f'layers.{layer}.hc_{part}_{k}') for k in ('fn','scale','base')}
            tensors['norm'] = weight(f'layers.{layer}.{part}_norm.weight')
            for call in calls:
                key = str(call)+'.'
                tensors[key+'x'] = tensor(prefix+('.engram_out' if part=='attn' else '.attn.residual'),call)
                for name,suffix in [('pre','pre'),('post','post'),('comb','combine'),('input','input'),('y','output'),('residual','residual')]:
                    tensors[key+name] = tensor(prefix+f'.{part}.{suffix}',call)
                if part=='ffn' or layer:
                    previous = prefix+'.attn.pre' if part=='ffn' else f'model.layers.{layer-1}.ffn.pre'
                    tensors[key+'previous'] = tensor(previous,call)
                if part=='ffn' and layer==config['num_hidden_layers']-1:
                    tensors['final_norm'] = weight('norm.weight')
                    tensors[key+'final_residual'] = tensor(prefix+'.ffn.residual',call)
                    tensors[key+'final_pre'] = tensor(prefix+'.ffn.pre',call)
                    tensors[key+'final'] = tensor('model.norm',call)
            with tempfile.TemporaryDirectory(dir=os.environ['TMPDIR']) as directory:
                root=Path(directory)
                save_file({k:v.contiguous() for k,v in tensors.items()},str(root/'tensors.safetensors'))
                (root/'model.safetensors.index.json').write_text(json.dumps({'weight_map':{k:'tensors.safetensors' for k in tensors}}))
                (root/'shape.txt').write_text(' '.join(str(config[k]) for k in ('hc_mult','hidden_size','rms_norm_eps','hc_eps','hc_sinkhorn_iters'))+'\n')
                (root/'cases.txt').write_text('\n'.join(map(str,calls))+'\n')
                run=subprocess.run([str(args.executable),directory,str(args.package/'manifest.json'),str(args.package),'captured'],capture_output=True,text=True)
            row=dict(layer=layer,part=part,returncode=run.returncode,stdout=run.stdout,stderr=run.stderr)
            results.append(row)
            print(json.dumps(row),flush=True)
            args.output.write_text(json.dumps(results,indent=2)+'\n')
    return int(not results or any(row['returncode'] for row in results))


if __name__=='__main__':
    raise SystemExit(main())
