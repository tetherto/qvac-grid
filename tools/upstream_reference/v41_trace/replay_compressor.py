"""Native compressor projection and finish independently on SGLang captures."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile


def main():
    p=argparse.ArgumentParser()
    for key in ('trace','checkpoint','package','executable','output'):
        p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args()
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file
    c=json.loads((a.checkpoint/'config.json').read_text());c={**c.get('text_config',{}),**c}
    index=json.loads((a.checkpoint/'model.safetensors.index.json').read_text())['weight_map']
    def weight(name):
        with safe_open(str(a.checkpoint/index[name]),framework='pt') as f:return f.get_tensor(name)
    def tensor(name,call):return torch.load(a.trace/f'{name}.{call}.pt',weights_only=True)
    records=[json.loads(line) for line in (a.trace/'index.jsonl').read_text().splitlines()]
    calls=sorted({r['call'] for r in records if r['name']=='input_ids'})
    if not calls: raise ValueError('capture contains no forward inputs')
    layers=[i for i in range(c['num_hidden_layers']) if f'layers.{i}.attn.compressor.wkv.weight' in index]
    results=[]
    for layer in layers:
        ratio=c['compress_ratios'][layer];prefix=f'model.layers.{layer}.self_attn.compressor'
        tensors={name:weight(f'layers.{layer}.attn.compressor.{name}.weight') for name in (['wkv','wgate','norm'] if ratio==2 else ['wkv','norm'])}
        for call in calls:
            key=str(call)+'.'
            tensors[key+'x']=tensor(f'model.layers.{layer}.attn.input',call)
            for name,suffix in [('kv','project_kv'),('norm_input','norm.input'),('finished','latent')]+([('score','project_score')] if ratio==2 else []):
                tensors[key+name]=tensor(prefix+'.'+suffix,call)
        with tempfile.TemporaryDirectory(dir=os.environ['TMPDIR']) as directory:
            root=Path(directory)
            save_file({k:v.contiguous() for k,v in tensors.items()},str(root/'tensors.safetensors'))
            (root/'model.safetensors.index.json').write_text(json.dumps({'weight_map':{k:'tensors.safetensors' for k in tensors}}))
            (root/'shape.txt').write_text(f"{ratio} {c['rms_norm_eps']}\n")
            (root/'cases.txt').write_text('\n'.join(map(str,calls))+'\n')
            run=subprocess.run([str(a.executable),directory,str(a.package/'manifest.json'),str(a.package),'captured'],text=True,capture_output=True)
        row=dict(layer=layer,returncode=run.returncode,stdout=run.stdout,stderr=run.stderr)
        results.append(row);print(json.dumps(row),flush=True)
        a.output.write_text(json.dumps(results,indent=2)+'\n')
    return int(not results or any(r['returncode'] for r in results))


if __name__=='__main__':raise SystemExit(main())
