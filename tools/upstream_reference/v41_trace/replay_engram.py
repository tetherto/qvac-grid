"""Replay native Engram gating on independently captured SGLang residual and KV."""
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
    results=[]
    for layer in c['engram_layer_ids']:
        if layer==0:raise ValueError('layer-zero Engram needs captured embedding residual')
        tensors={k:weight(f'layers.{layer}.engram.{name}') for k,name in [('qw','q_weight'),('kw','k_weight')]}
        for call in calls:
            key=str(call)+'.'
            tensors[key+'x']=tensor(f'model.layers.{layer-1}.ffn.residual',call)
            tensors[key+'kv']=tensor(f'model.layers.{layer}.engram.wkv',call)
            tensors[key+'out']=tensor(f'model.layers.{layer}.engram_out',call)
        with tempfile.TemporaryDirectory(dir=os.environ['TMPDIR']) as directory:
            root=Path(directory)
            save_file({k:v.contiguous() for k,v in tensors.items()},str(root/'tensors.safetensors'))
            (root/'model.safetensors.index.json').write_text(json.dumps({'weight_map':{k:'tensors.safetensors' for k in tensors}}))
            (root/'epsilon.txt').write_text(str(c['rms_norm_eps'])+'\n')
            (root/'cases.txt').write_text('\n'.join(map(str,calls))+'\n')
            run=subprocess.run([str(a.executable),directory,str(a.package/'manifest.json'),str(a.package),'captured'],text=True,capture_output=True)
        row=dict(layer=layer,returncode=run.returncode,stdout=run.stdout,stderr=run.stderr)
        results.append(row);print(json.dumps(row),flush=True)
        a.output.write_text(json.dumps(results,indent=2)+'\n')
    return int(not results or any(r['returncode'] for r in results))


if __name__=='__main__':raise SystemExit(main())
