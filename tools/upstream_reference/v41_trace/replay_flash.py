"""Replay native FlashMLA on each layer's captured SGLang kernel arguments."""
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
    from safetensors.torch import save_file
    records=[json.loads(line) for line in (a.trace/'flash.jsonl').read_text().splitlines()]
    c=json.loads((a.checkpoint/'config.json').read_text());c={**c.get('text_config',{}),**c}
    calls={json.loads(line)['call'] for line in (a.trace/'index.jsonl').read_text().splitlines() if json.loads(line)['name']=='input_ids'}
    if not calls: raise ValueError('capture contains no forward inputs')
    results=[]
    for layer in range(c['num_hidden_layers']):
        name=f'model.layers.{layer}.self_attn'
        rows=[r for r in records if r['name']==name]
        if len(rows)!=len(calls) or {r['call'] for r in rows}!=calls:
            raise ValueError(f'incomplete attention capture: {name}')
        tensors={};cases=[]
        for row in rows:
            prefix=str(row['call'])
            for key in ('q','kv','k_cache','indices','attn_sink','topk_length','extra_k_cache','extra_indices_in_kvcache','extra_topk_length','output'):
                path=a.trace/f'{name}.flash.{key}.{row["call"]}.pt'
                if path.exists():tensors[prefix+'.'+key]=torch.load(path,weights_only=True)
            cases.append(f'{prefix} {row["kind"]} {row["scale"]} {row["dim"]}\n')
        with tempfile.TemporaryDirectory(dir=os.environ['TMPDIR']) as directory:
            root=Path(directory)
            save_file({k:v.contiguous() for k,v in tensors.items()},str(root/'tensors.safetensors'))
            (root/'model.safetensors.index.json').write_text(json.dumps({'weight_map':{k:'tensors.safetensors' for k in tensors}}))
            (root/'cases.txt').write_text(''.join(cases))
            run=subprocess.run([str(a.executable),directory,str(a.package/'manifest.json'),str(a.package),'captured'],text=True,capture_output=True)
        row=dict(layer=layer,returncode=run.returncode,stdout=run.stdout,stderr=run.stderr)
        results.append(row);print(json.dumps(row),flush=True)
        a.output.write_text(json.dumps(results,indent=2)+'\n')
    return int(any(r['returncode'] for r in results))


if __name__=='__main__':raise SystemExit(main())
