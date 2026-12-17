"""Independent real-checkpoint block-FP8 projection replays on SGLang inputs."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile


def main():
    parser=argparse.ArgumentParser()
    for key in ('trace','checkpoint','package','executable','output'):
        parser.add_argument('--'+key,required=True,type=Path)
    parser.add_argument('--tp',required=True,type=int)
    parser.add_argument('--only-engram',action='store_true')
    args=parser.parse_args()
    import torch
    from safetensors import safe_open
    config=json.loads((args.checkpoint/'config.json').read_text())
    config={**config.get('text_config',{}),**config}
    index=json.loads((args.checkpoint/'model.safetensors.index.json').read_text())['weight_map']
    def weight(name):
        with safe_open(str(args.checkpoint/index[name]),framework='pt') as f:
            return f.get_tensor(name)
    def tensor(name,call):
        return torch.load(args.trace/f'{name}.{call}.pt',weights_only=True)
    records=[json.loads(line) for line in (args.trace/'index.jsonl').read_text().splitlines()]
    calls=sorted({r['call'] for r in records if r['name']=='input_ids'})
    if not calls: raise ValueError('capture contains no forward inputs')
    results=[]
    for layer in range(config['num_hidden_layers']):
        specs=[('self_attn.wqkv_a',['attn.wq_a','attn.wkv'],None),
               ('self_attn.wq_b',['attn.wq_b'],0),('self_attn.wo_b',['attn.wo_b'],1),
               ('mlp.shared_experts.gate_up_proj',['ffn.shared_experts.w1','ffn.shared_experts.w3'],0),
               ('mlp.shared_experts.down_proj',['ffn.shared_experts.w2'],1)]
        if args.only_engram:specs=[]
        if f'layers.{layer}.engram.wkv.weight' in index:
            specs.append(('engram.wkv',['engram.wkv'],None))
        for name,parts,axis in specs:
            parameters=[]
            for suffix in ('weight','scale'):
                shards=[]
                for part in parts:
                    t=weight(f'layers.{layer}.{part}.{suffix}')
                    if axis is not None:
                        assert t.shape[axis]%args.tp==0
                        t=t.narrow(axis,0,t.shape[axis]//args.tp)
                    shards.append(t.float() if suffix=='scale' else t)
                parameters.append(torch.cat(shards,0) if len(shards)>1 else shards[0])
            w,s=parameters
            with tempfile.TemporaryDirectory(dir=os.environ['TMPDIR']) as directory:
                root=Path(directory);cases=[]
                for i,call in enumerate(calls):
                    prefix=f'model.layers.{layer}.{name}'
                    x=tensor(prefix+'.input',call);y=tensor(prefix,call)
                    m,k=x.shape;n=w.shape[0]
                    assert list(y.shape)==[m,n] and w.shape[1]==k,(prefix,x.shape,w.shape,y.shape)
                    for suffix,t in [('x',x),('y',y),('w',w),('s',s),('bias',torch.zeros(n,dtype=torch.bfloat16))]:
                        (root/f'{i}.{suffix}').write_bytes(t.contiguous().view(torch.uint8).numpy().tobytes())
                    cases.append(f'{m} {n} {k} 32\n')
                (root/'cases.txt').write_text(''.join(cases))
                (root/'decisions.txt').write_text(f'{n} {k} 32 0 1\n')
                run=subprocess.run([str(args.executable),str(args.package/'manifest.json'),str(args.package),'0',directory,'ue8m0'],text=True,capture_output=True)
            row=dict(layer=layer,module=name,calls=calls,returncode=run.returncode,stdout=run.stdout,stderr=run.stderr)
            results.append(row);print(json.dumps(row),flush=True)
            args.output.write_text(json.dumps(results,indent=2)+'\n')
    return int(any(r['returncode'] for r in results))


if __name__=='__main__':
    raise SystemExit(main())
