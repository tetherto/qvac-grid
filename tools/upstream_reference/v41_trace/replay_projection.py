"""Replay actual MQA projections on SGLang inputs, including inverse RoPE/wo_a."""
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
    p.add_argument('--tp',type=int,required=True)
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
    if not calls or calls[0]!=0:raise ValueError('missing prefill capture')
    length=tensor('input_ids',0).numel()
    results=[]
    for layer in range(c['num_hidden_layers']):
        prefix=f'model.layers.{layer}.self_attn';wp=f'layers.{layer}.attn';base='model.layers.0.self_attn'
        cfg=dict(c)
        cfg.update(num_hidden_layers=1,vocab_size=64,n_routed_experts=8,n_shared_experts=1,
                   moe_intermediate_size=256*a.tp,compress_ratios=[c['compress_ratios'][layer]],
                   kv_source_layer_ids=[],index_source_layer_ids=[],engram_layer_ids=[],
                   engram_num_embeddings=[],candidate_source_layer_id=-1,replay_tp=a.tp)
        tensors={'freqs':tensor(prefix+'.freqs_cis',0)}
        for name,parts,axis in [('wqkv_a',['wq_a','wkv'],None),('wq_b',['wq_b'],0),('wo_b',['wo_b'],1)]:
            for suffix,target in [('weight','weight'),('scale','weight_scale_inv')]:
                shards=[]
                for part in parts:
                    value=weight(wp+'.'+part+'.'+suffix)
                    if axis is not None:value=value.narrow(axis,0,value.shape[axis]//a.tp)
                    shards.append(value.float() if suffix=='scale' else value)
                tensors[base+'.'+name+'.'+target]=torch.cat(shards,0) if len(shards)>1 else shards[0]
        for name in ('q_norm.weight','kv_norm.weight','wo_a.weight','attn_sink'):
            value=weight(wp+'.'+name)
            if name=='wo_a.weight':
                value=value.narrow(0,0,value.shape[0]//a.tp)
                scale=weight(wp+'.wo_a.scale')
                tensors[base+'.wo_a.scale']=scale.narrow(0,0,scale.shape[0]//a.tp).float()
            tensors[base+'.'+name]=value
        heads=c['num_attention_heads']//a.tp
        for call in calls:
            key=str(call)+'.'
            ids=tensor('input_ids',call)
            if call and ids.numel()!=1:raise ValueError('projection fixture requires a single-request capture')
            tensors[key+'positions']=torch.arange(length) if call==0 else torch.tensor([length+call-1])
            tensors[key+'input']=tensor(prefix+'.wqkv_a.input',call)
            tensors[key+'q_lora']=tensor(prefix+'.q_norm',call)
            tensors[key+'q']=tensor(prefix+'.q_rope',call)
            tensors[key+'kv_raw']=tensor(prefix+'.wqkv_a',call)[:,c['q_lora_rank']:]
            attention=tensor(prefix+'.flash.output',call)
            if attention.ndim==4:attention=attention.squeeze(1)
            tensors[key+'attention']=attention[:,:heads]
            tensors[key+'output']=tensor(prefix+'.wo_b',call)
        with tempfile.TemporaryDirectory(dir=os.environ['TMPDIR']) as directory:
            root=Path(directory)
            save_file({k:v.contiguous() for k,v in tensors.items()},str(root/'tensors.safetensors'))
            (root/'model.safetensors.index.json').write_text(json.dumps({'weight_map':{k:'tensors.safetensors' for k in tensors}}))
            (root/'config.json').write_text(json.dumps(cfg))
            (root/'cases.txt').write_text('\n'.join(map(str,calls))+'\n')
            run=subprocess.run([str(a.executable),directory,str(a.package/'manifest.json'),str(a.package),'captured'],text=True,capture_output=True)
        row=dict(layer=layer,returncode=run.returncode,stdout=run.stdout,stderr=run.stderr)
        results.append(row);print(json.dumps(row),flush=True)
        a.output.write_text(json.dumps(results,indent=2)+'\n')
    return int(not results or any(r['returncode'] for r in results))


if __name__=='__main__':raise SystemExit(main())
