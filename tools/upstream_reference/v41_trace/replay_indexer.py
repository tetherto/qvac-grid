"""Actual indexer weights and independent SGLang method inputs at every source."""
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
    layers=[i for i in range(c['num_hidden_layers']) if f'layers.{i}.attn.indexer.wq_b.weight' in index]
    results=[]
    for layer in layers:
        prefix=f'model.layers.{layer}.self_attn.indexer';wp=f'layers.{layer}.attn.indexer'
        owns=wp+'.wk.weight' in index
        cfg={k:c[k] for k in ('hidden_size','head_dim','q_lora_rank','o_lora_rank','index_n_heads','index_head_dim','qk_rope_head_dim','rms_norm_eps','quantization_config')}
        # Only indexer dimensions/weights execute. Other parameter slots are
        # minimized to avoid constructing an entire model for this component.
        cfg.update(num_attention_heads=4,o_groups=2,hc_mult=4,moe_intermediate_size=256,
                   num_hidden_layers=1,vocab_size=64,n_routed_experts=8,n_shared_experts=1,
                   compress_ratios=[1],kv_source_layer_ids=[0] if owns else [],
                   index_source_layer_ids=[0],engram_layer_ids=[],engram_num_embeddings=[])
        base='model.layers.0.self_attn.indexer'
        tensors={base+'.wq_b.weight':weight(wp+'.wq_b.weight'),
                 base+'.wq_b.weight_scale_inv':weight(wp+'.wq_b.scale').float(),
                 base+'.weights_proj.weight':weight(wp+'.weights_proj.weight')}
        if owns:
            tensors.update({base+'.'+k+'.weight':weight(wp+'.'+k+'.weight') for k in ('wk','k_norm')})
        for call in calls:
            key=str(call)+'.'
            tensors[key+'q_input']=tensor(prefix+'.queries.input0',call)
            freq=tensor(prefix+'.queries.input1',call)
            position=a.trace/f'{prefix}.queries.input_positions.{call}.pt'
            positional=a.trace/f'{prefix}.queries.input2.{call}.pt'
            if position.exists() or positional.exists():
                freq=freq[torch.load(position if position.exists() else positional,weights_only=True).long()]
            tensors[key+'q_freqs']=torch.view_as_real(freq).flatten(-2)
            tensors[key+'queries']=tensor(prefix+'.queries',call)
            tensors[key+'weight_input']=tensor(prefix+'.head_weights.input0',call)
            tensors[key+'head_weights']=tensor(prefix+'.head_weights',call)
            if owns:
                tensors[key+'k_input']=tensor(prefix+'.index_keys.input0',call)
                tensors[key+'k_freqs']=torch.view_as_real(tensor(prefix+'.index_keys.input1',call)).flatten(-2)
                tensors[key+'index_keys']=tensor(prefix+'.index_keys',call)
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
