"""Compare paired rank-0 V41 diagnostic dumps; report every boundary in execution order."""
import argparse, json
from pathlib import Path
import torch
p=argparse.ArgumentParser();p.add_argument('native',type=Path);p.add_argument('upstream',type=Path);p.add_argument('--max-calls', type=int, default=0);p.add_argument('--config', type=Path);p.add_argument('--require-calls', type=int, default=0);a=p.parse_args()
dtypes={'BFloat16':torch.bfloat16,'Float':torch.float32,'Long':torch.int64,'Int':torch.int32}
def read(root):
    result={}
    step=None
    for x in map(json.loads,(root/'rank0/index.jsonl').read_text().splitlines()):
        if x['name'] == 'input_ids': step=x['call']
        if step is None: continue
        if a.max_calls and step >= a.max_calls: continue
        path=root/'rank0'/x['file']
        t=(torch.load(path,weights_only=True) if path.suffix=='.pt' else torch.frombuffer(bytearray(path.read_bytes()),dtype=dtypes[x['dtype']]).reshape(x['shape']))
        result[x['name'],step]=t
    return result
n,u=read(a.native),read(a.upstream)
inputs = [key for key in u if key[0] == 'input_ids']
if not inputs: raise SystemExit('No upstream input IDs: trace is incomplete')
if a.require_calls and sorted(key[1] for key in inputs) != list(range(a.require_calls)):
    raise SystemExit('Incomplete forward-pass coverage')
if a.config:
    raw = json.loads(a.config.read_text())
    config = {**raw.get('text_config', {}), **{k:v for k,v in raw.items() if k != 'text_config'}}
    required = {'input_ids', 'model.norm', 'logits'}
    for layer in range(config['num_hidden_layers']):
        base = f'model.layers.{layer}'
        for part in ('attn', 'ffn'):
            for suffix in ('input', 'output', 'residual', 'pre', 'post', 'combine'):
                required.add(f'{base}.{part}.{suffix}')
    for layer in config.get('engram_layer_ids', []):
        required.update(f'model.layers.{layer}.{s}' for s in ('engram_out', 'engram.hash_ids', 'engram.gather'))
    for layer in config['kv_source_layer_ids']:
        base = f'model.layers.{layer}.self_attn'
        required.update(f'{base}.{s}' for s in ('compressor.project_kv', 'compressor.latent', 'indexer.index_keys'))
        if config['compress_ratios'][layer] == 2:
            required.add(f'{base}.compressor.project_score')
    for layer in config['index_source_layer_ids']:
        required.update(f'model.layers.{layer}.self_attn.indexer.{s}' for s in ('queries', 'head_weights'))
    missing = [(side, name, step) for side, data in (('native',n), ('upstream',u))
               for _,step in inputs for name in sorted(required) if (name,step) not in data]
    if missing: raise SystemExit('Missing required boundaries: ' + json.dumps(missing))
for key in inputs:
    if key not in n or not torch.equal(n[key], u[key]):
        raise SystemExit(f'Input IDs differ at {key}; refusing an unconditioned comparison')
if not any(key[0] == 'logits' for key in n.keys() & u.keys()):
    raise SystemExit('No paired logits: trace is incomplete')
for (name,call),expected in u.items():
    if (name,call) not in n: continue
    actual=n[name,call]
    if actual.shape!=expected.shape:
        print(json.dumps(dict(name=name,call=call,shape_native=list(actual.shape),shape_upstream=list(expected.shape))));continue
    if not torch.isfinite(actual).all() or not torch.isfinite(expected).all():
        raise SystemExit(f'Nonfinite tensor at {name}, call {call}')
    x,y=(actual.float(),expected.float()) if expected.is_floating_point() else (actual.double(),expected.double());d=x-y
    rms=lambda t:t.square().mean().sqrt().item()
    # Diagnostic envelope, not a correctness acceptance criterion. Integer IDs must match.
    tol=(0.015625+0.02*y.abs()) if expected.dtype==torch.bfloat16 or name=='logits' else (1e-5+1e-4*y.abs())
    outside = (d.abs()>tol) if expected.is_floating_point() else (actual!=expected)
    row=dict(name=name,call=call,equal=torch.equal(actual,expected),max_abs=d.abs().max().item(),rms=rms(d),relative_rms=rms(d)/max(rms(y),1e-30),outside_envelope=outside.float().mean().item())
    print(json.dumps(row))
