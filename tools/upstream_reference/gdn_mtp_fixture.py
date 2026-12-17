#!/usr/bin/env python3
"""FlashInfer 0.7.2 batched MTP reference: widths, batch sizes and state writes."""
import argparse
from pathlib import Path
import torch
from safetensors.torch import save_file
from flashinfer.gdn_decode import gated_delta_rule_mtp

p = argparse.ArgumentParser()
p.add_argument('--output', type=Path, required=True)
p.add_argument('--head-dim', type=int, default=128,
               help='Probe another head width; upstream errors are intentionally propagated.')
a = p.parse_args()
torch.manual_seed(42)
result = {}
for i, (batch, width, heads, hv, dim, update) in enumerate([
    (1,2,4,8,128,False), (4,3,8,24,128,False), (8,4,8,24,128,False),
    (1,8,4,8,128,False), (1,3,4,8,128,False), (4,4,8,24,128,True),
]):
    dim = a.head_dim
    bf16 = dict(device='cuda', dtype=torch.bfloat16)
    q = torch.randn(batch,width,heads,dim, **bf16)
    k = torch.randn_like(q)
    v = torch.randn(batch,width,hv,dim, **bf16)
    ag = torch.randn(batch,width,hv, **bf16)
    b = torch.randn_like(ag)
    alog = torch.randn(hv, device='cuda', dtype=torch.float32)
    dt = torch.randn(hv, **bf16)
    state = torch.randn(batch+2,hv,dim,dim,device='cuda',dtype=torch.float32)*0.1
    indices = torch.arange(batch,device='cuda',dtype=torch.int32).flip(0).contiguous()
    if batch > 1: indices[-1] = -1
    intermediate = torch.full((batch,width+1,hv,dim,dim), -19., device='cuda')
    before = state.clone()
    output, _ = gated_delta_rule_mtp(q,k,v,state,indices,alog,ag,dt,b,
        intermediate_states_buffer=intermediate,disable_state_update=not update)
    for name, tensor in dict(q=q,k=k,v=v,a=ag,b=b,a_log=alog,dt_bias=dt,
            initial_state=before,state=state,indices=indices,intermediate=intermediate,
            output=output,disable_state_update=torch.tensor([not update],dtype=torch.int64)).items():
        result[f'case{i}.{name}'] = tensor.cpu().contiguous()
    print(f'case{i} B={batch} T={width} H={heads} HV={hv} D={dim} update={update}',flush=True)
a.output.parent.mkdir(parents=True,exist_ok=True)
save_file(result, str(a.output))
