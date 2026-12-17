#!/usr/bin/env python3
"""FlashInfer GDN decode, with SGLang's gather/scatter and pool modes."""
import argparse
from pathlib import Path
import torch
from safetensors.torch import save_file
from flashinfer.gdn_decode import gated_delta_rule_decode_pretranspose

parser = argparse.ArgumentParser()
parser.add_argument('--output', type=Path, required=True)
args = parser.parse_args()
torch.manual_seed(43)
result = {}
case = 0
for dim in (128, 256):
    for batch in (1, 4, 8):
        for pool in (False, True):
            heads, hv = 2, 6
            bf16 = dict(device='cuda', dtype=torch.bfloat16)
            q = torch.randn(batch, 1, heads, dim, **bf16)
            k = torch.randn_like(q)
            v = torch.randn(batch, 1, hv, dim, **bf16)
            a = torch.randn(batch, 1, hv, **bf16)
            b = torch.randn_like(a)
            alog = torch.randn(hv, device='cuda', dtype=torch.float32)
            dt = torch.randn(hv, **bf16)
            state = torch.randn(batch+2, hv, dim, dim, device='cuda') * 0.1
            indices = torch.arange(batch, device='cuda', dtype=torch.int32).flip(0).contiguous()
            if batch > 1:
                indices[-1] = -1
            before = state.clone()
            if pool:
                output, _ = gated_delta_rule_decode_pretranspose(q, k, v, None,
                    alog, a, dt, b, initial_state=state, initial_state_indices=indices)
            else:
                working = state[indices]
                output, updated = gated_delta_rule_decode_pretranspose(q, k, v,
                    working, alog, a, dt, b)
                state[indices] = updated
            for name, tensor in dict(q=q,k=k,v=v,a=a,b=b,a_log=alog,dt_bias=dt,
                    initial_state=before,state=state,indices=indices,output=output,
                    state_pool=torch.tensor([pool],dtype=torch.int64)).items():
                result[f'case{case}.{name}'] = tensor.cpu().contiguous()
            print(f'case{case} B={batch} D={dim} pool={pool}',flush=True)
            case += 1
args.output.parent.mkdir(parents=True, exist_ok=True)
save_file(result, str(args.output))
