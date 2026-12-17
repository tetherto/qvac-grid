#!/usr/bin/env python3
"""SGLang FLA recurrent extend with indexed FP32 pool updates."""
import argparse
from pathlib import Path
import torch
from safetensors.torch import save_file
from sglang.kernels.ops.attention.fla.fused_recurrent import fused_recurrent_gated_delta_rule_fwd

parser = argparse.ArgumentParser()
parser.add_argument('--output', type=Path, required=True)
args = parser.parse_args()
torch.manual_seed(53)
result = {}
case = 0
for key_dim, value_dim in ((64, 128), (128, 128), (256, 64)):
    for batch in (1, 4, 8):
        for tokens in (1, 7, 33):
            for vector_beta in (False, True):
                heads, hv = 2, 6
                q = torch.randn(batch, tokens, heads, key_dim, device='cuda', dtype=torch.bfloat16)
                k = torch.randn_like(q)
                v = torch.randn(batch, tokens, hv, value_dim, device='cuda', dtype=torch.bfloat16)
                g = -torch.rand(batch, tokens, hv, device='cuda')
                beta = torch.rand(v.shape if vector_beta else g.shape, device='cuda')
                state = torch.randn(batch+2, hv, value_dim, key_dim, device='cuda') * 0.1
                indices = torch.arange(1, batch+1, device='cuda', dtype=torch.int32).flip(0).contiguous()
                before = state.clone()
                output, updated = fused_recurrent_gated_delta_rule_fwd(q,k,v,g,beta,
                    float(torch.tensor(key_dim, dtype=torch.float32).sqrt().reciprocal()),
                    state[indices].contiguous(), True, True)
                state[indices] = updated
                for name, tensor in dict(q=q,k=k,v=v,g=g,beta=beta,
                        initial_state=before,state=state,indices=indices,output=output).items():
                    result[f'case{case}.{name}'] = tensor.cpu().contiguous()
                print(f'case{case} B={batch} T={tokens} K={key_dim} V={value_dim} vector_beta={vector_beta}',flush=True)
                case += 1
args.output.parent.mkdir(parents=True, exist_ok=True)
save_file(result, str(args.output))
