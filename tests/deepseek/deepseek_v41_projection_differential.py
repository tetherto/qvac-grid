#!/usr/bin/env python3
"""SM90 MQALayer projection operations, including q_head_norm=False."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def main():
    package = os.environ.get('QVAC_GRID_TEST_DEEPSEEK_PACKAGE')
    venv = os.environ.get('QVAC_GRID_TEST_UPSTREAM_VENV')
    if not package or not Path(package, 'manifest.json').is_file() or not venv or not Path(venv, 'bin/python').is_file():
        return 77
    if Path(sys.prefix).resolve() != Path(venv).resolve():
        return subprocess.run([str(Path(venv, 'bin/python')), *sys.argv]).returncode
    os.environ.setdefault("SGLANG_JIT_DEEPGEMM_PRECOMPILE", "0")
    os.environ.setdefault("DG_JIT_CACHE_DIR", str(Path(os.environ["TMPDIR"], "deepgemm")))
    os.environ.setdefault("MAX_JOBS", "16")
    import torch
    if not torch.cuda.is_available():
        return 77
    from safetensors.torch import save_file
    from sglang.srt.layers.quantization.fp8_utils import deepgemm_w8a8_block_fp8_linear_with_fallback
    from sglang.srt.layers.layernorm import RMSNorm
    from sglang.kernels.ops.attention.dsv4 import fused_rope_inplace
    torch.manual_seed(4151)
    config = dict(hidden_size=512, num_attention_heads=4, head_dim=512, o_groups=2,
        hc_mult=4, moe_intermediate_size=256, num_hidden_layers=1, vocab_size=64,
        q_lora_rank=128, o_lora_rank=128, n_routed_experts=8, n_shared_experts=1,
        index_n_heads=4, index_head_dim=128, compress_ratios=[0], rms_norm_eps=1e-6,
        qk_rope_head_dim=64, quantization_config=dict(quant_method='fp8', fmt='e4m3',
        activation_scheme='dynamic', weight_block_size=[32, 32], scale_fmt='ue8m0'))
    values = {}
    base = 'model.layers.0.self_attn'
    weights = {}
    for name, n, k in [('wqkv_a', 640, 512), ('wq_b', 2048, 128), ('wo_b', 512, 256)]:
        w = (torch.randn(n, k, device='cuda')*3).to(torch.float8_e4m3fn)
        s = torch.full((n//32, k//32), 0.015625, device='cuda')
        weights[name] = (w, s)
        values[base+'.'+name+'.weight'] = w.cpu()
        values[base+'.'+name+'.weight_scale_inv'] = s.cpu()
    def linear(name, x):
        w, s = weights[name]
        return deepgemm_w8a8_block_fp8_linear_with_fallback(x, w, [32, 32], s, act_scale_ue8m0=True)
    qnorm = RMSNorm(128, eps=1e-6).cuda().bfloat16()
    kvnorm = RMSNorm(512, eps=1e-6).cuda().bfloat16()
    wo_a = torch.randn(256, 1024, device='cuda', dtype=torch.bfloat16)*0.01
    values[base+'.q_norm.weight'] = qnorm.weight.detach().cpu()
    values[base+'.kv_norm.weight'] = kvnorm.weight.detach().cpu()
    values[base+'.wo_a.weight'] = wo_a.cpu()
    values[base+'.attn_sink'] = torch.zeros(4)
    phases = torch.arange(1024, device='cuda')[:, None]*torch.linspace(0.0001, 0.5, 32, device='cuda')[None, :]
    freqs = torch.polar(torch.ones_like(phases), phases)
    values['freqs'] = torch.view_as_real(freqs).flatten(-2).cpu()
    with torch.no_grad():
        for rows in [1, 7, 33, 129]:
            x = torch.randn(rows, 512, device='cuda', dtype=torch.bfloat16)
            positions = torch.arange(rows, device='cuda')*3
            qkv = linear('wqkv_a', x)
            q_lora = qnorm(qkv[:, :128])
            q = linear('wq_b', q_lora).view(rows, 4, 512)
            fused_rope_inplace(q[..., -64:], None, freqs, positions=positions)
            kv_raw = qkv[:, 128:]
            kv = kvnorm(kv_raw)
            fused_rope_inplace(kv[..., -64:].unsqueeze(1), None, freqs, positions=positions)
            attention = torch.randn(rows, 4, 512, device='cuda', dtype=torch.bfloat16)
            o = attention.clone()
            fused_rope_inplace(o[..., -64:], None, freqs, positions=positions, inverse=True)
            absorbed = torch.einsum('tgd,grd->tgr', o.view(rows, 2, 1024), wo_a.view(2, 128, 1024))
            output = linear('wo_b', absorbed.flatten(1))
            for name, value in dict(input=x, positions=positions, q_lora=q_lora, q=q, kv_raw=kv_raw,
                                    kv=kv, attention=attention, output=output).items():
                values[f'{rows}.{name}'] = value.cpu().contiguous()
    with tempfile.TemporaryDirectory(dir=os.environ['TMPDIR']) as directory:
        save_file(values, str(Path(directory, 'model.safetensors')))
        Path(directory, 'config.json').write_text(json.dumps(config))
        Path(directory, 'model.safetensors.index.json').write_text(json.dumps({'weight_map': {k: 'model.safetensors' for k in values}}))
        subprocess.run([sys.argv[1], directory, str(Path(package, 'manifest.json')), package], check=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
