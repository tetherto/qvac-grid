#!/usr/bin/env python3
"""Differential inputs/outputs for the DSpark draft stages' mHC boundaries
from SGLang, and for RMSNorm.

DSparkV4StageMixin builds its decoder layers with boundary_mhc_fusions=False:
each read is hc_pre(norm=None) (mhc.mhc_pre without norm_weight) followed by
the layer's RMSNorm, and the attention->FFN boundary is the standalone hc_post
(mhc.mhc_post) before that read. RMSNorm.forward_cuda runs sgl_kernel.rmsnorm,
i.e. FlashInfer's CuTe DSL RMSNorm. The draft's collapse_hc_head is
deepseek_v4.py's hc_head_torch. Run in the reference environment on one GPU
(DeepGEMM's hc prenorm GEMM compiles with the CUDA toolkit CUDA_HOME names).
No native implementation is used as the oracle.
"""
import argparse
import hashlib
from pathlib import Path

import torch
from safetensors.torch import save_file

import sglang.kernels.ops.layernorm.mhc as mhc
from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.models.deepseek_v4 import hc_head_torch
from sglang.srt.runtime_context import get_parallel
import sys
sys.path.append(str(Path(__file__).resolve().parents[2] / "tools"))
from sglang_commit import SGLANG_COMMIT  # noqa: E402

PIN = SGLANG_COMMIT
MHC_SHA256 = '27100957ca5b417f3b505049099f06850efe7d5d078aa0ea20e35725be7cbcc7'
HIDDEN, HC = 4096, 4     # DeepSeek-V4-Flash hidden_size, hc_mult
EPS = 1e-6               # rms_norm_eps and hc_eps
SINKHORN = 20            # hc_sinkhorn_iters
POST_MULT = 2.0          # MHC_POST_MULT_VALUE


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output')
    p.add_argument('--device', type=int, default=0)
    a = p.parse_args()
    digest = hashlib.sha256(Path(mhc.__file__).read_bytes()).hexdigest()
    if digest != MHC_SHA256:
        raise RuntimeError(f'{mhc.__name__} differs from {PIN}: {digest}')
    torch.cuda.set_device(a.device)
    dev = torch.device('cuda', a.device)
    gen = torch.Generator(device=dev).manual_seed(4096)
    kw = dict(rms_eps=EPS, hc_pre_eps=EPS, hc_sinkhorn_eps=EPS,
              hc_post_mult_value=POST_MULT, sinkhorn_repeat=SINKHORN)
    mix = (2 + HC) * HC

    def randn(*shape, scale=1.0, dtype=torch.bfloat16):
        return (scale * torch.randn(shape, generator=gen, device=dev)).to(dtype)

    tensors = {}
    with torch.inference_mode(), get_parallel().override(tp_group=None, attn_cp_size=1):
        norms = {}
        for kind in ('attn', 'ffn'):
            norm = RMSNorm(HIDDEN, eps=EPS).to(device=dev, dtype=torch.bfloat16)
            norm.weight.copy_(1 + randn(HIDDEN, scale=0.1))
            norms[kind] = norm
            tensors.update({
                f'{kind}.fn': randn(mix, HC * HIDDEN, scale=0.02, dtype=torch.float32),
                f'{kind}.scale': (0.5 + torch.rand(3, generator=gen, device=dev)).float(),
                f'{kind}.base': randn(mix, scale=0.5, dtype=torch.float32),
                f'{kind}.norm': norm.weight.detach().clone(),
            })

        def read(kind, residual):
            post, comb, x = mhc.mhc_pre(residual, tensors[f'{kind}.fn'], tensors[f'{kind}.scale'],
                                        tensors[f'{kind}.base'], **kw)
            return post.squeeze(-1), comb, norms[kind](x)

        rows = (5, 6, 12, 30, 40, 48, 96)
        for t in rows:
            prefix = f'rows{t}.'
            residual = randn(t, HC, HIDDEN)
            branch = randn(t, HIDDEN, scale=0.5)
            post, comb, x = read('attn', residual)
            after = mhc.mhc_post(branch, residual, post.unsqueeze(-1), comb)
            ffn_post, ffn_comb, ffn_x = read('ffn', after)
            tensors.update({
                prefix + 'residual': residual, prefix + 'branch': branch,
                prefix + 'attn.post': post, prefix + 'attn.comb': comb, prefix + 'attn.input': x,
                prefix + 'after_attention': after,
                prefix + 'ffn.post': ffn_post, prefix + 'ffn.comb': ffn_comb, prefix + 'ffn.input': ffn_x,
            })
        head_fn = randn(HC, HC * HIDDEN, scale=0.02, dtype=torch.float32)
        head_scale = (0.5 + torch.rand(1, generator=gen, device=dev)).float()
        head_base = randn(HC, scale=0.5, dtype=torch.float32)
        tensors.update({'head.fn': head_fn, 'head.scale': head_scale, 'head.base': head_base})
        for t in (5, 6, 30, 48):
            x = randn(t, HC, HIDDEN, scale=2.0)
            tensors[f'head{t}.input'] = x
            tensors[f'head{t}.output'] = hc_head_torch(x, head_fn, head_scale, head_base,
                                                       norm_eps=EPS, hc_eps=EPS)
        for t in (1, 6, 40, 300):
            x = randn(t, HIDDEN, scale=3.0)
            tensors[f'rmsnorm{t}.input'] = x
            tensors[f'rmsnorm{t}.output'] = norms['attn'](x)
    tensors['rows'] = torch.tensor(rows, dtype=torch.int64)
    save_file({k: v.contiguous().cpu().clone() for k, v in tensors.items()}, a.output,
              metadata={'upstream_revision': PIN})
    print(f'wrote {len(tensors)} tensors')


if __name__ == '__main__':
    main()
