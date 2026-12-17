#!/usr/bin/env python3
"""Differential inputs/outputs from SGLang's batch-invariant overrides.

Run in the reference environment. Tensor cases exercise reduction order,
not language-model prompts. No native implementation is used as the oracle.
"""
import argparse
import hashlib
from pathlib import Path

import torch
from safetensors.torch import save_file
from sglang.srt.batch_invariant_ops import batch_invariant_ops as ops

PINS = {
    '20b3d27495f749db8e0b40d8197ce2451c6224c6254d08def1129b4dc2a2a6b9': '999a6fa3d',
    '7e9a9c7de51525112d0f7036a7553d3be15324ddb153d66bc6ba555c8a6da9dc':
        '999a6fa3dc7cb4f9e10d7be8fab9ce5853ae2d4d',
}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output')
    p.add_argument('--device', type=int, default=0)
    a = p.parse_args()
    source_sha = hashlib.sha256(Path(ops.__file__).read_bytes()).hexdigest()
    if source_sha not in PINS:
        raise RuntimeError(f'unknown upstream batch-invariant module: {source_sha}')
    torch.cuda.set_device(a.device)
    torch.manual_seed(51)
    tensors = {}
    index = 0
    for dtype in (torch.float16, torch.bfloat16, torch.float32):
        for columns in (7, 1024, 1025, 4096, 124160, 248320):
            x = torch.randn(17, columns, device='cuda', dtype=dtype)
            w = torch.randn(columns, device='cuda', dtype=dtype)
            for rows in (1, 3, 17):
                value = x[:rows]
                prefix = f'case{index}.'
                tensors.update({prefix+'input': value, prefix+'weight': w,
                    prefix+'logsoftmax': ops.log_softmax(value),
                    prefix+'mean': ops.mean_batch_invariant(value, [-1], True),
                    prefix+'mean_dtype': ops.mean_batch_invariant(value, [-1], False, torch.float32),
                    prefix+'rms': ops._rms_norm_aten_compat(value, (columns,), w, 1e-6),
                    prefix+'rms_default': ops._rms_norm_aten_compat(value, (columns,))})
                index += 1
        x = torch.randn(17, 3, 1030, device='cuda', dtype=dtype)[:, :, ::2]
        prefix = f'strided{str(dtype).split(".")[-1]}.'
        tensors.update({prefix+'input': x, prefix+'mean': ops.mean_batch_invariant(x, [1]),
                        prefix+'multi': ops.mean_batch_invariant(x, [1, 2], True),
                        prefix+'all': ops.mean_batch_invariant(x, [], False),
                        prefix+'logsoftmax': ops.log_softmax(x)})
    # Inductor uses mm.out for the hyperconnection projections.
    for projection, (width, columns) in enumerate(((10240, 320), (320, 10240))):
        x = torch.randn(257, width, device='cuda', dtype=torch.bfloat16)
        w = torch.randn(columns, width, device='cuda', dtype=torch.bfloat16)
        for rows in (1, 16, 257):
            value = x[:rows]
            output = torch.empty(rows, columns, device='cuda', dtype=value.dtype)
            ops.mm_out_batch_invariant(value, w.T, out=output)
            prefix = f'linear{projection}_{rows}.'
            tensors.update({prefix+'input': value, prefix+'weight': w, prefix+'output': output})
    # Conv3d's unfold+linear and the vision tower's biased parallel linears.
    # aten::addmm is overridden too: DeepGEMM rounds the product to BF16,
    # then adds bias in BF16. Fusing bias into cuBLAS gives different values.
    for projection, (width, columns) in enumerate(((1536, 1152), (1152, 3456),
                                                  (1152, 4304), (4608, 5120))):
        x = torch.randn(257, width, device='cuda', dtype=torch.bfloat16)
        w = torch.randn(columns, width, device='cuda', dtype=torch.bfloat16)
        bias = torch.randn(columns, device='cuda', dtype=torch.bfloat16)
        for rows in (1, 16, 257):
            value = x[:rows]
            output = ops.addmm_batch_invariant(bias, value, w.T)
            prefix = f'biased{projection}_{rows}.'
            tensors.update({prefix+'input': value.reshape(rows, 1, width),
                            prefix+'weight': w, prefix+'bias': bias,
                            prefix+'output': output.reshape(rows, 1, columns)})
    # A row-major B, as in fused DFlash KV, and narrow N both force Triton.
    for dtype in (torch.bfloat16, torch.float16, torch.float32):
        for rows in (1, 16, 257):
            prefix = f'persistent_{dtype}_{rows}.'
            x = torch.randn(rows, 128, device='cuda', dtype=dtype)
            b = torch.randn(128, 256, device='cuda', dtype=dtype)
            w = torch.randn(11, 128, device='cuda', dtype=dtype)
            bias = torch.randn(11, device='cuda', dtype=dtype)
            tensors.update({prefix+'input': x, prefix+'right': b,
                            prefix+'mm': ops.mm_batch_invariant(x, b),
                            prefix+'weight': w, prefix+'bias': bias,
                            prefix+'addmm': ops.addmm_batch_invariant(bias, x, w.T)})
    # DFlash context and decoder norms, with and without a residual.
    for columns in (128, 1025, 5120):
        x = torch.randn(17, columns, device='cuda', dtype=torch.bfloat16)
        residual = torch.randn_like(x)
        weight = torch.randn(columns, device='cuda', dtype=x.dtype)
        for rows in (1, 17):
            prefix = f'fused_rms_{columns}_{rows}.'
            output, updated = ops.fused_add_rms_norm_batch_invariant(
                x[:rows], residual[:rows], weight)
            tensors.update({prefix+'input': x[:rows], prefix+'residual': residual[:rows],
                            prefix+'weight': weight, prefix+'output': output,
                            prefix+'rms': ops.rms_norm_batch_invariant(x[:rows], weight),
                            prefix+'updated': updated})
    save_file({k: v.contiguous().cpu().clone() for k, v in tensors.items()}, a.output,
              metadata={'upstream_revision': PINS[source_sha], 'module_sha256': source_sha})
    print(f'wrote {index} row cases and 3 strided/multidimension cases')


if __name__ == '__main__':
    main()
