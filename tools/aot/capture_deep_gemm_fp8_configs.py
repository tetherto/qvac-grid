#!/usr/bin/env python3
"""Print the configurations sgl-deep-gemm picks for SM90 FP8 1D2D GEMMs, the
reference of tests/kernels/deep_gemm_fp8_config_smoke.cpp.

Development tool, run in the SGLang environment on an H100 and
DG_PRINT_CONFIGS=1: fp8_gemm_nt over DeepSeek V4 TP4 shapes and the fp8_einsum
bhr,hdr->bhd batched GEMM, at the device SM count and at smaller SM counts set
with deep_gemm.set_num_sms. The GEMMs run on uninitialized data; only the
printed configuration matters."""
import sys

import torch
import deep_gemm

torch.cuda.set_device(0)
dev = "cuda"
SHAPES = [(1536, 4096), (8192, 1024), (4096, 2048), (1024, 4096), (4096, 512),
          (2048, 4096), (512, 4096), (6144, 1024), (16384, 4096)]
MS = sorted(set(list(range(1, 300)) + list(range(300, 4097, 37)) + [4096, 8192, 8191, 16384, 12345]))

def gemm(m, n, k):
    a = torch.empty((m, k), device=dev, dtype=torch.float8_e4m3fn)
    sa = torch.ones((m, k // 128), device=dev, dtype=torch.float32)
    b = torch.empty((n, k), device=dev, dtype=torch.float8_e4m3fn)
    sb = torch.ones((n // 128, k // 128), device=dev, dtype=torch.float32)
    d = torch.empty((m, n), device=dev, dtype=torch.bfloat16)
    deep_gemm.fp8_gemm_nt((a, sa), (b, sb), d)

def einsum(t, g, n, k):
    a = torch.empty((t, g, k), device=dev, dtype=torch.float8_e4m3fn)
    sa = torch.ones((t, g, k // 128), device=dev, dtype=torch.float32)
    b = torch.empty((g, n, k), device=dev, dtype=torch.float8_e4m3fn)
    sb = torch.ones((g, n // 128, k // 128), device=dev, dtype=torch.float32)
    d = torch.empty((t, g, n), device=dev, dtype=torch.bfloat16)
    deep_gemm.fp8_einsum("bhr,hdr->bhd", (a, sa), (b, sb), d, recipe=(1, 128, 128))

full = deep_gemm.get_num_sms()
for sms in (full, 114, 78):
    deep_gemm.set_num_sms(sms)
    for n, k in SHAPES:
        for m in MS:
            gemm(m, n, k)
    for t in MS[::7]:
        einsum(t, 2, 1024, 4096)
    torch.cuda.synchronize()
    print(f"# done num_sms={sms}", file=sys.stderr, flush=True)
