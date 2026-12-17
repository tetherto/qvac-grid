"""Synchronized diagnostic; retains FlashInfer's complete candidate set."""
import argparse
import json
import math
import torch
import flashinfer
from flashinfer.autotuner import AutoTuner

p = argparse.ArgumentParser()
p.add_argument('--m', type=int, default=1)
p.add_argument('--n', type=int, required=True)
p.add_argument('--k', type=int, required=True)
a = p.parse_args()
torch.manual_seed(1234)
original_create = AutoTuner._create_tensor_like
original_profile = AutoTuner._profile_single_kernel
invalid_timings = []

def create(self, origin, dims, initializer):
    torch.cuda.synchronize()
    print('INITIALIZE', origin.dtype, dims, initializer, flush=True)
    result = original_create(self, origin, dims, initializer)
    torch.cuda.synchronize()
    print('INITIALIZED', tuple(result.shape), flush=True)
    return result

def profile(self, runner, inputs, tactic, *args, **kwargs):
    torch.cuda.synchronize()
    print('TACTIC', type(runner), tactic, flush=True)
    result = original_profile(self, runner, inputs, tactic, *args, **kwargs)
    torch.cuda.synchronize()
    if not math.isfinite(result) or result <= 0:
        invalid_timings.append((repr(tactic), result))
    print('TACTIC_OK', tactic, result, flush=True)
    return result

AutoTuner._create_tensor_like = create
AutoTuner._profile_single_kernel = profile
print(json.dumps({'torch': torch.__version__, 'flashinfer': flashinfer.__version__,
                  'device': torch.cuda.get_device_name(), 'args': vars(a)}), flush=True)
x = torch.randn(a.m, a.k, device='cuda', dtype=torch.bfloat16)
w = torch.randn(a.n, a.k, device='cuda', dtype=torch.bfloat16)
sx = (448 * 6) / x.float().abs().max()
sw = (448 * 6) / w.float().abs().max()
xq, xs = flashinfer.nvfp4_quantize(x, sx)
wq, ws = flashinfer.nvfp4_quantize(w, sw)
torch.cuda.synchronize()
print('QUANTIZED', flush=True)
with flashinfer.autotune():
    y = flashinfer.mm_fp4(xq, wq.T, xs, ws.T, 1 / (sx * sw),
                         torch.bfloat16, backend='cutlass')
torch.cuda.synchronize()
assert torch.isfinite(y).all()
assert not invalid_timings, f'Invalid autotuner timings: {invalid_timings}'
print('AUTOTUNE_OK', tuple(y.shape), flush=True)
