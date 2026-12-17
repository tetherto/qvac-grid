#!/usr/bin/env python3
"""Prepare FlashInfer's complete tactic search for observed production GEMMs.

Shapes come from a recorded SGLang cache and its uncovered-shape warnings.
This offline preparation does not patch the model, scheduler, or autotuner.
The resulting cache can be loaded before capture by the reference server.
Native packages must contain choices for their supported runners only.
Existing caches and evidence are never overwritten.
"""
import argparse
import ast
import hashlib
import json
import math
from pathlib import Path
import re

from normalize_autotune import flashinfer_rows


RUNNER_BACKENDS={
    ('fp4_gemm','CutlassFp4GemmRunner'):'cutlass',
    ('fp4_gemm','CuteDSLFp4GemmRunner'):'cute-dsl',
    ('fp8_gemm','CublasFp8GemmRunner'):'cublas',
}


def retained_choices(source, prepared):
    old={key:value for key,value in source.items() if not key.startswith('_')}
    missing=[key for key in old if key not in prepared]
    changed=[key for key in old if key in prepared and old[key]!=prepared[key]]
    return dict(status='fail' if missing or changed else 'pass',
                retained=len(old)-len(missing)-len(changed),missing=missing,changed=changed)


def operations(cache, logs):
    found={}
    def add(op,runner,m,n,k):
        if (op,runner) not in RUNNER_BACKENDS:raise ValueError(f'unsupported observed GEMM: {op}/{runner}')
        key=(op,runner,n,k);found[key]=max(m,found.get(key,0))
    for row in flashinfer_rows(cache):
        add(row['op'],row['runner'],row['m_bucket'],row['n'],row['k'])
    pattern=re.compile(r'No tuned config covers (\w+) input_shapes=(.*?);\s*falling back to runner=(\w+) tactic=')
    for path in logs:
        for op,raw,runner in pattern.findall(path.read_text()):
            shapes=ast.literal_eval(raw)
            if op=='fp4_gemm':m,k=shapes[0];k*=2;n=shapes[1][1]
            elif op=='fp8_gemm':_,m,k=shapes[0];n=shapes[1][2]
            else:raise ValueError('unsupported uncovered operation: '+op)
            add(op,runner,m,n,k)
    if not found:raise ValueError('no observed GEMMs')
    return [dict(op=op,runner=runner,backend=RUNNER_BACKENDS[op,runner],m=m,n=n,k=k)
            for (op,runner,n,k),m in sorted(found.items())]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--logs',type=Path,nargs='+',required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--output-dtype',choices=['bfloat16','float16'],required=True)
    p.add_argument('--minimum-tokens',type=int,default=1,
                   help='minimum ceiling from the intended serving batch capacity')
    a=p.parse_args();ops=operations(a.cache,a.logs)
    if a.minimum_tokens<=0:raise ValueError('positive minimum token ceiling required')
    for op in ops:op['m']=max(op['m'],a.minimum_tokens)
    a.output.mkdir(parents=True,exist_ok=False)
    prepared_cache=a.output/'cache.json'
    # Use the autotuner's ordinary persistent-cache behavior: retain previously
    # validated choices and search uncovered shapes/runners. Never mutate
    # the input cache or select a different tactic after viewing benchmarks.
    with prepared_cache.open('xb') as f:f.write(a.cache.read_bytes())
    sources=[a.cache,*a.logs]
    provenance=dict(operations=ops,output_dtype=a.output_dtype,minimum_tokens=a.minimum_tokens,
        tool_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        sources=[dict(path=str(path.resolve()),sha256=hashlib.sha256(path.read_bytes()).hexdigest()) for path in sources])
    (a.output/'inputs.json').write_text(json.dumps(provenance,indent=2))
    import torch
    import flashinfer
    from flashinfer.autotuner import AutoTuner
    torch.manual_seed(1234)
    original=AutoTuner._profile_single_kernel
    profiles=[]
    def profile(self,runner,inputs,tactic,*args,**kwargs):
        elapsed=original(self,runner,inputs,tactic,*args,**kwargs)
        row=dict(runner=type(runner).__name__,tactic=repr(tactic),milliseconds=elapsed)
        profiles.append(row);print(json.dumps(row),flush=True)
        if not math.isfinite(elapsed) or elapsed<=0:raise RuntimeError('invalid autotune timing')
        return elapsed
    AutoTuner._profile_single_kernel=profile
    dtype=getattr(torch,a.output_dtype)
    with flashinfer.autotune(cache=str(prepared_cache)):
        for op in ops:
            print('OPERATION',json.dumps(op),flush=True)
            m,n,k=(op[key] for key in ('m','n','k'))
            x=torch.randn(m,k,device='cuda',dtype=dtype)
            w=torch.randn(n,k,device='cuda',dtype=dtype)
            if op['op']=='fp4_gemm':
                sx=(448*6)/x.float().abs().max();sw=(448*6)/w.float().abs().max()
                xq,xs=flashinfer.nvfp4_quantize(x,sx);wq,ws=flashinfer.nvfp4_quantize(w,sw)
                del x,w
                y=flashinfer.mm_fp4(xq,wq.T,xs,ws.T,1/(sx*sw),dtype,backend=op['backend'])
                del xq,wq,xs,ws,sx,sw
            else:
                xq=x.to(torch.float8_e4m3fn).unsqueeze(0)
                wq=w.to(torch.float8_e4m3fn).T.unsqueeze(0)
                del x,w
                scale=torch.ones(1,device='cuda',dtype=torch.float32)
                y=flashinfer.bmm_fp8(xq,wq,scale,scale,dtype,backend=op['backend'])
                del xq,wq,scale
            torch.cuda.synchronize()
            if not torch.isfinite(y).all():raise RuntimeError('nonfinite GEMM output')
            del y
    if not profiles:raise RuntimeError('no candidate profiles were executed')
    (a.output/'profiles.json').write_text(json.dumps(profiles))
    retention=retained_choices(json.loads(a.cache.read_text()),json.loads(prepared_cache.read_text()))
    (a.output/'result.json').write_text(json.dumps(dict(status=retention['status'],operations=ops,
        retained_choices=retention,
        profile_count=len(profiles),torch=torch.__version__,flashinfer=flashinfer.__version__,
        cache_sha256=hashlib.sha256((a.output/'cache.json').read_bytes()).hexdigest()),indent=2))
    if retention['status']!='pass':raise RuntimeError('prepared cache changed existing tactic choices')


if __name__=='__main__':main()
