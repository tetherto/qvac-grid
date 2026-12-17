#!/usr/bin/env python3
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import json
from contextlib import nullcontext

def main():
    streams='--streams' in sys.argv[2:]
    package=os.environ.get('QVAC_GRID_TEST_DEEPSEEK_PACKAGE')
    venv=os.environ.get('QVAC_GRID_TEST_UPSTREAM_VENV')
    if not package or not Path(package,'manifest.json').is_file() or not venv or not Path(venv,'bin/python').is_file():
        return 77
    if streams:
        manifest=json.loads(Path(package,'manifest.json').read_text())
        policy=next((r for r in manifest.get('data_files',[])
                     if r.get('name')=='mhc_stream_policy'),None)
        # Legacy packages do not declare the asynchronous backend capability.
        # A present policy is still validated by the native loader; corrupt
        # metadata or a failed positive comparison must never become a skip.
        if policy is None or not Path(package,policy['file']).is_file():
            return 77
    if Path(sys.prefix).resolve()!=Path(venv).resolve():
        return subprocess.run([str(Path(venv,'bin/python')),*sys.argv]).returncode
    import torch
    if not torch.cuda.is_available(): return 77
    from safetensors.torch import save_file
    from unittest.mock import patch
    from sglang.srt.models.deepseek_v4_mhc import HcConfig,HcSubLayer,HcState,mix_stats,combine,post
    from sglang.kernels.ops.layernorm.mhc import split_bf16_hc_weight, mhc_combine
    from sglang.srt.layers.layernorm import RMSNorm
    torch.manual_seed(41)
    fn=torch.randn(24,20480,device='cuda')*0.01
    scale=torch.randn(3,device='cuda')
    base=torch.randn(24,device='cuda')
    norm=RMSNorm(5120,eps=1e-20).cuda().bfloat16()
    norm.weight.data.copy_(torch.randn(5120,device='cuda').bfloat16())
    cfg=HcConfig(mult=4,sinkhorn_iters=20,eps=1e-6,rms_eps=1e-20,hidden=5120,pre_from_prev=True,cp_prefill=False)
    hc=HcSubLayer(cfg,fn,scale,base,norm,None,split_bf16_hc_weight(fn))
    values={k:v.cpu() for k,v in dict(fn=fn,scale=scale,base=base,norm=norm.weight).items()}
    # This module check has no published serving context or context parallelism.
    with torch.no_grad(), patch("sglang.kernels.ops.layernorm.mhc.is_dsa_prefill_cp_interleave", return_value=False):
        for rows in ([1,2,8,31,32,49,64,65,96,97,128,256,512] if streams else [1,2,8,31,32,49,64,65,96,97,128,4096]):
            x=torch.randn(rows,4,5120,device='cuda',dtype=torch.bfloat16)
            y=torch.randn(rows,5120,device='cuda',dtype=torch.bfloat16)
            pre,p,c=mix_stats(hc,x)
            first=combine(hc,HcState(x))
            updated=post(cfg,y,x,p,c)
            nxt=combine(hc,HcState(updated,pre))
            final=norm(mhc_combine(updated.flatten(1),pre,4,updated.dtype))
            for k,v in dict(x=x,y=y,pre=pre,post=p,comb=c,first=first,updated=updated,next=nxt,final=final).items():
                values[str(rows)+'.'+k]=v.cpu().contiguous()
            # Changed-input graph replay exercises the same standalone HC
            # kernels used by target and DSpark, including dispatch cutoffs.
            x2=torch.randn_like(x)
            y2=torch.randn_like(y)
            pre2,p2,c2=mix_stats(hc,x2)
            updated2=post(cfg,y2,x2,p2,c2)
            nxt2=combine(hc,HcState(updated2,pre2))
            for k,v in dict(x=x2,y=y2,pre=pre2,post=p2,comb=c2,updated=updated2,next=nxt2).items():
                values[str(rows)+'.replay.'+k]=v.cpu().contiguous()
        # Reuse one native kernel owner across different hidden widths: the
        # TileLang module cache key must include the complete shape.
        from sglang.kernels.ops.layernorm.mhc import mhc_post
        for h in ([] if streams else [256,4096]):
            x=torch.randn(257,4,h,device='cuda',dtype=torch.bfloat16)
            y=torch.randn(257,h,device='cuda',dtype=torch.bfloat16)
            p=torch.randn(257,4,device='cuda')
            c=torch.randn(257,4,4,device='cuda')
            out=mhc_post(y,x,p,c)
            for k,v in dict(x=x,y=y,p=p,c=c,out=out).items():
                values[f'cache.{h}.{k}']=v.cpu().contiguous()
    evidence=os.environ.get('QVAC_GRID_TEST_V41_HC_EVIDENCE_DIR')
    if evidence:Path(evidence).mkdir(parents=True,exist_ok=True)
    with (nullcontext(evidence) if evidence else tempfile.TemporaryDirectory(dir=os.environ['TMPDIR'])) as d:
        save_file(values,str(Path(d)/'model.safetensors'))
        (Path(d)/'model.safetensors.index.json').write_text(json.dumps({'weight_map':{k:'model.safetensors' for k in values}}))
        subprocess.run([sys.argv[1],d,str(Path(package)/'manifest.json'),package]+
                       (['--streams'] if '--streams' in sys.argv[2:] else []),check=True)
    return 0
if __name__=='__main__': sys.exit(main())
