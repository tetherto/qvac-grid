#!/usr/bin/env python3
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def main():
    package=os.environ.get('QVAC_GRID_TEST_DEEPSEEK_PACKAGE')
    if not package or not Path(package,'manifest.json').is_file():
        return 77
    venv=os.environ.get('QVAC_GRID_TEST_UPSTREAM_VENV')
    if not venv or not Path(venv,'bin/python').is_file():
        print('QVAC_GRID_TEST_SKIPPED: pinned upstream virtualenv missing')
        return 77
    if Path(sys.prefix).resolve()!=Path(venv).resolve():
        return subprocess.run([str(Path(venv,'bin/python')),*sys.argv]).returncode
    import torch
    if not torch.cuda.is_available():
        return 77
    from safetensors.torch import save_file
    from sglang.kernels.ops.embeddings.engram_gather import engram_gather
    from sglang.kernels.ops.embeddings.engram_gate import fused_engram_gate
    weight=((torch.arange(11*256,device='cuda')%23)-11).view(11,256).to(torch.float8_e4m3fn)
    scale=((torch.arange(11*8,device='cuda')%7)+124).byte().view(11,8).view(torch.float8_e8m0fnu)
    ids=torch.tensor([0,10,-1,11,3,5,3],device='cuda')
    output=torch.empty((7,256),device='cuda',dtype=torch.bfloat16)
    engram_gather(weight.data_ptr(),scale.data_ptr(),ids,output,256,32,row_hi=11)
    values={k:v.cpu() for k,v in dict(weight=weight,scale=scale,ids=ids,gather=output).items()}
    for name,t,hc,d in [('small',3,2,128),('model',7,4,5120)]:
        def wave(shape,freq):
            import math
            return torch.sin(torch.arange(math.prod(shape),device='cuda')*freq).reshape(shape).bfloat16()
        x=wave((t,hc,d),0.13); kv=wave((t,(hc+1)*d),0.27)
        qw=wave((hc,d),0.07); kw=wave((hc,d),0.31)
        out=fused_engram_gate(x,kv,qw,kw,1e-20,1e-6)
        for key,value in dict(x=x,kv=kv,qw=qw,kw=kw,out=out).items(): values[name+'.'+key]=value.cpu()
    from sglang.kernels.ops.embeddings.engram_hash import engram_hash_extend_and_commit, engram_hash_ids_and_commit
    tm=torch.arange(64,device='cuda',dtype=torch.int64)%31
    mult=torch.tensor([[3,7,11,13],[17,19,23,29]],device='cuda')
    primes=torch.tensor([[[11,13],[17,19],[23,29]],[[31,37],[41,43],[47,53]]],device='cuda')
    flat=primes.flatten(1)
    offsets=torch.cat([torch.zeros((2,1),device='cuda',dtype=torch.int64),flat.cumsum(1)[:,:-1]],1)
    history=torch.zeros((4,3),device='cuda',dtype=torch.int32)
    history[0]=torch.tensor([1,2,3],device='cuda'); history[1]=torch.tensor([0,8,9],device='cuda')
    params=dict(token_map=tm,multipliers=mult,primes=primes,offsets=offsets,pad_id=2)
    for k,v in params.items():
        if isinstance(v,torch.Tensor): values['hash.'+k]=v.cpu()
    ids=torch.tensor([4,5,6,10,11,12,0],device='cuda')
    positions=torch.tensor([3,4,5,2,3,0,0],device='cuda')
    slots=torch.tensor([0,1,2],device='cuda')
    starts=torch.tensor([0,3,5],device='cuda'); lengths=torch.tensor([3,2,1],device='cuda')
    loc=torch.tensor([1,2,3,4,5,6,0],device='cuda')
    out=engram_hash_extend_and_commit(ids,positions,history=history,commit_history=history,
        req_slots=slots,starts=starts,lengths=lengths,num_real=6,history_via_slots=True,out_cache_loc=loc,**params)
    for k,v in dict(ids=ids,positions=positions,slots=slots,starts=starts,lengths=lengths,loc=loc,out=out,history=history).items(): values['extend.'+k]=v.cpu()
    ids=torch.tensor([7,13,14],device='cuda'); positions=torch.tensor([6,4,1],device='cuda'); loc=torch.tensor([7,0,8],device='cuda')
    out=engram_hash_ids_and_commit(ids,positions,history=history,req_slots=slots,out_cache_loc=loc,**params)
    for k,v in dict(ids=ids,positions=positions,loc=loc,out=out,history=history).items(): values['decode.'+k]=v.cpu()
    with tempfile.TemporaryDirectory(dir=os.environ['TMPDIR']) as directory:
        save_file(values,str(Path(directory)/'model.safetensors'))
        (Path(directory)/'model.safetensors.index.json').write_text(json.dumps({'weight_map':{k:'model.safetensors' for k in values}}))
        subprocess.run([sys.argv[1],directory,str(Path(package)/'manifest.json'),package],check=True)
    return 0

if __name__=='__main__':
    sys.exit(main())
