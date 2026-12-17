#!/usr/bin/env python3
"""Pinned sparse-prefill cache builder and FlashMLA, with fragmented physical pages."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

def main():
    package=os.environ.get('QVAC_GRID_TEST_DEEPSEEK_PACKAGE')
    venv=os.environ.get('QVAC_GRID_TEST_UPSTREAM_VENV')
    if not package or not Path(package,'manifest.json').is_file() or not venv or not Path(venv,'bin/python').is_file(): return 77
    if Path(sys.prefix).resolve()!=Path(venv).resolve():
        return subprocess.run([str(Path(venv,'bin/python')),*sys.argv]).returncode
    import torch
    if not torch.cuda.is_available(): return 77
    from safetensors.torch import save_file
    from sglang.srt.layers.attention.dsv4.sparse_prefill_utils import SparsePrefillChunkCache
    from sglang.kernels.ops.attention.dsv4.attn import fused_store_cache
    from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
    from sglang.kernels.ops.attention.dsv4.dequant_k_cache import dequantize_k_cache_paged_dsv4
    from sglang.kernels.ops.attention.flash_mla_interface import flash_mla_sparse_fwd,flash_mla_with_kvcache,get_mla_metadata
    torch.manual_seed(418);values={}
    def save(prefix,**items):
        for k,v in items.items():values[prefix+k]=v.cpu().contiguous().clone()
    for case,(seq_cpu,ext_cpu,heads) in enumerate([([1],[1],16),([7,3],[7,2],32),([129,257],[5,129],16),([520,271,8],[17,3,8],64)]):
        p=f'{case}.';rows=sum(ext_cpu)
        def i32(v):return torch.tensor(v,device='cuda',dtype=torch.int32)
        seq,ext=i32(seq_cpu),i32(ext_cpu);req=i32(list(range(1,len(seq_cpu)+1)))
        pos=torch.cat([torch.arange(n-e,n,device='cuda',dtype=torch.int32) for n,e in zip(seq_cpu,ext_cpu)])
        table=torch.zeros(5,768,device='cuda',dtype=torch.int32)
        # Three pages per request, permuted, with a reserved sentinel page.
        physical=torch.randperm(12,device='cuda')+1
        for r in range(len(seq_cpu)):
            table[r+1]=(physical[r*3:r*3+3,None]*256+torch.arange(256,device='cuda')).flatten().int()
        mapping=torch.arange(13*256,device='cuda',dtype=torch.int64)
        pages=torch.cat([(table[r+1,::256]//256)[None].expand(e,-1) for r,e in enumerate(ext_cpu)]).contiguous()
        q=torch.randn(rows,heads,512,device='cuda',dtype=torch.bfloat16);sink=torch.randn(heads,device='cuda')
        padded=torch.nn.functional.pad(q,(0,0,0,64-heads));psink=torch.nn.functional.pad(sink,(0,64-heads))
        swa=torch.zeros(13,KVLayout.V4.page_bytes(256),device='cuda',dtype=torch.uint8)
        kv=torch.randn(12*256,512,device='cuda',dtype=torch.bfloat16)
        fused_store_cache(kv,swa,torch.arange(256,13*256,device='cuda'),page_size=256,type='flashmla')
        meta=SparsePrefillChunkCache.build(seq,ext,ext,pos,req,table,mapping,128,256,rows,max(seq_cpu),sum(min(n,e+127) for n,e in zip(seq_cpu,ext_cpu)),seq_lens_cpu=seq_cpu)
        sk=dequantize_k_cache_paged_dsv4(swa,meta.swa_token_ids,page_size=256)
        dq=q[torch.cumsum(ext,0).long()-1].contiguous();si=torch.full((len(seq_cpu),128),-1,device='cuda',dtype=torch.int32)
        sl=i32([min(n,128) for n in seq_cpu])
        for r,n in enumerate(seq_cpu):si[r,:sl[r]]=table[r+1,max(0,n-128):n]
        save(p,seq=seq,extend=ext,pos=pos,req=req,table=table,mapping=mapping,pages=pages,q=q,sink=sink,swa=swa,swa_slots=meta.swa_token_ids,dq=dq,si=si,sl=sl)
        for ratio in [0,1,2]:
            b=p+f'{ratio}.';width=64
            raw=torch.full((rows,width),-1,device='cuda',dtype=torch.int32)
            for t,position in enumerate(pos.tolist()):
                n=(position+1)//max(ratio,1)
                raw[t,:min(width,n)]=torch.randperm(n,device='cuda')[:width].sort()[0].int()
            extra=None;di=dl=None
            if ratio:
                cp=256//ratio
                extra=torch.zeros(13,KVLayout.V4.page_bytes(cp),device='cuda',dtype=torch.uint8)
                fused_store_cache(torch.randn(12*cp,512,device='cuda',dtype=torch.bfloat16),extra,torch.arange(cp,13*cp,device='cuda'),page_size=cp,type='flashmla')
                gather=meta.ensure_compressed(ratio,pages,cp)
                idx,lens=meta.combine_compressed(ratio,raw)
                ck=dequantize_k_cache_paged_dsv4(extra,gather.flat_token_ids,page_size=cp)
                workspace=torch.cat([ck,sk])
                di=torch.full((len(seq_cpu),64),-1,device='cuda',dtype=torch.int32);dl=i32([max(1,min(64,n//ratio)) for n in seq_cpu])
                for r,n in enumerate(seq_cpu):
                    k=min(64,n//ratio);positions=torch.arange(k,device='cuda')
                    di[r,:k]=table[r+1,positions*ratio]//ratio
                save(b,cache=extra,slots=gather.flat_token_ids,di=di,dl=dl)
            else:idx,lens=meta.c0_combined_indices,meta.c0_combined_lens;workspace=sk
            output=flash_mla_sparse_fwd(padded,workspace,idx.unsqueeze(1),512**-0.5,512,attn_sink=psink,topk_length=lens)[0][:,:heads]
            sched=get_mla_metadata()[0]
            decode=flash_mla_with_kvcache(torch.nn.functional.pad(dq,(0,0,0,64-heads)).unsqueeze(1),swa[:,:256*584].view(13,256,1,584),None,None,512,sched,softmax_scale=512**-0.5,is_fp8_kvcache=True,indices=si.unsqueeze(1),topk_length=sl,attn_sink=psink,extra_k_cache=None if extra is None else extra[:,:cp*584].view(13,cp,1,584),extra_indices_in_kvcache=None if di is None else di.unsqueeze(1),extra_topk_length=dl)[0].squeeze(1)[:,:heads]
            save(b,raw=raw,indices=idx,lens=lens,output=output,decode=decode)
    with tempfile.TemporaryDirectory(dir=os.environ['TMPDIR']) as d:
        save_file(values,str(Path(d)/'model.safetensors'))
        Path(d,'model.safetensors.index.json').write_text(json.dumps({'weight_map':{k:'model.safetensors' for k in values}}))
        subprocess.run([sys.argv[1],d,str(Path(package,'manifest.json')),package],check=True)
    return 0
if __name__=='__main__':sys.exit(main())
