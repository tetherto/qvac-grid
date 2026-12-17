#!/usr/bin/env python3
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
    from sglang.kernels.ops.attention.dsv4.fp4_indexer import fp4_index_logits_paged,finish_paged_indexer_topk
    from sglang.kernels.ops.attention.dsv4.candidate_blocks import amax_topk_blocks,candidate_block_mask
    from sglang.kernels.ops.attention.dsv4.topk import plan_topk_v2,topk_transform_paged_v2
    from sglang.kernels.ops.kvcache.dsv4_fp4_index_k_cache import store_fp4_index_k_cache
    torch.manual_seed(417)
    values={};case=0
    for ratio in [1,2]:
      for width in [7,63,129,521]:
       for rows in [1,3,8]:
        q=torch.randn(rows,32,128,device='cuda',dtype=torch.bfloat16)
        w=torch.randn(rows,32,device='cuda',dtype=torch.bfloat16)
        req=torch.randperm(rows,device='cuda',dtype=torch.int64)+1
        table=torch.arange((rows+1)*((width*ratio+255)//256*256),device='cuda',dtype=torch.int32).view(rows+1,-1)
        nslots=table.numel()//ratio
        cache=torch.zeros(((nslots+63)//64,64*68),device='cuda',dtype=torch.uint8)
        keys=torch.randn(nslots,128,device='cuda',dtype=torch.bfloat16)
        store_fp4_index_k_cache(keys,cache,torch.arange(nslots,device='cuda'),page_size=64,rne=True)
        lens=torch.linspace(0,width,rows,device='cuda').to(torch.int32) if rows>1 else torch.tensor([width],device='cuda',dtype=torch.int32)
        scores=fp4_index_logits_paged(q,w,req,table,lens,cache,64,width,ratio)
        blocks=amax_topk_blocks(scores,lens,(lens+7)//8,3)
        mask=candidate_block_mask(blocks,width,8)
        def select(s,masked):
            plan=plan_topk_v2(lens)
            idx=torch.empty(rows,min(17,width),device='cuda',dtype=torch.int32)
            # keep the non-adjacent plan/topk launch requirement
            pages=torch.full((rows,17),-1,device='cuda',dtype=torch.int32)
            raw=torch.empty_like(pages)
            topk_transform_paged_v2(s,lens,None,idx,1,plan)
            finish_paged_indexer_topk(idx,s,lens,req,table,pages,raw,ratio,masked)
            return pages,raw
        pages,raw=select(scores,False)
        masked=fp4_index_logits_paged(q,w,req,table,lens,cache,64,width,ratio,mask)
        masked_pages,masked_raw=select(masked,True)
        indices=torch.arange(min(17,width)-1,-1,-1,device='cuda',dtype=torch.int32).repeat(rows,1)
        finish_pages=torch.empty(rows+2,32,device='cuda',dtype=torch.int32);finish_raw=torch.empty_like(finish_pages)
        finish_paged_indexer_topk(indices,scores,lens,req,table,finish_pages,finish_raw,ratio,True)
        visible=torch.arange(width,device='cuda')[None,:]<lens[:,None]
        for name,v in dict(q=q,w=w,req=req,table=table,lens=lens,cache=cache,ratio=torch.tensor(ratio),
            scores=scores.masked_fill(~visible,0),blocks=blocks.sort(-1).values,mask=mask,raw=raw,pages=pages,
            masked_scores=masked.masked_fill(~visible,0),masked_pages=masked_pages,masked_raw=masked_raw,
            indices=indices,finish_pages=finish_pages,finish_raw=finish_raw).items(): values[f'{case}.{name}']=v.cpu().contiguous()
        case+=1
    with tempfile.TemporaryDirectory(dir=os.environ['TMPDIR']) as d:
        save_file(values,str(Path(d)/'model.safetensors'))
        Path(d,'model.safetensors.index.json').write_text(json.dumps({'weight_map':{k:'model.safetensors' for k in values}}))
        subprocess.run([sys.argv[1],d,str(Path(package,'manifest.json')),package],check=True)
    return 0
if __name__=='__main__':sys.exit(main())
