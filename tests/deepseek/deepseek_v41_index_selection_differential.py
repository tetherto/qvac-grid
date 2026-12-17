#!/usr/bin/env python3
"""Run pinned candidate helpers and the backend's selection sequence on fixtures."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from deepseek_v41_cpu_differential import execute, selected, source

def main():
    root=os.environ.get('QVAC_GRID_TEST_UPSTREAM_SOURCE')
    if not root or not Path(root).is_dir(): return 77
    device, pin = sys.argv[2:]
    checkout = subprocess.run(['git', '-C', root, 'cat-file', '-e', f'{pin}^{{commit}}'],
                              stderr=subprocess.DEVNULL)
    if checkout.returncode:
        return 77
    import torch
    import torch.nn.functional as F
    from safetensors.torch import save_file
    if device=='cuda' and not torch.cuda.is_available(): return 77
    ns=dict(torch=torch,F=F)
    directory = 'kernels/ops/attention/dsv4'
    execute(selected(source(root, f'{directory}/candidate_table.py', pin),
                     {'CANDIDATE_BLOCK_SIZE'}), ns)
    execute(selected(source(root, f'{directory}/candidate_blocks.py', pin),
                     {'candidate_topk', 'topk_among_blocks', 'select_candidate_block_ids'}), ns)
    torch.manual_seed(46)
    values={}
    for i in range(96):
        width=[1,7,8,9,23,24,25,65][i%8]
        rows=[1,3,7][i//8%3]
        s=torch.randn(rows,width,device=device)
        if i%4==0: s=s.round()  # ties and underfilled candidate blocks
        lens=torch.randint(0,width+1,(rows,),device=device)
        s=s.masked_fill(torch.arange(width,device=device)[None,:]>=lens[:,None],-torch.inf)
        slots=torch.randperm(width,device=device)*2+256
        if i%2: slots=slots.expand(rows,-1).clone()+torch.arange(rows,device=device)[:,None]*512
        mask=ns['select_candidate_block_ids'](s,lens[:,None],3,8)
        def select(consume):
            if consume:
                idx=ns['topk_among_blocks'](s,lens,mask,min(17,width),8)
                idx=idx.masked_fill(idx<0,width)
            else:
                idx=s.topk(min(17,width),dim=-1,sorted=False).indices
            idx=idx.sort(dim=-1).values
            reach=idx<lens[:,None]
            table=slots.expand(rows,-1)
            return (torch.where(reach,table.gather(1,idx.clamp_max(width-1)),-1).int(),
                    torch.where(reach,idx,-1).int())
        candidate_slots,raw=select(True); plain,plain_raw=select(False)
        for k,v in dict(scores=s,lens=lens,slots=slots,mask=mask,selected=candidate_slots,raw=raw,plain=plain,plain_raw=plain_raw).items():
            values[f'{i}.{k}']=v.cpu().contiguous()
    with tempfile.TemporaryDirectory(dir=os.environ['TMPDIR']) as d:
        save_file(values,str(Path(d)/'model.safetensors'))
        (Path(d)/'model.safetensors.index.json').write_text(json.dumps({'weight_map':{k:'model.safetensors' for k in values}}))
        subprocess.run([sys.argv[1],d,device],check=True)
    return 0
if __name__=='__main__': sys.exit(main())
