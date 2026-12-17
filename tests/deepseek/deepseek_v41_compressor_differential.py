#!/usr/bin/env python3
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import json

def main():
    package=os.environ.get('QVAC_GRID_TEST_DEEPSEEK_PACKAGE')
    venv=os.environ.get('QVAC_GRID_TEST_UPSTREAM_VENV')
    if not package or not Path(package,'manifest.json').is_file() or not venv or not Path(venv,'bin/python').is_file(): return 77
    if Path(sys.prefix).resolve()!=Path(venv).resolve():
        return subprocess.run([str(Path(venv,'bin/python')),*sys.argv]).returncode
    import torch
    if not torch.cuda.is_available(): return 77
    from safetensors.torch import save_file
    from sglang.srt.layers.attention.dsv4.dsv41_sparse import DeepseekV41Compressor
    torch.manual_seed(41)
    values={}
    with torch.no_grad():
        for dim in [64,128,512]:
            for ratio in [1,2]:
                hidden=5120 if dim==512 else 256
                c=DeepseekV41Compressor(hidden,dim,ratio,1e-20,fused_compress=False).cuda().bfloat16()
                c.norm.weight.copy_(torch.randn(dim,device='cuda').bfloat16())
                key=f'{dim}.{ratio}.'
                values[key+'wkv']=c.wkv.weight.cpu()
                values[key+'norm']=c.norm.weight.cpu()
                if ratio==2: values[key+'wgate']=c.wgate.weight.cpu()
                for rows in [2,8,34,128]:
                    prefix=key+str(rows)+'.'
                    x=torch.randn(rows,hidden,device='cuda',dtype=torch.bfloat16)
                    kv,score=c.project(x)
                    values[prefix+'x']=x.cpu(); values[prefix+'kv']=kv.cpu()
                    if ratio==2:
                        values[prefix+'score']=score.cpu()
                        kv=c.pool_pairs(kv.reshape(-1,2,dim),score.reshape(-1,2,dim))
                        values[prefix+'pooled']=kv.cpu()
                    values[prefix+'finished']=c.finish(kv).cpu()
    with tempfile.TemporaryDirectory(dir=os.environ['TMPDIR']) as d:
        save_file(values,str(Path(d)/'model.safetensors'))
        (Path(d)/'model.safetensors.index.json').write_text(json.dumps({'weight_map':{k:'model.safetensors' for k in values}}))
        subprocess.run([sys.argv[1],d,str(Path(package)/'manifest.json'),package],check=True)
    return 0
if __name__=='__main__': sys.exit(main())
