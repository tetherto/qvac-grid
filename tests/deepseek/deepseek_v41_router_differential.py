#!/usr/bin/env python3
"""SGLang's fused router, including V4.1 log1p and padded expert width."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def main():
    package = os.environ.get('QVAC_GRID_TEST_DEEPSEEK_PACKAGE')
    if not package or not Path(package,'manifest.json').is_file():
        print('QVAC_GRID_TEST_SKIPPED: DeepSeek kernel package missing')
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
    from sglang.kernels.ops.moe.moe_fused_gate import moe_fused_gate
    values={}
    for experts in [64,256,384]:
        for rows in [1,7,33]:
            for log1p in [False,True]:
                key=f'{experts}.{rows}.{int(log1p)}'
                logits=(torch.sin(torch.arange(rows*experts,device='cuda',dtype=torch.float32)*0.31)*30).view(rows,experts)
                # Includes infinities and signed zeros without making every
                # route weight NaN (byte equality checks the kernel outputs).
                logits[0,0] = -float('inf')
                bias=torch.cos(torch.arange(experts,device='cuda',dtype=torch.float32)*0.17)*0.1
                weights,ids=moe_fused_gate(logits,bias,topk=6,scoring_func='sqrtsoftplus',
                    renormalize=True,routed_scaling_factor=1.5,
                    apply_routed_scaling_factor_on_output=True,sqrtsoftplus_log1p=log1p)
                for suffix,tensor in [('logits',logits),('bias',bias),('weights',weights),('ids',ids)]:
                    values[key+'.'+suffix]=tensor.cpu()
    with tempfile.TemporaryDirectory(dir=os.environ['TMPDIR']) as directory:
        save_file(values,str(Path(directory)/'model.safetensors'))
        (Path(directory)/'model.safetensors.index.json').write_text(json.dumps({'weight_map':{name:'model.safetensors' for name in values}}))
        subprocess.run([sys.argv[1],directory,str(Path(package)/'manifest.json'),package],check=True)
    return 0

if __name__ == '__main__':
    sys.exit(main())
