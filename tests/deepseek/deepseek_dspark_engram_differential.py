#!/usr/bin/env python3
"""Only newly split verify/partial commit; retain completed target Engram tests."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
sys.path.append(str(Path(__file__).resolve().parents[2] / "tools"))
from sglang_commit import SGLANG_COMMIT  # noqa: E402


def main():
    package=os.environ.get('QVAC_GRID_TEST_DEEPSEEK_V41_PACKAGE')
    checkpoint=os.environ.get('QVAC_GRID_TEST_DEEPSEEK_V41_CHECKPOINT')
    upstream=os.environ.get('QVAC_GRID_TEST_UPSTREAM_SOURCE')
    venv=os.environ.get('QVAC_GRID_TEST_UPSTREAM_VENV')
    if not all([package,checkpoint,upstream,venv]):return 77
    if not all(Path(p).is_dir() for p in [package,checkpoint,upstream,venv]):return 77
    if Path(sys.prefix).resolve()!=Path(venv).resolve():return subprocess.run([str(Path(venv,'bin/python')),*sys.argv]).returncode
    import torch
    if not torch.cuda.is_available():return 77
    from safetensors.torch import save_file
    rel='python/sglang/kernels/ops/embeddings/engram_hash.py';pin=SGLANG_COMMIT
    source=subprocess.check_output(['git','-C',upstream,'show',pin+':'+rel]);assert Path(upstream,rel).read_bytes()==source
    from sglang.kernels.ops.embeddings.engram_hash import engram_hash_extend_and_commit
    metadata=json.loads(Path(package,'engram_metadata.json').read_text());n=metadata['max_ngram_size']
    params={k:torch.tensor(metadata[k],device='cuda',dtype=torch.int64) for k in ['token_map','multipliers','primes','offsets']};params['pad_id']=metadata['pad_id']
    history=torch.zeros(5,n-1,device='cuda',dtype=torch.int32)
    for slot,prefix in [(1,[1,2,3]),(2,[8,9]),(3,[7])]:history[slot,-min(len(prefix),n-1):]=torch.tensor(prefix[-(n-1):],device='cuda')
    def long(x):return torch.tensor(x,device='cuda',dtype=torch.int64)
    values={}
    for t,(slots,prefixes,commits) in enumerate([([1,2,0],[3,2,0],[1,6,0]),([1,2,3],[4,8,1],[0,1,6]),([1,2,3],[0,9,7],[6,0,2])]):
        if t==2:history[1].zero_()
        ids=torch.arange(18,device='cuda',dtype=torch.int64)+100*(t+1);positions=long([p+j for p in prefixes for j in range(6)])
        slots=long(slots);starts=long([0,6,12]);commits=long(commits);loc=long([slot*256+j if slot else 0 for slot in slots.tolist() for j in range(6)])
        before=history.clone()
        out=engram_hash_extend_and_commit(ids,positions,history=history,commit_history=history,req_slots=slots,starts=starts,lengths=commits,num_real=18,history_via_slots=True,out_cache_loc=loc,**params)
        for name,value in dict(ids=ids,pos=positions,slots=slots,starts=starts,commits=commits,loc=loc,before=before,hash=out,history=history).items():values[f'{t}.{name}']=value.cpu().contiguous().clone()
    def write(directory):
        p=Path(directory);p.mkdir(parents=True,exist_ok=True);save_file(values,str(p/'model.safetensors'));(p/'model.safetensors.index.json').write_text(json.dumps({'weight_map':{k:'model.safetensors' for k in values}}));(p/'reference.json').write_text(json.dumps(dict(pin=pin,source_sha256=hashlib.sha256(source).hexdigest(),checks=9,device=torch.cuda.get_device_name())))
    if len(sys.argv)>2 and sys.argv[2]=='--capture-only':write(sys.argv[3]);return 0
    with tempfile.TemporaryDirectory(dir=os.environ['TMPDIR']) as directory:
        write(directory);return subprocess.run([sys.argv[1],directory,checkpoint,str(Path(package,'manifest.json')),package,'--verify-only']).returncode

if __name__=='__main__':sys.exit(main())
