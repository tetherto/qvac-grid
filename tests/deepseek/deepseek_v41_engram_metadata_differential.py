#!/usr/bin/env python3
"""Generate real-checkpoint tokenizer/RNG data, replay history, reject changed inputs."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

def main():
    package=os.environ.get('QVAC_GRID_TEST_DEEPSEEK_PACKAGE')
    checkpoint=os.environ.get('QVAC_GRID_TEST_DEEPSEEK_V41_CHECKPOINT')
    upstream=os.environ.get('QVAC_GRID_TEST_UPSTREAM_SOURCE')
    venv=os.environ.get('QVAC_GRID_TEST_UPSTREAM_VENV')
    if not all([package,checkpoint,upstream,venv]):return 77
    if not all(Path(p).is_dir() for p in [package,checkpoint,upstream,venv]):return 77
    if Path(sys.prefix).resolve()!=Path(venv).resolve():return subprocess.run([str(Path(venv,'bin/python')),*sys.argv]).returncode
    import torch
    if not torch.cuda.is_available():return 77
    from safetensors.torch import save_file
    from sglang.kernels.ops.embeddings.engram_hash import engram_hash_extend_and_commit,engram_hash_ids_and_commit
    root=Path(__file__).resolve().parents[2]
    with tempfile.TemporaryDirectory(dir=os.environ['TMPDIR']) as d:
        d=Path(d);pkg=d/'package';pkg.mkdir();fixtures=d/'fixtures';fixtures.mkdir()
        for path in Path(package).iterdir():
            if path.name not in ['manifest.json','engram_metadata.json']: (pkg/path.name).symlink_to(path.resolve())
        output=pkg/'engram_metadata.json'
        prepare=[sys.executable,str(root/'tools/aot/prepare_v41_engram_metadata.py'),'--upstream',upstream,'--checkpoint',checkpoint,'--output',str(output)]
        for env,flag in [('QVAC_GRID_TEST_UPSTREAM_REVISION','--upstream-revision'),
                         ('QVAC_GRID_TEST_UPSTREAM_TREE_MANIFEST','--upstream-tree-manifest')]:
            if os.environ.get(env):prepare += [flag,os.environ[env]]
        subprocess.run(prepare,check=True)
        manifest=json.loads(Path(package,'manifest.json').read_text())
        manifest['data_files']=[v for v in manifest.get('data_files',[]) if v['name']!='engram_metadata']
        manifest['data_files'].append(dict(name='engram_metadata',file=output.name,sha256=hashlib.sha256(output.read_bytes()).hexdigest(),bytes=output.stat().st_size))
        (pkg/'manifest.json').write_text(json.dumps(manifest))
        m=json.loads(output.read_text());params={k:torch.tensor(m[k],device='cuda',dtype=torch.int64) for k in ['token_map','multipliers','primes','offsets']};params['pad_id']=m['pad_id']
        n=m['max_ngram_size'];history=torch.zeros(5,n-1,device='cuda',dtype=torch.int32)
        history[1,-min(3,n-1):]=torch.tensor([1,2,3][-(n-1):],device='cuda');history[2,-min(2,n-1):]=torch.tensor([8,9][-(n-1):],device='cuda')
        def long(x):return torch.tensor(x,device='cuda',dtype=torch.int64)
        values={}
        def save(prefix,**kw):
            for k,v in kw.items():values[prefix+k]=v.cpu().contiguous().clone()
        slots=long([1,2]);starts=long([0,3]);lengths=long([3,2]);save('',slots=slots,starts=starts,lengths=lengths)
        ids=long([4,400,len(m["token_map"])-1,10,1100]);pos=long([3,4,5,2,3]);loc=long([1,2,3,4,5])
        out=engram_hash_extend_and_commit(ids,pos,history=history,commit_history=history,req_slots=slots,starts=starts,lengths=lengths,num_real=5,history_via_slots=True,out_cache_loc=loc,**params)
        save('extend.',ids=ids,pos=pos,loc=loc,hash=out,history=history)
        ids=long([700,1300]);pos=long([6,4]);loc=long([6,0])
        out=engram_hash_ids_and_commit(ids,pos,history=history,req_slots=slots,out_cache_loc=loc,**params)
        save('decode.',ids=ids,pos=pos,loc=loc,hash=out,history=history)
        history[1]=0;save('',released=history)
        predecessors=torch.zeros(2,n-1,device='cuda',dtype=torch.int32)
        predecessors[0,-1]=1700;predecessors[1,-1]=1800
        ids=values['extend.ids'].cuda();pos=values['extend.pos'].cuda();loc=values['extend.loc'].cuda()
        out=engram_hash_extend_and_commit(ids,pos,history=predecessors,commit_history=history,req_slots=slots,starts=starts,lengths=lengths,num_real=5,history_via_slots=False,out_cache_loc=loc,**params)
        save('snapshot.',predecessors=predecessors,hash=out,history=history)
        save_file(values,str(fixtures/'model.safetensors'));(fixtures/'model.safetensors.index.json').write_text(json.dumps({'weight_map':{k:'model.safetensors' for k in values}}))
        cmd=[sys.argv[1],str(fixtures),checkpoint,str(pkg/'manifest.json'),str(pkg)]
        subprocess.run(cmd,check=True)
        changed=d/'changed';changed.mkdir()
        for name in m['input_sha256']:
            path=Path(checkpoint,name)
            if path.is_file():(changed/name).symlink_to(path.resolve())
        (changed/'tokenizer.json').unlink();(changed/'tokenizer.json').write_text('{}')
        cmd[2]=str(changed);result=subprocess.run(cmd,capture_output=True,text=True)
        if result.returncode==0 or 'does not match tokenizer.json' not in result.stderr:raise AssertionError(result.stderr)
        print('changed-tokenizer rejection passed')
    return 0
if __name__=='__main__':sys.exit(main())
