#!/usr/bin/env python3
"""Only the newly enabled speculative C2 rings; no target cache replay."""
import ast
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
sys.path.append(str(Path(__file__).resolve().parents[2] / "tools"))
from sglang_commit import SGLANG_COMMIT  # noqa: E402


def main():
    package=os.environ.get('QVAC_GRID_TEST_DEEPSEEK_V41_PACKAGE')
    upstream=os.environ.get('QVAC_GRID_TEST_UPSTREAM_SOURCE')
    venv=os.environ.get('QVAC_GRID_TEST_UPSTREAM_VENV')
    if not all([package,upstream,venv]):return 77
    if not Path(package,'manifest.json').is_file():return 77
    if Path(sys.prefix).resolve()!=Path(venv).resolve():return subprocess.run([str(Path(venv,'bin/python')),*sys.argv]).returncode
    import torch
    if not torch.cuda.is_available():return 77
    from safetensors.torch import save_file
    from sglang.srt.mem_cache.deepseek_v4_compress_state import KVAndScore
    pin=SGLANG_COMMIT;rel='python/sglang/srt/layers/attention/deepseek_v4_backend.py'
    text=subprocess.check_output(['git','-C',upstream,'show',pin+':'+rel],text=True)
    assert Path(upstream,rel).read_text()==text
    tree=ast.parse(text);fn=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='_low_ratio_pair_partners');fn.decorator_list=[]
    scope=dict(torch=torch,Tuple=tuple,KVAndScore=KVAndScore)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[fn],type_ignores=[])),'verified_pinned_pair_partners','exec'),scope)
    values={};torch.manual_seed(41028)
    def save(key,t):values[key]=t.detach().cpu().contiguous().clone()
    for ring in [8,16]:
      class State:
        ring_size=ring
        def __init__(self):
          self.buffer=torch.empty(6*ring+2,1024,device='cuda');self.buffer[:,:512]=0;self.buffer[:,512:]=-torch.inf
        def translate_from_req_position_to_state_loc(self,req,pos):return (req*ring+pos%ring).masked_fill(pos<0,-1)
        def get_state_by_state_loc(self,loc):return KVAndScore.from_kv_score(kv=self.buffer[loc,:512],score=self.buffer[loc,512:])
        def set_state_by_state_loc(self,loc,value):
          self.buffer[loc]=torch.cat([value.kv,value.score],-1);self.buffer[-1,:512]=0;self.buffer[-1,512:]=-torch.inf
      state=State();base=f'ring.{ring}.';save(base+'state',state.buffer)
      obj=SimpleNamespace(token_to_kv_pool=SimpleNamespace(get_attention_compress_states=lambda layer:state))
      # Long prefill wraps; then a full verify is only partly accepted. Its
      # next verify replaces the rejected suffix. Padding shares slot zero.
      cases=[([1]*(ring+3)+[2]*(ring+1),list(range(ring+3))+list(range(ring+1)),[False]*(2*ring+4)),
             ([1]*6+[2]*6+[0]*6,list(range(ring+3,ring+9))+list(range(ring+1,ring+7))+[0]*6,[False]*12+[True]*6),
             ([1]*6+[2]*6,list(range(ring+5,ring+11))+list(range(ring+2,ring+8)),[False]*12),
             ([2]*6+[1]*6,list(range(ring+8,ring+14))+list(range(ring+11,ring+17)),[False]*12),
             ([],[],[])]
      for t,(requests,positions,padding) in enumerate(cases):
        req=torch.tensor(requests,device='cuda',dtype=torch.int64);pos=torch.tensor(positions,device='cuda',dtype=torch.int64);pad=torch.tensor(padding,device='cuda',dtype=torch.bool)
        kv=torch.randn(len(requests),512,device='cuda');score=torch.randn_like(kv)
        pk,ps=scope['_low_ratio_pair_partners'](obj,layer_id=0,kv=kv,score=score,req=req,pos=pos,pad=pad)
        for name,tensor in dict(req=req,pos=pos,pad=pad,kv=kv,score=score,partner_kv=pk,partner_score=ps,state=state.buffer).items():save(base+str(t)+'.'+name,tensor)
    def write(directory):
      p=Path(directory);p.mkdir(parents=True,exist_ok=True);save_file(values,str(p/'model.safetensors'));(p/'model.safetensors.index.json').write_text(json.dumps({'weight_map':{k:'model.safetensors' for k in values}}));(p/'reference.json').write_text(json.dumps(dict(pin=pin,source_sha256=hashlib.sha256(text.encode()).hexdigest(),checks=30,device=torch.cuda.get_device_name())))
    if len(sys.argv)>2 and sys.argv[2]=='--capture-only':write(sys.argv[3]);return 0
    with tempfile.TemporaryDirectory(dir=os.environ['TMPDIR']) as directory:
      write(directory);return subprocess.run([sys.argv[1],directory,str(Path(package,'manifest.json')),package,'--speculative-only']).returncode

if __name__=='__main__':sys.exit(main())
