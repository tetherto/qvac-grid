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
    from sglang.kernels.ops.kvcache.dsv4_fp4_index_k_cache import store_fp4_index_k_cache,gather_fp4_index_k
    from sglang.kernels.ops.attention.dsv4.attn import fused_store_cache
    from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
    from sglang.kernels.ops.attention.dsv4.dequant_k_cache import dequantize_k_cache_paged_dsv4
    from sglang.kernels.ops.attention.dsv4.c2_decode_pool import c2_decode_pool
    from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4IndexerPool
    from types import SimpleNamespace
    torch.manual_seed(4171);values={}
    def save(prefix,**items):
      for name,v in items.items():values[prefix+name]=v.cpu().contiguous().clone()
    for rows in [0,1,7,129,4097]:
      keys=torch.randn(rows,128,device='cuda',dtype=torch.bfloat16)
      loc=torch.randperm(max(rows*2,1),device='cuda',dtype=torch.int64)[:rows]+64
      cache=torch.zeros(((rows*2+128+63)//64,64*68),device='cuda',dtype=torch.uint8)
      store_fp4_index_k_cache(keys,cache,loc,page_size=64,rne=True)
      payload,scales=gather_fp4_index_k(cache,loc,page_size=64)
      obj=SimpleNamespace(use_fp4_indexer=True,index_k_with_scale_buffer=[cache],start_layer=0,page_size=64)
      dequant=DeepSeekV4IndexerPool.get_index_k_dequant(obj,0,loc)
      save(f'{rows}.',keys=keys,loc=loc,cache=cache,payload=payload,scales=scales,dequant=dequant)
      for page in [128,256]:
        kv=torch.randn(rows,512,device='cuda',dtype=torch.bfloat16)
        out=torch.zeros(((rows*2+128+page-1)//page,KVLayout.V4.page_bytes(page)),device='cuda',dtype=torch.uint8)
        fused_store_cache(kv,out,loc,page_size=page,type='flashmla')
        deq=dequantize_k_cache_paged_dsv4(out,loc,page_size=page)
        save(f'{rows}.{page}.',kv=kv,cache=out,dequant=deq)
    state=torch.empty(14,1024,device='cuda',dtype=torch.float32)
    state[:,:512]=0;state[:,512:]=-torch.inf
    save('pair.',state=state)
    req=torch.tensor([1,2,3,0],device='cuda',dtype=torch.int64)
    for t in range(6):
      pos=torch.tensor([t,t+1,t+2,0],device='cuda',dtype=torch.int64)
      raw=torch.tensor([256+t,512+t,768+t,0],device='cuda',dtype=torch.int64)
      loc=torch.where(pos%2==1,raw//2,-1)
      kv=torch.randn(4,512,device='cuda');score=torch.randn_like(kv)
      pooled,positions,locations=c2_decode_pool(kv,score,pos,raw,loc,req,state[:,:512],state[:,512:],state.shape[0]-1,ring_size=2)
      save(f'pair.{t}.',kv=kv,score=score,pos=pos,raw=raw,loc=loc,req=req,pooled=pooled,positions=positions,locations=locations,state=state)
    # Execute the SGLang backend's own method with the real CompressStatePool
    # accessor semantics; avoid constructing a complete server to test the ring.
    import ast
    import sglang.srt.layers.attention.deepseek_v4_backend as backend
    from sglang.srt.mem_cache.deepseek_v4_compress_state import KVAndScore
    tree=ast.parse(Path(backend.__file__).read_text())
    fn=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='_low_ratio_pair_partners')
    fn.decorator_list=[]
    scope=dict(torch=torch,Tuple=tuple,KVAndScore=KVAndScore)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[fn],type_ignores=[])),'pinned_pair_partners','exec'),scope)
    class State:
      ring_size=2
      def __init__(self):
        self.buffer=torch.empty(14,1024,device='cuda')
        self.buffer[:,:512]=0;self.buffer[:,512:]=-torch.inf
      def translate_from_req_position_to_state_loc(self,req,pos):
        return (req*2+pos%2).masked_fill(pos<0,-1)
      def get_state_by_state_loc(self,loc):
        return KVAndScore.from_kv_score(kv=self.buffer[loc,:512],score=self.buffer[loc,512:])
      def set_state_by_state_loc(self,loc,value):
        self.buffer[loc]=torch.cat([value.kv,value.score],-1)
        self.buffer[-1,:512]=0;self.buffer[-1,512:]=-torch.inf
    state=State();save('extend.',state=state.buffer)
    obj=SimpleNamespace(token_to_kv_pool=SimpleNamespace(get_attention_compress_states=lambda layer:state))
    for t,(requests,positions,padding) in enumerate([
      ([1]*7+[2]*5+[0]*2,list(range(7))+list(range(5))+[0]*2,[False]*12+[True]*2),
      ([1,2,3,0],[7,5,0,0],[False]*3+[True]),
      ([1]*5+[2]*3,list(range(8,13))+list(range(6,9)),[False]*8),
      ([],[],[]),
    ]):
      req=torch.tensor(requests,device='cuda',dtype=torch.int64)
      pos=torch.tensor(positions,device='cuda',dtype=torch.int64)
      pad=torch.tensor(padding,device='cuda',dtype=torch.bool)
      kv=torch.randn(len(requests),512,device='cuda');score=torch.randn_like(kv)
      pk,ps=scope['_low_ratio_pair_partners'](obj,layer_id=0,kv=kv,score=score,req=req,pos=pos,pad=pad)
      save(f'extend.{t}.',kv=kv,score=score,req=req,pos=pos,pad=pad,partner_kv=pk,partner_score=ps,state=state.buffer)
    with tempfile.TemporaryDirectory(dir=os.environ['TMPDIR']) as d:
        save_file(values,str(Path(d)/'model.safetensors'))
        Path(d,'model.safetensors.index.json').write_text(json.dumps({'weight_map':{k:'model.safetensors' for k in values}}))
        subprocess.run([sys.argv[1],d,str(Path(package,'manifest.json')),package],check=True)
    return 0
if __name__=='__main__':sys.exit(main())
