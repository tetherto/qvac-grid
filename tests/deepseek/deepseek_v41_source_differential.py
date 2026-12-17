#!/usr/bin/env python3
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace

def main():
    package=os.environ.get('QVAC_GRID_TEST_DEEPSEEK_PACKAGE')
    venv=os.environ.get('QVAC_GRID_TEST_UPSTREAM_VENV')
    if not package or not Path(package,'manifest.json').is_file() or not venv or not Path(venv,'bin/python').is_file(): return 77
    if 'dsv4_low_ratio_compress' in Path(package,'manifest.json').read_text():
        from deepseek_v41_fused_source_differential import main as fused_main
        return fused_main()
    if Path(sys.prefix).resolve()!=Path(venv).resolve():
        return subprocess.run([str(Path(venv,'bin/python')),*sys.argv]).returncode
    os.environ.setdefault('SGLANG_JIT_DEEPGEMM_PRECOMPILE','0')
    os.environ.setdefault('DG_JIT_CACHE_DIR',str(Path(os.environ['TMPDIR'],'deepgemm')))
    os.environ.setdefault('MAX_JOBS','16')
    import torch
    if not torch.cuda.is_available(): return 77
    from safetensors.torch import save_file
    from sglang.srt.layers.attention.dsv4.dsv41_sparse import DeepseekV41Indexer,DeepseekV41Compressor,_rope_fq4
    from sglang.srt.layers.quantization.fp8 import Fp8Config
    from sglang.kernels.ops.kvcache.dsv4_fp4_index_k_cache import store_fp4_index_k_cache
    from sglang.kernels.ops.attention.dsv4.attn import fused_store_cache
    from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
    from sglang.srt.mem_cache.deepseek_v4_compress_state import KVAndScore
    import sglang.srt.layers.attention.deepseek_v4_backend as backend
    import ast
    torch.manual_seed(416)
    config=dict(hidden_size=5120,num_attention_heads=4,head_dim=512,o_groups=2,
        hc_mult=4,moe_intermediate_size=256,num_hidden_layers=1,vocab_size=64,
        q_lora_rank=128,o_lora_rank=128,n_routed_experts=8,n_shared_experts=1,
        index_n_heads=32,index_head_dim=128,index_topk=17,compress_ratios=[1],rms_norm_eps=1e-6,
        qk_rope_head_dim=64,kv_source_layer_ids=[0],index_source_layer_ids=[0],
        candidate_source_layer_id=0,candidate_topk_blocks=3,candidate_block_size=8,
        quantization_config=dict(quant_method='fp8',fmt='e4m3',activation_scheme='dynamic',
                                weight_block_size=[32,32],scale_fmt='ue8m0'))
    quant=Fp8Config.from_config(config['quantization_config'])
    # Bind the SGLang backend's own source methods to small test pools.
    names=['_low_ratio_compress_torch','_low_ratio_pair_partners','_low_ratio_write_group','_low_ratio_compress_decode']
    tree=ast.parse(Path(backend.__file__).read_text())
    scope=dict(torch=torch,Tuple=tuple,_rope_fq4=_rope_fq4,is_sm100_or_newer=lambda:False)
    scope['KVAndScore']=KVAndScore
    methods={}
    for name in names:
      fn=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name==name);fn.decorator_list=[]
      exec(compile(ast.fix_missing_locations(ast.Module(body=[fn],type_ignores=[])),'pinned_source','exec'),scope)
      methods[name]=scope[name]
    Backend=type('Backend',(),methods)
    class State:
      ring_size=2
      def __init__(self):
        self.data=torch.empty(14,1024,device='cuda');self.data[:,:512]=0;self.data[:,512:]=-torch.inf
        self.kv_score_buffer=KVAndScore(self.data)
      def translate_from_req_position_to_state_loc(self,req,pos):return (req*2+pos%2).masked_fill(pos<0,-1)
      def get_state_by_state_loc(self,loc):return KVAndScore.from_kv_score(kv=self.data[loc,:512],score=self.data[loc,512:])
      def set_state_by_state_loc(self,loc,value):
        self.data[loc]=torch.cat([value.kv,value.score],-1);self.data[-1,:512]=0;self.data[-1,512:]=-torch.inf
    class Pool:
      def __init__(self,ratio):
        self.ratio=ratio;self.state=State()
        self.index=torch.zeros(((2048+256)//ratio+64+63)//64,64*68,device='cuda',dtype=torch.uint8)
        self.cache=torch.zeros((2048//ratio+256+256//ratio-1)//(256//ratio),KVLayout.V4.page_bytes(256//ratio),device='cuda',dtype=torch.uint8)
      def get_attention_compress_states(self,layer):return self.state
      def get_extra_key_layout(self,layer):return KVLayout.V4
      def set_index_k_fp4(self,*,layer_id,loc,cache_k):store_fp4_index_k_cache(cache_k,self.index,loc,page_size=64,rne=True)
      def set_extra_key_buffer_fused(self,*,layer_id,loc,cache_k):fused_store_cache(cache_k,self.cache,loc,page_size=256//self.ratio,type='flashmla')
    for ratio in [1,2]:
      config['compress_ratios']=[ratio]
      idx=DeepseekV41Indexer(SimpleNamespace(**config),0,512,quant,'model.layers.0.self_attn.indexer').cuda()
      idx.k_norm.bfloat16()
      comp=DeepseekV41Compressor(5120,512,ratio,1e-6).cuda().bfloat16()
      values={}
      with torch.no_grad():
        for prefix,module in [('model.layers.0.self_attn.indexer.',idx),('model.layers.0.self_attn.compressor.',comp)]:
          for n,p in module.named_parameters():
            if n.endswith('weight_scale_inv'):p.fill_(0.015625)
            elif p.dtype==torch.float8_e4m3fn:p.copy_((torch.randn(p.shape,device='cuda')*3).to(p.dtype))
            else:p.copy_(torch.randn(p.shape,device='cuda').to(p.dtype)*0.02)
            values[prefix+n]=p.cpu().contiguous()
        phase=torch.randn(2048,32,device='cuda');freqs=torch.polar(torch.ones_like(phase),phase)
        values['freqs']=torch.view_as_real(freqs).flatten(-2).cpu()
        pool=Pool(ratio);obj=Backend();obj.token_to_kv_pool=pool
        layer=SimpleNamespace(layer_id=0,compress_ratio=ratio,compressor=comp,indexer=idx,freqs_cis=freqs,rope_head_dim=64)
        for step,(requests,positions) in enumerate([([1,1,1,2,2,2],[0,1,2,0,1,2]),([1,1,2,2],[3,4,3,4]),([1,2],[5,5]),([1,2],[6,6])]):
          req=torch.tensor(requests,device='cuda',dtype=torch.int64);pos=torch.tensor(positions,device='cuda',dtype=torch.int64)
          raw=req*256+pos;out=raw//ratio if ratio==1 else (raw//2).masked_fill(pos%2==0,-1)
          core=SimpleNamespace(c1_out_loc=out,c2_out_loc=out,raw_out_loc=raw)
          obj.forward_metadata=SimpleNamespace(core_metadata=core)
          x=torch.randn(len(requests),5120,device='cuda',dtype=torch.bfloat16)
          if step<2:obj._low_ratio_compress_torch(layer,x,req,pos)
          else:obj._low_ratio_compress_decode(layer,x,req,pos)
          for name,v in dict(x=x,req=req,pos=pos,raw=raw,out=out,index=pool.index[1:17],cache=pool.cache[1:9],state=pool.state.data).items():values[f'{step}.{name}']=v.cpu().contiguous().clone()
      with tempfile.TemporaryDirectory(dir=os.environ['TMPDIR']) as d:
        save_file(values,str(Path(d)/'model.safetensors'));Path(d,'config.json').write_text(json.dumps(config))
        Path(d,'model.safetensors.index.json').write_text(json.dumps({'weight_map':{k:'model.safetensors' for k in values}}))
        subprocess.run([sys.argv[1],d,str(Path(package,'manifest.json')),package],check=True)
    return 0
if __name__=='__main__':sys.exit(main())
