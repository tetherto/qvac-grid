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
    if Path(sys.prefix).resolve()!=Path(venv).resolve():
        return subprocess.run([str(Path(venv,'bin/python')),*sys.argv]).returncode
    os.environ.setdefault('SGLANG_JIT_DEEPGEMM_PRECOMPILE','0')
    os.environ.setdefault('DG_JIT_CACHE_DIR',str(Path(os.environ['TMPDIR'],'deepgemm')))
    os.environ.setdefault('MAX_JOBS','16')
    import torch
    if not torch.cuda.is_available(): return 77
    from safetensors.torch import save_file
    from sglang.srt.layers.quantization.fp8_utils import deepgemm_w8a8_block_fp8_linear_with_fallback
    from sglang.srt.layers.layernorm import RMSNorm
    from sglang.kernels.ops.attention.dsv4 import fused_rope_inplace
    from sglang.srt.layers.attention.dsv4.sparse_prefill_utils import SparsePrefillChunkCache
    from sglang.kernels.ops.attention.dsv4.dequant_k_cache import dequantize_k_cache_paged_dsv4
    from sglang.kernels.ops.attention.flash_mla_interface import flash_mla_sparse_fwd,flash_mla_with_kvcache,get_mla_metadata
    from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4IndexerPool
    from sglang.srt.layers.attention.dsv4.dsv41_sparse import DeepseekV41Indexer,DeepseekV41Compressor,_rope_fq4
    from sglang.srt.layers.quantization.fp8 import Fp8Config
    from sglang.kernels.ops.kvcache.dsv4_fp4_index_k_cache import store_fp4_index_k_cache
    from sglang.kernels.ops.attention.dsv4 import fused_store_cache,fused_k_norm_rope_flashmla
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
        sliding_window=128,candidate_source_layer_id=-1,candidate_topk_blocks=3,candidate_block_size=8,
        quantization_config=dict(quant_method='fp8',fmt='e4m3',activation_scheme='dynamic',
                                weight_block_size=[32,32],scale_fmt='ue8m0'))
    quant=Fp8Config.from_config(config['quantization_config'])
    # Bind SGLang's backend source methods to small test pools. On SM90+ its
    # decode dispatch takes _low_ratio_compress_fused (the compressor fixes
    # use_fused_compress at load time), the path the package serves.
    names=['_low_ratio_compress_torch','_low_ratio_pair_partners','_low_ratio_write_group','_low_ratio_compress_decode',
           '_low_ratio_compress_fused']
    tree=ast.parse(Path(backend.__file__).read_text())
    scope=dict(torch=torch,Tuple=tuple,_rope_fq4=_rope_fq4,is_sm100_or_newer=lambda:False)
    scope['KVAndScore']=KVAndScore;scope['KVLayout']=KVLayout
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
      uniform_fp8=False
      def __init__(self,ratio):
        self.ratio=ratio;self.state=State()
        self.index=torch.zeros(((2048+256)//ratio+64+63)//64,64*68,device='cuda',dtype=torch.uint8)
        self.cache=torch.zeros((2048//ratio+256+256//ratio-1)//(256//ratio),KVLayout.V4.page_bytes(256//ratio),device='cuda',dtype=torch.uint8)
      def get_attention_compress_states(self,layer):return self.state
      def get_extra_key_layout(self,layer):return KVLayout.V4
      def get_extra_key_buffer(self,layer):return self.cache
      def get_extra_key_page_size(self,layer):return 256//self.ratio
      def get_index_k_with_scale_buffer(self,layer):return self.index
      def low_ratio_index_k_is_split(self,layer):return False
      def set_index_k_fp4(self,*,layer_id,loc,cache_k):store_fp4_index_k_cache(cache_k,self.index,loc,page_size=64,rne=True)
      def set_extra_key_buffer_fused(self,*,layer_id,loc,cache_k):fused_store_cache(cache_k,self.cache,loc,page_size=256//self.ratio,type='flashmla')
    for ratio in [1,2]:
      config['compress_ratios']=[ratio]
      idx=DeepseekV41Indexer(SimpleNamespace(**config),0,512,quant,'model.layers.0.self_attn.indexer').cuda()
      idx.k_norm.bfloat16()
      comp=DeepseekV41Compressor(5120,512,ratio,1e-6).cuda().bfloat16()
      values={}
      weights={}
      base='model.layers.0.self_attn'
      for name,n,k in [('wqkv_a',640,5120),('wq_b',2048,128),('wo_b',5120,256)]:
        w=(torch.randn(n,k,device='cuda')*3).to(torch.float8_e4m3fn)
        s=torch.full((n//32,k//32),0.015625,device='cuda');weights[name]=(w,s)
        values[base+'.'+name+'.weight']=w.cpu();values[base+'.'+name+'.weight_scale_inv']=s.cpu()
      def linear(name,x):
        w,s=weights[name]
        return deepgemm_w8a8_block_fp8_linear_with_fallback(x,w,[32,32],s,act_scale_ue8m0=True)
      qnorm=RMSNorm(128,eps=1e-6).cuda().bfloat16();kvnorm=RMSNorm(512,eps=1e-6).cuda().bfloat16()
      wo_a=torch.randn(256,1024,device='cuda',dtype=torch.bfloat16)*0.01
      sink=torch.randn(4,device='cuda');psink=torch.nn.functional.pad(sink,(0,60))
      for name,v in {'q_norm.weight':qnorm.weight,'kv_norm.weight':kvnorm.weight,'wo_a.weight':wo_a,'attn_sink':sink}.items():values[base+'.'+name]=v.detach().cpu()
      with torch.no_grad():
        for prefix,module in [('model.layers.0.self_attn.indexer.',idx),('model.layers.0.self_attn.compressor.',comp)]:
          for n,p in module.named_parameters():
            if n.endswith('weight_scale_inv'):p.fill_(0.015625)
            elif p.dtype==torch.float8_e4m3fn:p.copy_((torch.randn(p.shape,device='cuda')*3).to(p.dtype))
            else:p.copy_(torch.randn(p.shape,device='cuda').to(p.dtype)*0.02)
            values[prefix+n]=p.cpu().contiguous()
            # The fused ratio-2 projection is | wkv | wgate |; also store the
            # checkpoint's split tensors, which the native parameters bind.
            if n.endswith('wkv_gate.weight'):
              stem=prefix+n[:-len('wkv_gate.weight')]
              values[stem+'wkv.weight'],values[stem+'wgate.weight']=(t.cpu().contiguous() for t in p.chunk(2))
        idx.wq_b.quant_method.process_weights_after_loading(idx.wq_b)
        phase=torch.randn(2048,32,device='cuda');freqs=torch.polar(torch.ones_like(phase),phase)
        values['freqs']=torch.view_as_real(freqs).flatten(-2).cpu()
        pool=Pool(ratio);obj=Backend();obj.token_to_kv_pool=pool
        swa=torch.zeros(3,KVLayout.V4.page_bytes(256),device='cuda',dtype=torch.uint8)
        table=torch.zeros(5,2048,device='cuda',dtype=torch.int32)
        table[1,:256]=torch.arange(256,512,device='cuda');table[2,:256]=torch.arange(512,768,device='cuda')
        mapping=torch.arange(2304,device='cuda',dtype=torch.int64)
        values['table']=table.cpu();values['mapping']=mapping.cpu()

        layer=SimpleNamespace(layer_id=0,compress_ratio=ratio,compressor=comp,indexer=idx,freqs_cis=freqs,rope_head_dim=64)
        for step,(requests,positions) in enumerate([([1,1,1,2,2,2],[0,1,2,0,1,2]),([1,1,2,2],[3,4,3,4]),([1,2],[5,5]),([1,2],[6,6])]):
          req=torch.tensor(requests,device='cuda',dtype=torch.int64);pos=torch.tensor(positions,device='cuda',dtype=torch.int64)
          raw=req*256+pos;out=raw//ratio if ratio==1 else (raw//2).masked_fill(pos%2==0,-1)
          core=SimpleNamespace(c1_out_loc=out,c2_out_loc=out,raw_out_loc=raw)
          obj.forward_metadata=SimpleNamespace(core_metadata=core)
          x=torch.randn(len(requests),5120,device='cuda',dtype=torch.bfloat16)
          if step<2:obj._low_ratio_compress_torch(layer,x,req,pos)
          else:obj._low_ratio_compress_decode(layer,x,req,pos)
          qkv=linear('wqkv_a',x);qa=qnorm(qkv[:,:128]);q=linear('wq_b',qa).view(len(positions),4,512)
          fused_rope_inplace(q[...,-64:],None,freqs,positions=pos)
          kv=kvnorm(qkv[:,128:]);fused_rope_inplace(kv[...,-64:].unsqueeze(1),None,freqs,positions=pos)
          fused_k_norm_rope_flashmla(kv=qkv[:,128:],kv_weight=kvnorm.weight,eps=1e-6,freqs_cis=freqs,positions=pos,out_loc=raw.int(),kvcache=swa,page_size=256,layout=KVLayout.V4)
          query=idx.queries(qa,freqs[pos]);hw=idx.head_weights(x)
          seq_cpu=[max(p for rr,p in zip(requests,positions) if rr==r)+1 for r in [1,2]]
          ext_cpu=[requests.count(r) for r in [1,2]]
          seq=torch.tensor(seq_cpu,device='cuda',dtype=torch.int32);ext=torch.tensor(ext_cpu,device='cuda',dtype=torch.int32)
          slots=torch.tensor([1,2],device='cuda',dtype=torch.int64)
          pages=(table[req,::256]//256).contiguous()
          selected=torch.full((len(positions),64),-1,device='cuda',dtype=torch.int32)
          raw_selected=torch.full((len(positions),17),-1,device='cuda',dtype=torch.int32)
          lens=((pos+1)//ratio).int()
          if step<2:
            row=0
            for r,(end,count) in enumerate(zip(seq_cpu,ext_cpu),1):
              lc=end//ratio;loc=table[r,torch.arange(lc,device='cuda')*ratio].long()//ratio
              if lc:
                pool_view=SimpleNamespace(use_fp4_indexer=True,index_k_with_scale_buffer=[pool.index],start_layer=0,page_size=64)
                keys=DeepSeekV4IndexerPool.get_index_k_dequant(pool_view,0,loc)
                scores=idx.scores(query[row:row+count],keys,hw[row:row+count])
                scores.masked_fill_(torch.arange(lc,device='cuda')[None]>=lens[row:row+count,None],-torch.inf)
                pick=scores.topk(min(17,lc),sorted=False).indices.sort(-1).values
                reach=pick<lens[row:row+count,None]
                selected[row:row+count,:pick.shape[1]]=torch.where(reach,loc[pick],-1).int()
                raw_selected[row:row+count,:pick.shape[1]]=torch.where(reach,pick,-1).int()
              row+=count
            meta=SparsePrefillChunkCache.build(seq,ext,ext,pos.int(),slots.int(),table,mapping,128,256,len(positions),max(seq_cpu),sum(min(n,e+127) for n,e in zip(seq_cpu,ext_cpu)),seq_lens_cpu=seq_cpu)
            gather=meta.ensure_compressed(ratio,pages,256//ratio)
            indices,lengths=meta.combine_compressed(ratio,raw_selected)
            ck=dequantize_k_cache_paged_dsv4(pool.cache,gather.flat_token_ids,page_size=256//ratio)
            sk=dequantize_k_cache_paged_dsv4(swa,meta.swa_token_ids,page_size=256)
            attention=flash_mla_sparse_fwd(torch.nn.functional.pad(q,(0,0,0,60)),torch.cat([ck,sk]),indices.unsqueeze(1),512**-0.5,512,attn_sink=psink,topk_length=lengths)[0][:,:4]
          else:
            from sglang.kernels.ops.attention.dsv4.fp4_indexer import fp4_index_logits_paged
            from sglang.kernels.ops.attention.dsv4.topk import plan_topk_v2,topk_transform_paged_v2
            from sglang.kernels.ops.attention.dsv4.fp4_indexer import finish_paged_indexer_topk
            plan=plan_topk_v2(lens)
            scores=fp4_index_logits_paged(query,hw,req,table,lens,pool.index,64,max(seq_cpu)//ratio,ratio)
            pick=torch.empty(len(positions),min(17,scores.shape[1]),device="cuda",dtype=torch.int32)
            topk_transform_paged_v2(scores,lens,None,pick,1,plan)
            finish_paged_indexer_topk(pick,scores,lens,req,table,selected,None,ratio,False)
            si=backend.BuildCausalSwaPageIndices.execute(req_to_token=table,full_to_swa_mapping=mapping,req_pool_indices_repeated=req,seq_lens_casual=seq,swa_window=128,page_index_aligned_size=64)
            values[f'{step}.swa_indices']=si.cpu().contiguous().clone()
            attention=flash_mla_with_kvcache(torch.nn.functional.pad(q,(0,0,0,60)).unsqueeze(1),swa[:,:256*584].view(3,256,1,584),None,None,512,get_mla_metadata()[0],softmax_scale=512**-0.5,is_fp8_kvcache=True,indices=si.unsqueeze(1),topk_length=seq,attn_sink=psink,extra_k_cache=pool.cache[:,:256//ratio*584].view(pool.cache.shape[0],256//ratio,1,584),extra_indices_in_kvcache=selected.unsqueeze(1),extra_topk_length=lens.clamp(1,17))[0].squeeze(1)[:,:4]
          fused_rope_inplace(attention[...,-64:],None,freqs,positions=pos,inverse=True)
          absorbed=torch.einsum('tgd,grd->tgr',attention.reshape(len(positions),2,1024),wo_a.view(2,128,1024))
          output=linear('wo_b',absorbed.flatten(1))
          for name,v in dict(seq=seq,extend=ext,slots=slots,output=output,selected=selected,raw_selected=raw_selected,x=x,req=req,pos=pos,raw=raw,out=out,index=pool.index[1:17],cache=pool.cache[1:9],state=pool.state.data).items():values[f'{step}.{name}']=v.cpu().contiguous().clone()
      with tempfile.TemporaryDirectory(dir=os.environ['TMPDIR']) as d:
        save_file(values,str(Path(d)/'model.safetensors'));Path(d,'config.json').write_text(json.dumps(config))
        Path(d,'model.safetensors.index.json').write_text(json.dumps({'weight_map':{k:'model.safetensors' for k in values}}))
        subprocess.run([sys.argv[1],d,str(Path(package,'manifest.json')),package],check=True)
    return 0
if __name__=='__main__':sys.exit(main())
