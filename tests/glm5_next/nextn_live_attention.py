"""SGLang's draft MLA/indexer/FA3 composition for the NEXTN module differential.

Uses real checkpoint shards and the original projection/indexer/attention
methods. The caller supplies decoder TP collectives (rank-local in this test).
"""
import ast
from pathlib import Path
from types import SimpleNamespace as NS

import deep_gemm
import torch
from sglang.srt.layers import linear as L
# The FA3 bindings the DSA backend calls on CUDA (the sgl-fa3 wheel by default).
from sglang.srt.layers.attention import dsa_backend as pinned_dsa_backend
from sglang.srt.layers.layernorm import RMSNorm, LayerNorm
from sglang.srt.models.deepseek_v2 import DeepseekV2AttentionMLA
from sglang.srt.models.deepseek_common.deepseek_weight_loader import DeepseekV2WeightLoaderMixin
from sglang.srt.layers.attention.dsa.dsa_indexer_kpool import IndexerKPool
from sglang.srt.layers.attention.dsa.dsa_indexer_metadata import DSAIndexerMetadata
from sglang.srt.layers.attention.dsa.dsa_topk_backend import TopkTransformMethod
from sglang.srt.layers.attention.dsa.paged_mqa_logits_backend import DSAPagedMQALogitsBackend
from sglang.srt.layers.attention.dsa import kpool_plan as kp
from sglang.srt.layers.attention.dsa.kpool_fp8_index import (
    build_pooled_page_table_64, build_kpool_topk_v2_plan,
    kpool_decode_update_and_maybe_write_cache,
)
from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
from sglang.srt.model_executor.forward_batch_info import ForwardMode


class LiveAttention:
    # Query counts, physical pages and request order are test inputs only.
    cases = [
        (False, [1, 5, 257], [1, 5, 257], False),
        (False, [4, 257], [1, 3], True),
        (False, [2049, 4097], [3, 5], True),
        (True, [1, 3, 4, 255, 256, 257, 2048, 8195], [1] * 8, True),
        (True, [4, 257], [1, 1], False),
        (False, [2049, 2049], [1, 3], False),
    ]
    speculative_cases = [
        (2, [2, 5, 256, 8195], [2]*4, False),
        (2, [3, 257, 2051], [3]*3, False),
        (2, [4, 8, 256, 8195], [4]*4, False),
        (2, [8, 13, 264, 8201], [8]*4, False),
        (3, [2, 5, 256, 8195], [2]*4, False),
        (3, [4, 8, 256, 8195], [4]*4, False),
        (3, [8, 13, 264, 8201], [8]*4, False),
    ]

    def __init__(self, cfg, read, block, tp, rank, source):
        self.c = c = cfg
        self.read, self.block = read, block
        L._resolve_linear_group = lambda *a, **kw: L._LogicalGroup(rank, tp)
        layer = self.layer = DeepseekV2AttentionMLA.__new__(DeepseekV2AttentionMLA)
        torch.nn.Module.__init__(layer)
        layer.num_local_heads = heads = c['num_attention_heads'] // tp
        layer.dcp_size = 1
        layer.q_lora_rank, layer.kv_lora_rank = qr, kr = c['q_lora_rank'], c['kv_lora_rank']
        layer.qk_nope_head_dim, layer.qk_rope_head_dim = qd, _ = c['qk_nope_head_dim'], 0
        layer.qk_head_dim, layer.v_head_dim = qd, vd = qd, c['v_head_dim']
        layer.fused_qkv_a_proj_with_mqa = L.ReplicatedLinear(c['hidden_size'], qr + kr, bias=False).cuda()
        layer.q_b_proj = L.ColumnParallelLinear(qr, c['num_attention_heads'] * qd, bias=False).cuda()
        layer.kv_b_proj = L.ColumnParallelLinear(kr, c['num_attention_heads'] * (qd + vd), bias=False).cuda()
        layer.o_proj = L.RowParallelLinear(c['num_attention_heads'] * vd, c['hidden_size'], bias=False, reduce_results=False).cuda()
        layer.q_a_layernorm = RMSNorm(qr, eps=c['rms_norm_eps']).cuda()
        layer.kv_a_layernorm = RMSNorm(kr, eps=c['rms_norm_eps']).cuda()
        prefix = block + 'self_attn.'
        layer.fused_qkv_a_proj_with_mqa.weight.copy_(torch.cat([read(prefix+'q_a_proj.weight'), read(prefix+'kv_a_proj_with_mqa.weight')]))
        for name in ('q_b_proj', 'kv_b_proj', 'o_proj'):
            linear = getattr(layer, name)
            linear.weight.weight_loader(linear.weight, read(prefix+name+'.weight'))
        for name in ('q_a_layernorm', 'kv_a_layernorm'):
            getattr(layer,name).weight.copy_(read(prefix+name+'.weight'))
        layer.has_fused_proj, layer.is_packed_weight = True, False
        layer._use_min_latency_fused_a_gemm = layer._use_min_latency_q_b_gemm = None
        layer.has_q_b_proj = True
        layer._q_b_proj_verified_shape = tuple(layer.q_b_proj.weight.shape) in {(2048,2048),(4096,2048)}
        layer.fused_a_gemm_backend = 'auto'
        layer.w_kc = layer.w_vc = None
        layer.w_scale, layer.use_deep_gemm_bmm, layer.rotary_emb = 1., False, None
        layer.current_attention_backend = 'dsa'
        layer.skip_topk = layer.is_nextn = True
        layer.next_skip_topk = None
        fake = NS(config=NS(architectures=['Glm5NextForConditionalGeneration'],num_hidden_layers=c['num_hidden_layers']),
                  quant_config=None,model=NS(decoder=NS(self_attn=layer)))
        DeepseekV2WeightLoaderMixin.post_load_weights(fake,is_nextn=True)
        ix = self.indexer = IndexerKPool.__new__(IndexerKPool)
        torch.nn.Module.__init__(ix)
        ix.n_heads, ix.head_dim, ix.rope_head_dim = c['index_n_heads'], c['index_head_dim'], 0
        ix.skip_rope, ix.softmax_scale = True, ix.head_dim ** -.5
        ix.index_kpool, ix.index_topk = c['index_kpool'], c['index_topk']
        ix.index_kpool_compress, ix.index_kpool_always_select_tail = True, True
        ix.alt_stream = ix.compress_gate_stream = None
        # Match deepseek_v2.py's real IndexerKPool constructor, including
        # UE8M0 rounding for query quantization and compressed cache writes.
        ix.block_size, ix.scale_fmt = 128, "ue8m0"
        ix.sm_count = deep_gemm.get_num_sms()
        ix.paged_mqa_logits_backend = DSAPagedMQALogitsBackend.resolve('auto')
        ix.wq_b = L.ReplicatedLinear(qr,ix.n_heads*ix.head_dim,bias=False).cuda()
        ix.wk = L.ReplicatedLinear(c['hidden_size'],ix.head_dim,bias=False).cuda()
        ix.weights_proj = L.ReplicatedLinear(c['hidden_size'],ix.n_heads,bias=False,params_dtype=torch.float32).cuda()
        ix.k_norm = LayerNorm(ix.head_dim,dtype=torch.float32).cuda()
        ix.index_kpool_compress_gate = torch.nn.Parameter(read(prefix+'indexer.index_kpool_compress_gate').cuda())
        ix.index_kpool_compress_ape = torch.nn.Parameter(read(prefix+'indexer.index_kpool_compress_ape').float().cuda())
        for name, p in ix.named_parameters():
            p.copy_(read(prefix+'indexer.'+name))
        # Original backend methods with the FA3 bindings they call, without constructing a server.
        path = source/'python/sglang/srt/layers/attention/dsa_backend.py'
        assert Path(pinned_dsa_backend.__file__).resolve() == path.resolve()
        backend = next(n for n in ast.parse(path.read_bytes()).body if isinstance(n,ast.ClassDef) and n.name=='DeepseekSparseAttnBackend')
        scope = dict(torch=torch,_is_cuda=True,flash_attn_with_kvcache=pinned_dsa_backend.flash_attn_with_kvcache,
                     flash_attn_varlen_func=pinned_dsa_backend.flash_attn_varlen_func)
        nodes = [ast.ImportFrom(module='__future__',names=[ast.alias(name='annotations')],level=0),
                 *[n for n in backend.body if isinstance(n,ast.FunctionDef) and n.name in ('_forward_fa3','_forward_standard_mha')]]
        exec(compile(ast.fix_missing_locations(ast.Module(body=nodes,type_ignores=[])),'pinned draft attention','exec'),scope)
        self.scope = scope

    def prepare(self, case, variant):
        c = self.c
        mode, lengths, qs, carry = self.cases[case]
        speculative, decode = mode in (2, 3), mode == 1
        lengths = [max(q,n-variant) for n,q in zip(lengths,qs)]
        bs, factor, dim = len(lengths), c['index_kpool'], c['index_head_dim']
        page = 64*factor
        capacity = (max(self.cases[case][1])+page-1)//page*page
        pages = bs*capacity//page+1
        logical = torch.arange(1,pages,device='cuda').flip(0).reshape(bs,-1)
        table = (logical[:,:,None]*page+torch.arange(page,device='cuda')).reshape(bs,-1).int()
        table = torch.cat([torch.zeros(1,capacity,device='cuda',dtype=torch.int32),table])
        rows = list(range(1,bs+1))
        if variant: rows.reverse()
        req = torch.tensor(rows,device='cuda',dtype=torch.int64)
        seq = torch.tensor(lengths,device='cuda',dtype=torch.int32)
        expanded = torch.cat([torch.arange(n-q+1,n+1,device='cuda',dtype=torch.int32) for n,q in zip(lengths,qs)])
        pos = expanded.long()-1
        q_to_batch = torch.repeat_interleave(torch.arange(bs,device='cuda',dtype=torch.int32),torch.tensor(qs,device='cuda'),output_size=sum(qs))
        loc = table[req[q_to_batch.long()],pos].long()
        physical = (table[req,:(capacity if decode or speculative else max(lengths)):64]//64).contiguous()
        if speculative:
            physical = physical.repeat_interleave(qs[0],dim=0)
        pooled = build_pooled_page_table_64(physical,factor).contiguous()
        pooled_lens = expanded//factor
        if mode == 2:
            seq = seq - qs[0]
        batch = NS(forward_mode={0:ForwardMode.EXTEND,1:ForwardMode.DECODE,
                   2:ForwardMode.TARGET_VERIFY,3:ForwardMode.DRAFT_EXTEND_V2}[mode],batch_size=bs,
                   seq_lens_cpu=seq.cpu().long(),extend_seq_lens_cpu=qs,
                   req_pool_indices_cpu=torch.tensor(rows),seq_lens=seq,req_pool_indices=req,positions=pos,
                   out_cache_loc=loc,attn_cp_metadata=None)
        cache = torch.zeros(pages,64*132,device='cuda',dtype=torch.uint8)
        if speculative:
            # A populated history avoids all-zero top-k ties. Those ties test
            # selection scheduling rather than speculative cache semantics.
            keys = (torch.randn(pages,64,dim,device='cuda',dtype=torch.float32)*.3).to(torch.float8_e4m3fn)
            scales = torch.rand(pages,64,device='cuda',dtype=torch.float32)*.1+.01
            cache.copy_(torch.cat([keys.view(torch.uint8).reshape(pages,-1),scales.view(torch.uint8)],dim=1))
        tail_extra = qs[0] if speculative else 4
        tail_k = torch.randn(bs+1,factor+tail_extra,dim,device='cuda')
        tail_score = torch.randn_like(tail_k)
        pool = NS(index_kpool=factor,index_kpool_compress=True,index_page_size=64,page_size=page,
                  index_head_dim=dim,tail_extra_slots=tail_extra,get_index_k_with_scale_buffer=lambda layer_id:cache,
                  get_compress_tail_buffers=lambda layer_id:(tail_k,tail_score))
        def decode_write(**kw):
            kw.pop('layer_id')
            kpool_decode_update_and_maybe_write_cache(pool,cache,tail_k,tail_score,**kw)
        pool.kpool_decode_update_index_cache=decode_write
        backend = NS(token_to_kv_pool=pool,req_to_token_pool=NS(req_to_token=table),device_sm_major=9)
        plan = None
        if not decode and not speculative:
            cpu = kp._kpool_cpu_plan(batch,factor,64)
            with forward_context(ForwardContext(attn_backend=backend)):
                plan = kp._kpool_plan_to_gpu(cpu,batch,physical,physical,expanded,req,factor,64,TopkTransformMethod.PAGED)
        token_table = table[req].repeat_interleave(qs[0],dim=0) if speculative else table[req]
        m = NS(cache_seqlens_int32=seq,real_page_table=physical,page_table_1=token_table,dsa_seqlens_expanded=expanded,
               kpool_write_plan=None,kpool_extend_plan=plan,pooled_cache_seqlens_int32=pooled_lens,
               pooled_topk_v2_plan=build_kpool_topk_v2_plan(pooled_lens) if decode else None,
               pooled_real_page_table=pooled,pooled_paged_mqa_schedule_metadata=deep_gemm.get_paged_mqa_logits_metadata(
                   pooled_lens.view(-1,1).clamp(min=1),64,self.indexer.sm_count) if decode else None,
               pooled_index_kpool=factor,cu_seqlens_q=torch.tensor([0,*torch.tensor(qs).cumsum(0).tolist()],device='cuda',dtype=torch.int32),
               topk_indices_offset=None,token_to_batch_idx=q_to_batch)
        extra = {}
        if speculative:
            from dataclasses import replace
            wp = kp._alloc_kpool_write_plan_buffers(max_bs=bs,num_draft_tokens=qs[0],
                kpool=factor,device=torch.device('cuda'),is_verify=True,is_v2=mode == 3)
            wp = replace(wp,pool_schedule_metadata=deep_gemm.get_paged_mqa_logits_metadata(
                wp.pool_seqlens_per_q.view(-1,1).clamp(min=1),64,self.indexer.sm_count),
                pool_topk_v2_plan=build_kpool_topk_v2_plan(wp.pool_seqlens_per_q))
            m.kpool_write_plan = wp
            accepted = torch.tensor([1+(i+variant)%qs[0] for i in range(bs)],device='cuda',dtype=torch.int32)
            kp.update_kpool_write_plan(m,write_start=seq-(qs[0] if mode == 3 else 0),
                req_pool_indices=req,real_page_table=physical,kpool=factor,physical_page_size=64,
                num_draft_tokens=qs[0],forward_mode=batch.forward_mode,index_page_size=64,
                effective_n_per_batch=accepted if mode == 3 else None)
            for name in ('req','write_start','tail_logical_start','write_loc','pool_seqlens_per_q','seqlens_per_q'):
                extra['plan_'+name] = getattr(wp,name)
            extra['accepted'] = accepted
            extra['expanded'] = expanded
            extra['physical'] = physical
            extra['pooled'] = pooled
            # Graph padding uses location zero. A padded query must not write
            # its request tail or a compressed pool, even with nonzero input.
            from sglang.srt.layers.attention.dsa.kpool_fp8_index import kpool_write_tail_and_maybe_compress
            key = torch.randn(sum(qs),dim,device='cuda')
            score = torch.randn_like(key)
            padded_loc = loc.clone().reshape(bs,qs[0])
            padded_loc[-1].zero_()
            before = [x.clone() for x in (cache,tail_k,tail_score)]
            kpool_write_tail_and_maybe_compress(pool,cache,key,score,tail_k,tail_score,
                self.indexer.index_kpool_compress_ape,wp.req,wp.write_start,wp.tail_logical_start,
                wp.write_loc,padded_loc.flatten(),qs[0],False,wp.effective_n_per_batch)
            extra.update(padded_key=key,padded_score=score,padded_loc=padded_loc.flatten(),
                padded_index=cache.clone(),padded_tail_k=tail_k.clone(),padded_tail_score=tail_score.clone())
            for dst,src in zip((cache,tail_k,tail_score),before): dst.copy_(src)
        ix = DSAIndexerMetadata(m,TopkTransformMethod.PAGED)
        backend.get_indexer_metadata=lambda layer_id,forward_batch:ix
        kv = torch.randn(pages*page,1,c['kv_lora_rank'],device='cuda')
        carried = None
        if carry:
            carried = torch.full((sum(qs),c['index_topk']+factor-1),-1,device='cuda',dtype=torch.int32)
            for i,n in enumerate(expanded.tolist()):
                history = torch.randperm(n//factor,device='cuda')[:c['index_topk']//factor]
                tokens = torch.cat([(history[:,None]*factor+torch.arange(factor,device='cuda')).flatten(),torch.arange(n//factor*factor,n,device='cuda')])
                carried[i,:len(tokens)] = table[req[q_to_batch[i]],tokens].int()
        self.state = (batch,backend,m,kv,cache,tail_k,tail_score,carried)
        return dict(lengths=seq,queries=torch.tensor(qs,dtype=torch.int32),rows=req,cache_loc=loc,table=table,
                    initial_kv=kv,initial_index=cache,initial_tail_k=tail_k,initial_tail_score=tail_score,
                    carry=carried if carry else torch.empty(0,dtype=torch.int32),
                    meta=torch.tensor([mode,capacity,bs*capacity,carry,not decode and not speculative and max(lengths)<=2048,
                        tail_extra],dtype=torch.int64),**extra)

    def forward(self, hidden):
        batch,backend,m,kv,cache,tail_k,tail_score,carry = self.state
        c,layer=self.c,self.layer
        dense = batch.forward_mode == ForwardMode.EXTEND and max(batch.seq_lens_cpu.tolist())<=2048
        a=layer.prepare_qkv_latent(hidden,None)
        q_lora=layer.q_a_layernorm(a[:,:c['q_lora_rank']])
        latent=layer.kv_a_layernorm(a[:,c['q_lora_rank']:])
        query=(layer.q_b_proj(q_lora)[0] if dense else layer.q_b_proj_forward(q_lora)).view(-1,layer.num_local_heads,c['qk_nope_head_dim'])
        with forward_context(ForwardContext(attn_backend=backend)):
            if dense or carry is None:
                carry=self.indexer._forward_cuda_impl(hidden,q_lora,batch.positions,batch,0,return_indices=not dense)
        kv.index_copy_(0,batch.out_cache_loc,latent.unsqueeze(1))
        if dense:
            packed=torch.cat([backend.req_to_token_pool.req_to_token[row,:n] for row,n in zip(batch.req_pool_indices,batch.seq_lens_cpu)])
            expanded=layer.kv_b_proj(kv[packed.long()].squeeze(1))[0].view(-1,layer.num_local_heads,c['qk_nope_head_dim']+c['v_head_dim'])
            metadata=NS(cu_seqlens_q=m.cu_seqlens_q,cu_seqlens_k=torch.cat([torch.zeros(1,device='cuda',dtype=torch.int32),batch.seq_lens.cumsum(0,dtype=torch.int32)]),
                        max_seq_len_q=max(batch.extend_seq_lens_cpu),max_seq_len_k=max(batch.seq_lens_cpu.tolist()))
            rad=NS(tp_q_head_num=layer.num_local_heads,tp_k_head_num=layer.num_local_heads,tp_v_head_num=layer.num_local_heads,
                   head_dim=c['qk_nope_head_dim'],v_head_dim=c['v_head_dim'],scaling=c['qk_nope_head_dim']**-.5)
            y=self.scope['_forward_standard_mha'](backend,query,expanded[...,:c['qk_nope_head_dim']],expanded[...,c['qk_nope_head_dim']:],rad,batch,metadata)
            output=layer.o_proj(y.reshape(hidden.shape[0],-1))[0]
        else:
            selected=(m.dsa_seqlens_expanded//c['index_kpool']*c['index_kpool']).clamp(max=c['index_topk'])+m.dsa_seqlens_expanded%c['index_kpool']
            cuq=torch.arange(hidden.shape[0]+1,device='cuda',dtype=torch.int32)
            cuk=torch.cat([torch.zeros(1,device='cuda',dtype=torch.int32),selected.cumsum(0,dtype=torch.int32)])
            ref=NS(dsa_index_kpool=c['index_kpool'],num_splits=0)
            def attend(q,k,v,b,**kw):
                return self.scope['_forward_fa3'](ref,q[...,:0],kv,c['kv_lora_rank'],q.contiguous(),carry,selected,cuq,cuk,1,c['qk_nope_head_dim']**-.5,0.,1).flatten(1)
            layer.attn_mqa=attend
            absorbed=torch.bmm(query.transpose(0,1),layer.w_kc).transpose(0,1)
            output=layer.forward_absorb_core(None,None,absorbed,latent.unsqueeze(1),batch,None,None,carry,None)
        return output,dict(kv=kv,index=cache,tail_k=tail_k,tail_score=tail_score,topk=carry if carry is not None else torch.empty(0,dtype=torch.int32))
