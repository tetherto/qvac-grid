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
    capture = os.environ.get("QVAC_GRID_TEST_V41_INDEX_OPERANDS")
    if capture and not all((Path(capture) / name).is_file()
                           for name in ("shape.tsv", "index_q.bin", "index_keys.bin", "index_w.bin")):
        return 77
    if Path(sys.prefix).resolve()!=Path(venv).resolve():
        return subprocess.run([str(Path(venv,'bin/python')),*sys.argv]).returncode
    os.environ.setdefault('SGLANG_JIT_DEEPGEMM_PRECOMPILE','0')
    os.environ.setdefault('DG_JIT_CACHE_DIR',str(Path(os.environ['TMPDIR'],'deepgemm')))
    os.environ.setdefault('MAX_JOBS','16')
    import torch
    if not torch.cuda.is_available(): return 77
    from safetensors.torch import save_file
    from sglang.srt.layers.attention.dsv4.dsv41_sparse import DeepseekV41Indexer, _rope_fq4
    from sglang.srt.layers.quantization.fp8 import Fp8Config
    from sglang.kernels.ops.attention.dsv4.candidate_scores import candidate_scores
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
    idx=DeepseekV41Indexer(SimpleNamespace(**config),0,512,quant,'model.layers.0.self_attn.indexer').cuda()
    idx.k_norm.bfloat16()  # checkpoint parameter dtype (standalone RMSNorm defaults to FP32)
    values={}; base='model.layers.0.self_attn.indexer.'
    with torch.no_grad():
        for n,p in idx.named_parameters():
            if n.endswith('weight_scale_inv'): p.fill_(0.015625)
            elif p.dtype==torch.float8_e4m3fn: p.copy_((torch.randn(p.shape,device='cuda')*3).to(p.dtype))
            else: p.copy_(torch.randn(p.shape,device='cuda').to(p.dtype)*0.02)
            values[base+n]=p.cpu().contiguous()
        idx.wq_b.quant_method.process_weights_after_loading(idx.wq_b)
        for rows in [1,7,32,33,129]:
            x=torch.randn(rows,5120,device='cuda',dtype=torch.bfloat16)
            latent=torch.randn(rows,512,device='cuda',dtype=torch.bfloat16)
            q_lora=torch.randn(rows,128,device='cuda',dtype=torch.bfloat16)
            phase=torch.randn(rows,32,device='cuda'); f=torch.polar(torch.ones_like(phase),phase)
            q=idx.queries(q_lora,f); k=idx.index_keys(latent,f); w=idx.head_weights(x)
            # Consumer candidate-only scoring: candidate blocks (-1 padded) over
            # a longer key range, rows seeing different causal lengths.
            lc=8*rows+37
            cand_k=torch.randn(lc,128,device='cuda',dtype=torch.bfloat16)
            cand_blocks=torch.randint(-1,(lc+7)//8,(rows,5),device='cuda',dtype=torch.int32)
            cand_lens=torch.randint(0,lc+1,(rows,),device='cuda',dtype=torch.int32)
            for name,v in dict(input=x,latent=latent,q_lora=q_lora,freqs=torch.view_as_real(f).flatten(-2),
                q=q,k=k,weights=w,weights_raw=idx.head_weights_raw(x),scores=idx.scores(q,k,w),
                compressed=_rope_fq4(latent,f,64,compressed_kv=True),cand_k=cand_k,cand_blocks=cand_blocks,
                cand_lens=cand_lens,cand_scores=candidate_scores(q,cand_k,w,cand_blocks,cand_lens,8)).items():
                values[f'{rows}.{name}']=v.cpu().contiguous()
    if capture:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "kernels"))
        from mqa_logits_fixture import captured_operands
        q, k, w = captured_operands(Path(capture))
        rows, keys = q.size(0), k.size(0)
        lens = torch.arange(keys-rows+1, keys+1, device="cuda", dtype=torch.int32)
        blocks = torch.randint(-1, (keys+7)//8, (rows, max(1, keys//16)), device="cuda", dtype=torch.int32)
        operands = dict(q=q, k=k, w=w, lens=lens, blocks=blocks, scores=idx.scores(q, k, w),
                        columns=candidate_scores(q, k, w, blocks, lens, 8))
        values.update({"capture."+name: v.cpu().contiguous() for name,v in operands.items()})
    with tempfile.TemporaryDirectory(dir=os.environ['TMPDIR']) as d:
        save_file(values,str(Path(d)/'model.safetensors'))
        Path(d,'config.json').write_text(json.dumps(config))
        Path(d,'model.safetensors.index.json').write_text(json.dumps({'weight_map':{k:'model.safetensors' for k in values}}))
        subprocess.run([sys.argv[1],d,str(Path(package,'manifest.json')),package],check=True)
    return 0
if __name__=='__main__': sys.exit(main())
