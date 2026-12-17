#!/usr/bin/env python3
"""Frozen full KDA layer using SGLang's constructor/projection methods.

Distributed placement is replaced by a _LogicalGroup, as in the loader
differential weights_differential.py. Every projection and forward kernel
comes from the checkout.
"""
import ast
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Optional

import torch
from safetensors.torch import save_file
from sglang.srt.layers import linear as L
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.srt.model_loader import weight_utils as W
from sglang.kernels.ops.attention.fla.fused_norm_gate import FusedRMSNormGated
sys.path.append(str(Path(__file__).resolve().parents[2] / "tools"))
from sglang_commit import SGLANG_COMMIT  # noqa: E402

source=Path(os.environ["QVAC_GRID_TEST_UPSTREAM_SOURCE"])
pin=SGLANG_COMMIT
assert subprocess.check_output(["git","-C",str(source),"rev-parse","HEAD"],text=True).strip()==pin
raw=subprocess.check_output(["git","-C",str(source),"show",f"{pin}:python/sglang/srt/models/glm5_next.py"],text=True)
cls=next(n for n in ast.parse(raw).body if isinstance(n,ast.ClassDef) and n.name=="Glm5NextLinearAttention")
class Radix(torch.nn.Module):
    def __init__(self,**kw):
        super().__init__()
        for k,v in kw.items(): setattr(self,k,v)
class Unquantized:
    def get_name(self): return "fixture_unquantized"
    def get_quant_method(self,*a,**kw): return UnquantizedLinearMethod()

out=Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=True)
cpu="--cpu" in sys.argv[2:]
flashinfer="--flashinfer" in sys.argv[2:]
world=int(sys.argv[sys.argv.index("--tp-size")+1]) if "--tp-size" in sys.argv else 4
assert world>0
assert not (cpu and flashinfer)
verify="--verify" in sys.argv[2:]
assert not (cpu and verify)
if not cpu:
    from sglang.kernels.ops.mamba.causal_conv1d_triton import causal_conv1d_fn
    from sglang.srt.layers.attention.linear.kda_backend import KDAKernelDispatcher
    from sglang.srt.layers.attention.linear.utils import LinearAttnKernelBackend as Backend
    dispatcher=KDAKernelDispatcher(Backend("triton"), Backend("flashinfer" if flashinfer else "triton"), Backend("triton"))
    if flashinfer:
        from flashinfer.kda import RecurrentKDAPrefillWrapper
        from sglang.srt.layers.attention.linear.kda_prefill_graph import KDAPrefillGraphMetadata, kda_extend_in_graph
torch.set_default_dtype(torch.float32 if cpu else torch.bfloat16)
torch.set_default_device("cpu" if cpu else "cuda")
env=dict(torch=torch,nn=torch.nn,Optional=Optional,QuantizationConfig=object,
    Glm5NextTextConfig=object,ForwardBatch=object,FusedRMSNormGated=FusedRMSNormGated,
    RadixLinearAttention=Radix,divide=lambda a,b:a//b,
    get_lora=lambda:SimpleNamespace(enable_lora=False,lora_paths=None),
    set_weight_attrs=lambda p,attrs:[setattr(p,k,v) for k,v in attrs.items()],
    sharded_weight_loader=W.sharded_weight_loader,
    linear_attn_tp_size=lambda:world,linear_attn_parallel_group=lambda:"tp")
for name in ("MergedColumnParallelRepeatedLinear","ColumnParallelBatchedLinear","QKVParallelLinear",
             "ReplicatedLinear","ColumnParallelLinear","MergedColumnParallelLinear","RowParallelLinear"):
    env[name]=getattr(L,name)
exec(compile(ast.Module(body=[cls],type_ignores=[]),"pinned Glm5NextLinearAttention","exec"),env)
config=dict(architectures=["Glm5NextForConditionalGeneration"],model_type="glm5_next",
    text_config=dict(hidden_size=128,num_hidden_layers=4,num_attention_heads=16,
        linear_num_heads=16,linear_head_dim=64,linear_conv_kernel_dim=4,
        linear_attn_config=dict(num_heads=16,head_dim=64,short_conv_kernel_size=4,
            gate_lower_bound=-5.0,kda_layers=[0,1,2]),rms_norm_eps=1e-5))
model=Path(sys.argv[sys.argv.index("--model")+1]) if "--model" in sys.argv else None
layer_id=0
if model:
    from safetensors import safe_open
    from sglang.srt.configs.glm5_next import Glm5NextConfig
    config=json.loads((model/"config.json").read_text())
    resolved=Glm5NextConfig(**config).text_config
    layer_id=int(resolved.linear_attn_config["kda_layers"][0])
    index_map=json.loads((model/"model.safetensors.index.json").read_text())["weight_map"]
    def checkpoint(name):
        name=f"model.language_model.layers.{layer_id}.self_attn."+name
        with safe_open(model/index_map[name],framework="pt",device="cpu") as f:
            return f.get_tensor(name)
else:
    resolved=SimpleNamespace(**config["text_config"])
assert resolved.linear_attn_config["num_heads"]%world==0
H=resolved.linear_attn_config["num_heads"]//world
D=resolved.linear_attn_config["head_dim"]
C=resolved.linear_attn_config["short_conv_kernel_size"]
hidden_size=resolved.hidden_size
data={}; cases=[]
for rank in range(world):
    L._resolve_linear_group=lambda *a,**kw:L._LogicalGroup(rank,world)
    for fused in ((True,) if model else (True,False)):
        torch.manual_seed(rank+100)
        layer=env["Glm5NextLinearAttention"](layer_id,hidden_size,resolved,
            quant_config=None if fused else Unquantized(),rms_norm_eps=resolved.rms_norm_eps,prefix=f"model.layers.{layer_id}.self_attn")
        layer=layer.to("cpu" if cpu else "cuda")
        with torch.no_grad():
            for name,param in layer.named_parameters():
                param.copy_(torch.randn_like(param)*0.05+(1 if name=="o_norm.weight" else 0))
        if model:
            with torch.no_grad():
                for shard,name in enumerate(("q_proj","k_proj","v_proj","b_proj","f_a_proj","g_a_proj")):
                    layer.fused_qkvbfg_a_proj.weight.weight_loader(layer.fused_qkvbfg_a_proj.weight,checkpoint(name+".weight"),shard)
                for shard,name in enumerate(("f_b_proj","g_b_proj")):
                    layer.fused_fg_b_proj.weight.weight_loader(layer.fused_fg_b_proj.weight,checkpoint(name+".weight"),shard)
                for shard,name in enumerate(("q_conv1d","k_conv1d","v_conv1d")):
                    layer.qkv_conv1d.weight.weight_loader(layer.qkv_conv1d.weight,checkpoint(name+".weight"),shard)
                layer.A_log.weight_loader(layer.A_log,checkpoint("A_log").reshape(1,1,-1,1))
                layer.dt_bias.weight_loader(layer.dt_bias,checkpoint("dt_bias"))
                layer.o_norm.weight.copy_(checkpoint("o_norm.weight"))
                layer.o_proj.weight.weight_loader(layer.o_proj.weight,checkpoint("o_proj.weight"))
        layer.attn.conv_weights=layer.qkv_conv1d.weight.squeeze(1)
        layer.attn.A_log=layer.A_log;layer.attn.dt_bias=layer.dt_bias
        layer.attn.q_dim=layer.attn.k_dim=layer.attn.v_dim=H*D
        if verify:
            from kda_verify_layer_fixture import record
            record(layer, resolved, rank, layer_id, data, cases)
            continue
        for length in (1,65,129):
            index=len(cases); prefix=f"case{index}."
            hidden=torch.randn(length,hidden_size)
            method=layer.forward_qkvbfg_fused if fused else layer.forward_qkvbfg
            qkv,b,a,g=method(hidden,None)
            if cpu:
                values=dict(hidden=hidden,qkv=qkv,beta=b,forget_gate=a,output_gate=g)
                values.update({"param."+n:p for n,p in layer.named_parameters()})
                data.update({prefix+n:t.detach().contiguous().cpu().clone() for n,t in values.items()})
                cases.append(dict(rank=rank,tp_size=world,fused=fused,length=length))
                print(index,rank,fused,length,"CPU",flush=True)
                continue
            conv=torch.randn(6,C-1,3*H*D)*0.1
            state=torch.zeros(6,H,D,D,dtype=torch.float32)
            indices=torch.tensor([1],dtype=torch.int32)
            cu=torch.tensor([0,length],dtype=torch.int32)
            conv_after=conv.clone()
            convolved=causal_conv1d_fn(qkv.T,layer.attn.conv_weights,None,activation="silu",
                conv_states=conv_after.transpose(-1,-2),has_initial_state=torch.tensor([False]),
                cache_indices=indices,query_start_loc=cu,seq_lens_cpu=[length]).T
            q,k,v=convolved.chunk(3,dim=-1)
            core=dispatcher.extend(q.reshape(1,length,H,D),k.reshape(1,length,H,D),
                v.reshape(1,length,H,D).clone(),a.reshape(1,length,H,D),b.unsqueeze(0),
                ssm_states=state,cache_indices=indices,query_start_loc=cu,A_log=layer.A_log,
                dt_bias=layer.dt_bias,lower_bound=resolved.linear_attn_config.get("gate_lower_bound"),beta_is_raw=True)
            norm=layer.o_norm(core.clone(),g.reshape(length,H,D))
            from sglang.srt.runtime_context import get_parallel
            with get_parallel().override(tp_group=None):
                output=layer.o_proj(norm.squeeze(0).flatten(-2))[0]
            values=dict(hidden=hidden,qkv=qkv,beta=b,forget_gate=a,output_gate=g,
                conv=conv,conv_after=conv_after,state=state,core=core,norm=norm,output=output)
            if flashinfer:
                meta=KDAPrefillGraphMetadata.allocate(num_tokens=length,max_seqs_cap=128,track=False,
                    cache_index_dtype=torch.int32,device="cuda",flashinfer_wrapper_cls=RecurrentKDAPrefillWrapper)
                meta.fill(extend_seq_lens=[length],cache_indices=indices,
                    extend_prefix_lens=torch.tensor([0],device="cuda"),track_rows=None)
                graph_conv,graph_state=conv.clone(),torch.zeros_like(state)
                graph_core=kda_extend_in_graph(layer=layer.attn,meta=meta,conv_pool=graph_conv,
                    ssm_states=graph_state,kernel_dispatcher=dispatcher,mixed_qkv=qkv,a=a.unsqueeze(0),b=b.unsqueeze(0))
                graph_norm=layer.o_norm(graph_core.clone(),g.reshape(length,H,D))
                with get_parallel().override(tp_group=None):
                    graph_output=layer.o_proj(graph_norm.squeeze(0).flatten(-2))[0]
                values.update(graph_output=graph_output,graph_state=graph_state,graph_conv=graph_conv)
            values.update({"param."+n:p for n,p in layer.named_parameters()})
            data.update({prefix+n:t.detach().contiguous().cpu().clone() for n,t in values.items()})
            from sglang.kernels.ops.attention.fla import kda,chunk_intra
            tuning=[]
            for name,kernel in dict(kda_gate_chunk_cumsum_vector_kernel=kda.kda_gate_chunk_cumsum_vector_kernel,
                chunk_kda_fwd_kernel_inter_solve_fused=chunk_intra.chunk_kda_fwd_kernel_inter_solve_fused,
                chunk_gla_fwd_kernel_o=kda.chunk_gla_fwd_kernel_o).items():
                while not hasattr(kernel,"cache") and hasattr(kernel,"fn"):kernel=kernel.fn
                for key,cfg in kernel.cache.items():
                    numeric=[]
                    for item in key:
                        if not isinstance(item,(int,bool)):break
                        numeric.append(int(item))
                    tuning.append(dict(kernel=name,key=numeric,config=dict(cfg.kwargs,num_warps=cfg.num_warps,num_stages=cfg.num_stages)))
            cases.append(dict(rank=rank,tp_size=world,fused=fused,length=length,tuning=tuning,layer_id=layer_id,real_checkpoint=bool(model),prefill_backend="flashinfer" if flashinfer else "triton"))
            print(index,rank,fused,length,flush=True)
save_file(data,str(out/"fixture.safetensors"))
(out/"cases.json").write_text(json.dumps(cases,indent=2)+"\n")
(out/"config.json").write_text(json.dumps(config,indent=2)+"\n")
import hashlib
(out/"identity.json").write_text(json.dumps(dict(upstream=pin,model=str(model) if model else None,
    layer_id=layer_id,cases=len(cases),verify=verify,bf16_gemm_backend="torch",prefill_backend="flashinfer" if flashinfer else "triton",
    source_sha256={name:hashlib.sha256(subprocess.check_output(["git","-C",str(source),"show",f"{pin}:{name}"])).hexdigest()
        for name in ("python/sglang/srt/models/glm5_next.py", "python/sglang/srt/layers/attention/linear/kda_backend.py",
            "python/sglang/srt/layers/attention/linear/kernels/kda_flashinfer_prefill.py",
            "python/sglang/srt/layers/attention/linear/kda_prefill_graph.py",
            "python/sglang/srt/layers/attention/linear/utils.py")},fixture_sha256=hashlib.sha256((out/"fixture.safetensors").read_bytes()).hexdigest()),indent=2)+"\n")
print("recorded",len(cases),"full layers",flush=True)
