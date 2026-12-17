#!/usr/bin/env python3
"""Real tensor CPU checks against SGLang's methods; no post-load GPU claim."""
import ast
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import types

from deepseek_v41_cpu_differential import source, execute, selected


def main():
    root = os.environ.get('QVAC_GRID_TEST_UPSTREAM_SOURCE')
    if not root or not Path(root).is_dir():
        print('QVAC_GRID_TEST_SKIPPED: upstream source missing')
        return
    if len(sys.argv) == 4:
        venv=os.environ.get('QVAC_GRID_TEST_UPSTREAM_VENV')
        if not venv or not (Path(venv)/'bin/python').is_file():
            print('QVAC_GRID_TEST_SKIPPED: upstream virtualenv missing')
            return
        python=Path(venv)/'bin/python'
        if Path(sys.prefix).resolve() != Path(venv).resolve():
            subprocess.run([str(python),*sys.argv],check=True)
            return
    import torch
    from safetensors.torch import save_file
    ns = dict(torch=torch, _is_cpu=True, _maybe_copy_weight_view_before_h2d=lambda t: t,
              _weight_layout_method=lambda obj: object())
    model = source(root, 'srt/models/deepseek_v4.py')
    execute(selected(model, {'_dequant_fp8'}), ns)
    moe = ast.parse(source(root, 'srt/layers/moe/fused_moe_triton/layer.py'))
    cls = next(c for c in moe.body if isinstance(c, ast.ClassDef) and c.name == 'FusedMoE')
    methods = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in {'_load_w13','_load_w2'}]
    execute([ast.ClassDef(name='Expert',bases=[],keywords=[],body=methods,decorator_list=[])],ns)
    engram = ast.parse(source(root, 'srt/layers/engram.py'))
    cls = next(c for c in engram.body if isinstance(c,ast.ClassDef) and c.name=='EngramEmbedding')
    method = next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='_load_rows')
    execute([ast.ClassDef(name='Embedding',bases=[],keywords=[],body=[method],decorator_list=[])],ns)
    # The fixture uses the exact same prime layout as the separate pinned-layout
    # differential, with eight whole hash columns (also tests nonuniform rows).
    bounds=[0,11,24,41,60,83,112,143,180]
    tensors={}
    def value(shape,dtype):
        n=1
        for x in shape: n*=x
        if dtype==torch.float8_e8m0fnu:
            return ((torch.arange(n)%9)+123).to(torch.uint8).reshape(shape).view(dtype)
        return ((torch.arange(n)%31)-15).reshape(shape).to(dtype)
    for part in ['wq_a','wkv','wo_a']:
        tensors[f'layers.0.attn.{part}.weight']=value((256,256),torch.float8_e4m3fn)
        tensors[f'layers.0.attn.{part}.scale']=value((8,8),torch.float8_e8m0fnu)
    for part in ['w1','w2','w3']:
        tensors[f'layers.0.ffn.shared_experts.{part}.weight']=value((256,256),torch.float8_e4m3fn)
        tensors[f'layers.0.ffn.shared_experts.{part}.scale']=value((8,8),torch.float8_e8m0fnu)
        for e in range(2):
            shape=(256,1152) if part=='w2' else (2304,128)
            tensors[f'layers.0.ffn.experts.{e}.{part}.weight']=value(shape,torch.int8)
            tensors[f'layers.0.ffn.experts.{e}.{part}.scale']=value((shape[0],shape[1]//16),torch.float8_e8m0fnu)
    tensors['layers.0.engram.embed.weight']=value((180,32),torch.float8_e4m3fn)
    tensors['layers.0.engram.embed.scale']=value((180,1),torch.float8_e8m0fnu)
    expected={}
    gpu = len(sys.argv) == 4
    if gpu:
        from sglang.srt.layers.quantization.marlin_utils_fp4 import prepare_moe_mxfp4_layer_for_marlin
    for tp in [1,2,4,8]:
        for rank in range(tp):
            prefix=f'{tp}.{rank}.model.layers.0.'
            for suffix in ['weight','scale']:
                output_suffix='weight' if suffix=='weight' else 'weight_scale_inv'
                conv=lambda t: t.float() if suffix=='scale' else t
                expected[prefix+'self_attn.wqkv_a.'+output_suffix]=torch.cat([conv(tensors[f'layers.0.attn.{p}.{suffix}']) for p in ['wq_a','wkv']])
                # Dense reference uses the already-qualified parallel shard
                # contract. These slices additionally test model dispatch.
                expected[prefix+'mlp.shared_experts.gate_up_proj.'+output_suffix]=torch.cat([conv(tensors[f'layers.0.ffn.shared_experts.{p}.{suffix}']).chunk(tp,0)[rank] for p in ['w1','w3']])
                expected[prefix+'mlp.shared_experts.down_proj.'+output_suffix]=conv(tensors[f'layers.0.ffn.shared_experts.w2.{suffix}']).chunk(tp,1)[rank]
                dtype=torch.int8 if suffix=='weight' else torch.float8_e8m0fnu
                div=2 if suffix=='weight' else 32
                w13=torch.empty((2,4608//tp,256//div),dtype=dtype)
                w2=torch.empty((2,256,2304//tp//div),dtype=dtype)
                obj=ns['Expert']()
                obj.moe_runner_config=types.SimpleNamespace(is_gated=True)
                obj.moe_tp_size=tp; obj.moe_tp_rank=rank
                obj.use_padded_loading=False; obj.use_presharded_weights=False; obj.use_triton_kernels=False
                obj.quant_config=None
                for e in range(2):
                    for part in ['w1','w2','w3']:
                        args=dict(expert_data=(w2 if part=='w2' else w13)[e],shard_dim=1 if part=='w2' else 0,
                                  shard_id=part,loaded_weight=tensors[f'layers.0.ffn.experts.{e}.{part}.{suffix}'])
                        (obj._load_w2 if part=='w2' else obj._load_w13)(**args)
                expected[prefix+'mlp.experts.w13_'+output_suffix]=w13
                expected[prefix+'mlp.experts.w2_'+output_suffix]=w2
            expected[prefix+'self_attn.wo_a.weight']=ns['_dequant_fp8'](tensors['layers.0.attn.wo_a.weight'],tensors['layers.0.attn.wo_a.scale'])
            obj=ns['Embedding'](); obj.row_start=bounds[rank*8//tp]; obj.rows=bounds[(rank+1)*8//tp]-obj.row_start
            obj._shared=False; obj.host_table=None
            for suffix in ['weight','scale']:
                src=tensors['layers.0.engram.embed.'+suffix]
                param=types.SimpleNamespace(data=torch.empty((obj.rows,src.shape[1]),dtype=src.dtype))
                obj._load_rows(param,src)
                expected[prefix+'engram.embed.'+suffix]=param.data
            if gpu:
                layer=torch.nn.Module()
                for name in ['w13_weight','w2_weight','w13_weight_scale_inv','w2_weight_scale_inv']:
                    layer.register_parameter(name,torch.nn.Parameter(expected[prefix+'mlp.experts.'+name].cuda(),requires_grad=False))
                prepare_moe_mxfp4_layer_for_marlin(layer)
                for name,attr in [('w13','w13_weight'),('w2','w2_weight'),('s13','w13_weight_scale'),('s2','w2_weight_scale')]:
                    expected[f'{tp}.{rank}.packed.{name}']=getattr(layer,attr).detach().cpu()
    with tempfile.TemporaryDirectory(prefix='v41-tensors-') as tmp:
        for name,data in [('input',tensors),('reference',expected)]:
            path=Path(tmp)/name; path.mkdir()
            save_file({k:v.contiguous() for k,v in data.items()},str(path/'tensors.safetensors'))
            (path/'model.safetensors.index.json').write_text(json.dumps({'weight_map':{k:'tensors.safetensors' for k in data}}))
        subprocess.run([sys.argv[1],tmp,*sys.argv[2:]],check=True)
        if not gpu:
            index=Path(tmp)/'input/model.safetensors.index.json'
            original=json.loads(index.read_text())
            for missing,message in [
                ('layers.0.ffn.experts.1.w3.scale','incomplete DeepSeek expert parameter'),
                ('layers.0.attn.wq_a.scale','incomplete DeepSeek projection pair'),
                ('layers.0.engram.embed.scale','checkpoint has no parameter'),
            ]:
                changed=json.loads(json.dumps(original))
                del changed['weight_map'][missing]
                index.write_text(json.dumps(changed))
                result=subprocess.run([sys.argv[1],tmp],capture_output=True,text=True)
                assert result.returncode != 0 and message in result.stderr, result.stderr
            print('3 missing-tensor rejection checks passed')

if __name__=='__main__': main()
