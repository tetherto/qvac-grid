#!/usr/bin/env python3
"""New MTP-only projections, from original weights and verified pinned operators."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import hashlib
sys.path.append(str(Path(__file__).resolve().parents[2] / "tools"))
from sglang_commit import SGLANG_COMMIT  # noqa: E402


def main():
    checkpoint=os.environ.get('QVAC_GRID_TEST_DEEPSEEK_V41_CHECKPOINT')
    package=os.environ.get('QVAC_GRID_TEST_DEEPSEEK_V41_PACKAGE')
    upstream=os.environ.get('QVAC_GRID_TEST_UPSTREAM_SOURCE')
    venv=os.environ.get('QVAC_GRID_TEST_UPSTREAM_VENV')
    if not all([checkpoint,package,upstream,venv]):return 77
    if not Path(checkpoint,'config.json').is_file():return 77
    if Path(sys.prefix).resolve()!=Path(venv).resolve():
        return subprocess.run([str(Path(venv,'bin/python')),*sys.argv]).returncode
    os.environ.setdefault("SGLANG_JIT_DEEPGEMM_PRECOMPILE","0")
    os.environ.setdefault("MAX_JOBS","8")
    import torch
    if not torch.cuda.is_available():return 77
    from safetensors import safe_open
    from safetensors.torch import save_file
    from sglang.srt.layers.quantization.fp8_utils import deepgemm_w8a8_block_fp8_linear_with_fallback
    from sglang.srt.layers.layernorm import RMSNorm
    from sglang.kernels.ops.attention.dsv4 import fused_rope_inplace
    pin=SGLANG_COMMIT
    verified={}
    for rel in ['srt/models/deepseek_v4_dspark.py','srt/layers/quantization/fp8_utils.py','srt/layers/layernorm.py']:
        path=Path(upstream,'python/sglang',rel)
        expected=subprocess.check_output(['git','-C',upstream,'show',f'{pin}:python/sglang/{rel}'])
        assert path.read_bytes()==expected,rel
        verified[rel]=hashlib.sha256(expected).hexdigest()
    c=json.loads(Path(checkpoint,'config.json').read_text());c={**c,**c.get('text_config',{})};tp=8;c['replay_tp']=tp
    index=json.loads(Path(checkpoint,'model.safetensors.index.json').read_text())['weight_map']
    def weight(name):
        with safe_open(str(Path(checkpoint,index[name])),framework='pt') as f:return f.get_tensor(name)
    def linear(x,w,s):
        return deepgemm_w8a8_block_fp8_linear_with_fallback(x,w,[32,32],s,act_scale_ue8m0=True)
    def norm(x,w):
        n=RMSNorm(w.numel(),eps=c['rms_norm_eps']).cuda().bfloat16();n.weight.data.copy_(w);return n(x)
    values={};h=c['hidden_size'];heads=c['num_attention_heads']//tp;groups=c['o_groups']//tp;d=c['head_dim'];r=c['o_lora_rank']
    torch.manual_seed(41073)
    angles=torch.arange(512,device='cuda')[:,None]*torch.linspace(.0001,.5,c['qk_rope_head_dim']//2,device='cuda')[None,:]
    freqs=torch.polar(torch.ones_like(angles),angles);values['freqs']=torch.view_as_real(freqs).flatten(-2).cpu()
    def save(key,x):values[key]=x.detach().cpu().contiguous().clone()
    with torch.inference_mode():
      mainw=weight('mtp.0.main_proj.weight').cuda();mains=weight('mtp.0.main_proj.scale').float().cuda();mainnorm=weight('mtp.0.main_norm.weight').cuda()
      save('model.layers.0.main_proj.weight',mainw);save('model.layers.0.main_proj.weight_scale_inv',mains);save('model.layers.0.main_norm.weight',mainnorm)
      contexts={}
      for m in [5,6,18]:
        x=torch.randn(m,h*3,device='cuda',dtype=torch.bfloat16);out=norm(linear(x,mainw,mains),mainnorm);contexts[m]=out
        save(f'main.{m}.input',x);save(f'main.{m}.output',out)
      for stage in range(3):
        src=f'mtp.{stage}.attn';dst=f'model.layers.{stage}.self_attn';weights={}
        for name,axis in [('wq_a',None),('wkv',None),('wq_b',0),('wo_b',1)]:
          w=weight(src+'.'+name+'.weight');s=weight(src+'.'+name+'.scale').float()
          if axis is not None:w=w.narrow(axis,0,w.shape[axis]//tp);s=s.narrow(axis,0,s.shape[axis]//tp)
          weights[name]=(w.cuda().contiguous(),s.cuda().contiguous());save(dst+'.'+name+'.weight',w);save(dst+'.'+name+'.weight_scale_inv',s)
        qnorm=weight(src+'.q_norm.weight').cuda();kvnorm=weight(src+'.kv_norm.weight').cuda()
        woa=weight(src+'.wo_a.weight');woas=weight(src+'.wo_a.scale').float()
        woa=woa.narrow(0,0,woa.shape[0]//tp).float();woas=woas.narrow(0,0,woas.shape[0]//tp)
        woa=(woa*woas.repeat_interleave(32,0).repeat_interleave(32,1)).bfloat16().cuda()
        save(dst+'.wo_a.weight',woa);save(dst+'.q_norm.weight',qnorm);save(dst+'.kv_norm.weight',kvnorm);save(dst+'.attn_sink',weight(src+'.attn_sink'))
        for m in [5,6,18]:
          key=f'stage.{stage}.{m}.';x=torch.randn(m,h,device='cuda',dtype=torch.bfloat16);pos=torch.arange(m,device='cuda')*3+17
          ql=norm(linear(x,*weights['wq_a']),qnorm);q=linear(ql,*weights['wq_b']).view(m,heads,d);fused_rope_inplace(q[...,-c['qk_rope_head_dim']:],None,freqs,positions=pos)
          kv=linear(x,*weights['wkv']);attn=torch.randn(m,heads,d,device='cuda',dtype=torch.bfloat16);o=attn.clone();fused_rope_inplace(o[...,-c['qk_rope_head_dim']:],None,freqs,positions=pos,inverse=True)
          absorbed=torch.einsum('tgd,grd->tgr',o.view(m,groups,heads*d//groups),woa.view(groups,r,heads*d//groups));out=linear(absorbed.flatten(1),*weights['wo_b'])
          for name,t in dict(input=x,positions=pos,q_lora=ql,q=q,kv_raw=kv,context=contexts[m],context_kv=linear(contexts[m],*weights['wkv']),attention=attn,output=out).items():save(key+name,t)
    capture=sys.argv[2:] and sys.argv[2]=='--capture-only'
    def write(directory):
        p=Path(directory);p.mkdir(parents=True,exist_ok=True);save_file(values,str(p/'model.safetensors'));(p/'model.safetensors.index.json').write_text(json.dumps({'weight_map':{k:'model.safetensors' for k in values}}));(p/'config.json').write_text(json.dumps(c));(p/'reference.json').write_text(json.dumps(dict(pin=pin,source_hashes=verified,checkpoint=checkpoint,device=torch.cuda.get_device_name(),outputs=48)))
    if capture:write(sys.argv[3]);return 0
    with tempfile.TemporaryDirectory(dir=os.environ['TMPDIR']) as directory:
        write(directory);return subprocess.run([sys.argv[1],directory,str(Path(package,'manifest.json')),package]).returncode

if __name__=='__main__':sys.exit(main())
