"""SGLang's RoPE builders run under torch.device(cuda), as in model loading."""
import os, sys, subprocess, tempfile, json
from pathlib import Path
venv=os.environ.get('QVAC_GRID_TEST_UPSTREAM_VENV')
if not venv or not Path(venv,'bin/python').is_file():raise SystemExit(77)
if Path(sys.prefix).resolve()!=Path(venv).resolve():
    raise SystemExit(subprocess.run([str(Path(venv,'bin/python')),*sys.argv]).returncode)
import torch
if not torch.cuda.is_available():raise SystemExit(77)
from safetensors.torch import save_file
from sglang.kernels.ops.attention.dsv4.rope import precompute_freqs_cis
from sglang.srt.layers.rotary_embedding import get_rope_wrapper
values={}
for compressed in [0,1]:
    with torch.device('cuda'):
        x=precompute_freqs_cis(dim=64,seqlen=4096,original_seq_len=4096 if compressed else 0,
            base=1000000 if compressed else 10000,factor=16,beta_fast=32,beta_slow=1)
        scaling=dict(rope_type='deepseek_yarn',original_max_position_embeddings=4096,
            factor=16,beta_fast=32,beta_slow=1,mscale=1,mscale_all_dim=1) if compressed else None
        real=get_rope_wrapper(head_size=64,rotary_dim=64,max_position=4096,
            base=1000000 if compressed else 10000,is_neox_style=False,
            rope_scaling=scaling,dtype=torch.float32,device='cuda').cos_sin_cache
    values[str(compressed)]=torch.view_as_real(x).flatten(-2).cpu().contiguous()
    values['real.'+str(compressed)]=real.cpu().contiguous()
with tempfile.TemporaryDirectory(dir=os.environ['TMPDIR']) as folder:
    save_file(values,str(Path(folder,'model.safetensors')))
    Path(folder,'model.safetensors.index.json').write_text(json.dumps({'weight_map':{k:'model.safetensors' for k in values}}))
    subprocess.run([sys.argv[1],folder],check=True)
