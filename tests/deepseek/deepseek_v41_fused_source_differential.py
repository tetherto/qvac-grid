#!/usr/bin/env python3
"""Records SGLang's low-ratio source writes, including ring carry and
changed-input graphs, for the native test binary to compare against."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace


def main():
    package = os.environ.get('QVAC_GRID_TEST_DEEPSEEK_PACKAGE')
    venv = os.environ.get('QVAC_GRID_TEST_UPSTREAM_VENV')
    if not package or not Path(package, 'manifest.json').is_file() or not venv or not Path(venv, 'bin/python').is_file():
        return 77
    manifest = json.loads(Path(package, 'manifest.json').read_text())
    if 'dsv4_low_ratio_compress' not in json.dumps(manifest):
        return 77
    if Path(sys.prefix).resolve() != Path(venv).resolve():
        return subprocess.run([str(Path(venv, 'bin/python')), *sys.argv]).returncode
    os.environ.setdefault('SGLANG_JIT_DEEPGEMM_PRECOMPILE', '0')
    os.environ.setdefault('DG_JIT_CACHE_DIR', str(Path(os.environ['TMPDIR'], 'deepgemm')))
    os.environ.setdefault('MAX_JOBS', '16')
    import torch
    if not torch.cuda.is_available():
        return 77
    from safetensors.torch import save_file
    from sglang.srt.layers.attention.dsv4.dsv41_sparse import DeepseekV41Indexer, DeepseekV41Compressor
    from sglang.srt.layers.quantization.fp8 import Fp8Config
    from sglang.kernels.ops.attention.dsv4.low_ratio_compress import (
        c1_decode_norm_rope_store, c2_decode_norm_rope_store, c2_prefill_norm_rope_store,
    )
    from sglang.kernels.ops.attention.dsv4.fp4_indexer_rope import index_k_norm_rope_pack_store
    from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
    torch.manual_seed(419)
    config = dict(hidden_size=5120, num_attention_heads=4, head_dim=512, o_groups=2,
        hc_mult=4, moe_intermediate_size=256, num_hidden_layers=1, vocab_size=64,
        q_lora_rank=128, o_lora_rank=128, n_routed_experts=8, n_shared_experts=1,
        index_n_heads=32, index_head_dim=128, index_topk=17, compress_ratios=[1], rms_norm_eps=1e-6,
        qk_rope_head_dim=64, kv_source_layer_ids=[0], index_source_layer_ids=[0],
        candidate_source_layer_id=0, candidate_topk_blocks=3, candidate_block_size=8,
        test_draft_tokens=6,
        quantization_config=dict(quant_method='fp8', fmt='e4m3', activation_scheme='dynamic',
                                 weight_block_size=[32,32], scale_fmt='ue8m0'))
    quant = Fp8Config.from_config(config['quantization_config'])
    for ratio in [1, 2]:
        config['compress_ratios'] = [ratio]
        idx = DeepseekV41Indexer(SimpleNamespace(**config), 0, 512, quant, 'model.layers.0.self_attn.indexer').cuda()
        idx.k_norm.bfloat16()
        comp = DeepseekV41Compressor(5120, 512, ratio, 1e-6, fused_compress=True).cuda().bfloat16()
        values = {}
        def save(name, value):
            values[name] = value.detach().cpu().contiguous().clone()
        with torch.no_grad():
            for prefix, module in [('model.layers.0.self_attn.indexer.', idx), ('model.layers.0.self_attn.compressor.', comp)]:
                for name, param in module.named_parameters():
                    if name.endswith('weight_scale_inv'):
                        param.fill_(0.015625)
                    elif param.dtype == torch.float8_e4m3fn:
                        param.copy_((torch.randn(param.shape, device='cuda') * 3).to(param.dtype))
                    else:
                        param.copy_(torch.randn(param.shape, device='cuda').to(param.dtype) * 0.02)
                    if name == 'wkv_gate.weight':
                        save(prefix + 'wkv.weight', param[:512])
                        save(prefix + 'wgate.weight', param[512:])
                    else:
                        save(prefix + name, param)
            phase = torch.randn(2048, 32, device='cuda')
            freqs = torch.view_as_real(torch.polar(torch.ones_like(phase), phase)).flatten(-2)
            save('freqs', freqs)
            # Ring8 for draft6; request slots5 + one ring + reserved row, aligned2.
            state = torch.empty(50, 1024, device='cuda')
            index = torch.zeros(((2048+256)//ratio+64+63)//64, 64*68, device='cuda', dtype=torch.uint8)
            cache = torch.zeros((2048//ratio+256+256//ratio-1)//(256//ratio), KVLayout.V4.page_bytes(256//ratio), device='cuda', dtype=torch.uint8)
            cases = []
            for case, (mode, lengths, offsets) in enumerate([
                ('extend', [11,7], [0,3]), ('extend', [33,34], [15,17]),
                ('decode', [1,1,1], [3,4,0]),
                ('verify', [6,6,6], [5,8,0]), ('verify', [2,2,2], [6,9,0]),
                ('extend', [3,5,2], [13,12,0]),
            ]):
                key = str(case)
                draft = lengths[0] if mode == 'verify' else 0
                cases.append(f'{key} {mode} {draft}')
                state.normal_(); state[-1,:512] = 0; state[-1,512:] = -torch.inf
                index.zero_(); cache.zero_(); save(key+'.initial_state', state)
                for replay in [False, True]:
                    prefix = key + ('.replay.' if replay else '.')
                    requests, positions = [], []
                    for i, (count, start) in enumerate(zip(lengths, offsets)):
                        request = (2-i if replay else i+1) if i < 2 else 0
                        requests += [request] * count
                        positions += list(range(start + (2 if replay and request else 0), start + (2 if replay and request else 0) + count))
                    req = torch.tensor(requests, device='cuda', dtype=torch.int64)
                    pos = torch.tensor(positions, device='cuda', dtype=torch.int64)
                    raw = (req*256+pos).masked_fill(req==0,0)
                    out = (raw//ratio).masked_fill((pos+1)%ratio!=0,-1)
                    starts = torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()[:-1]], device='cuda', dtype=torch.int32)
                    lens = torch.tensor(lengths, device='cuda', dtype=torch.int32)
                    x = torch.randn(len(requests),5120,device='cuda',dtype=torch.bfloat16)
                    if ratio == 1:
                        latent = c1_decode_norm_rope_store(comp.wkv(x), comp.norm.weight, pos, raw, comp.norm.eps, freqs, cache, page_size=256, layout=KVLayout.V4)
                    else:
                        args = (comp.project_fused(x), state, comp.norm.weight, pos, req, raw, comp.norm.eps, freqs, cache)
                        if mode == 'extend':
                            latent = c2_prefill_norm_rope_store(*args, starts, lens, page_size=128, ring_size=8, layout=KVLayout.V4)
                        else:
                            latent = c2_decode_norm_rope_store(*args, page_size=128, ring_size=8, draft_len=draft or 1, layout=KVLayout.V4)
                    index_k_norm_rope_pack_store(idx.forward_wk(latent), idx.k_norm.weight, idx.k_norm.eps, freqs, pos, out, index, ratio=ratio)
                    for name, value in dict(x=x,req=req,pos=pos,raw=raw,out=out,start=starts,lengths=lens,index=index[1:],cache=cache[1:],state=state).items():
                        save(prefix+name,value)
        with tempfile.TemporaryDirectory(dir=os.environ['TMPDIR']) as directory:
            path = Path(directory)
            save_file(values,str(path/'model.safetensors'))
            (path/'config.json').write_text(json.dumps(config))
            (path/'cases.txt').write_text('\n'.join(cases))
            (path/'model.safetensors.index.json').write_text(json.dumps({'weight_map':{k:'model.safetensors' for k in values}}))
            subprocess.run([sys.argv[1], directory, str(Path(package,'manifest.json')), package], check=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
