#!/usr/bin/env python3
"""SGLang reference for the DeepSeek V4.1 DSpark draft stages' HC mix.

Runs, with the original checkpoint's MTP stage parameters, the real
DeepseekV4DecoderLayerBase.refresh_mhc_norm_weight_cache (which
DSparkV4StageMixin's post_load_weights calls for every stage) and
deepseek_v4_mhc.mix_stats on each stage's attention and FFN
hyper-connection, at row counts on both sides of the compensated projection's
32-row threshold, each with two deterministic changed inputs. One GPU; no
model, no native implementation as the oracle.

  <venv>/bin/python tools/upstream_reference/v41_draft_hc_fixture.py \\
      <V4.1 checkpoint> <output directory> [--device N]

Writes model.safetensors (+ index), metadata.json and receipt.json for
tests/deepseek/deepseek_v41_draft_hc_differential.py
(QVAC_GRID_TEST_V41_DRAFT_HC_FIXTURE).
"""
import argparse
import hashlib
import json
import subprocess
import types
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

import sglang
from sglang.srt.configs.deepseek_v41 import DeepseekV41Config
from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.models import deepseek_v4_mhc as mhc
from sglang.srt.models.deepseek_v4 import DeepseekV4DecoderLayerBase
import sys
sys.path.append(str(Path(__file__).resolve().parents[2] / "tools"))
from sglang_commit import SGLANG_COMMIT  # noqa: E402

PIN = SGLANG_COMMIT
ROWS = (5, 31, 32, 40, 48, 65)
ITERATIONS = 2


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('checkpoint', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--device', type=int, default=0)
    a = p.parse_args()
    source = Path(sglang.__file__).resolve().parents[2]
    revision = subprocess.check_output(['git', '-C', str(source), 'rev-parse', 'HEAD'], text=True).strip()
    assert revision == PIN, revision
    torch.cuda.set_device(a.device)
    dev = torch.device('cuda', a.device)
    config = DeepseekV41Config(**json.loads((a.checkpoint / 'config.json').read_text()))
    assert config.model_type == 'deepseek_v41' and config.hc_pre_from_prev_sublayer
    index = json.loads((a.checkpoint / 'model.safetensors.index.json').read_text())['weight_map']

    def load(name):
        with safe_open(a.checkpoint / index[name], framework='pt', device='cpu') as f:
            return f.get_tensor(name)

    hc_cfg = mhc.HcConfig(mult=config.hc_mult, sinkhorn_iters=config.hc_sinkhorn_iters,
                          eps=config.hc_eps, rms_eps=config.rms_norm_eps, hidden=config.hidden_size,
                          pre_from_prev=config.hc_pre_from_prev_sublayer, cp_prefill=False)
    tensors, cases, sources = {}, [], {}
    gen = torch.Generator(device=dev).manual_seed(4101)
    with torch.inference_mode():
        for stage in range(config.num_nextn_predict_layers):
            names = {f'{kind}.{part}': f'mtp.{stage}.hc_{kind}_{part}'
                     for kind in ('attn', 'ffn') for part in ('fn', 'scale', 'base')}
            names.update({'attn.norm': f'mtp.{stage}.attn_norm.weight',
                          'ffn.norm': f'mtp.{stage}.ffn_norm.weight'})
            raw = {key: load(name) for key, name in names.items()}
            # The stage decoder layer's attributes that the refresh reads, as
            # loaded (the parameters keep the checkpoint's dtypes).
            layer = types.SimpleNamespace(config=config, hc_cfg=hc_cfg,
                                          hc_pre_from_prev_sublayer=config.hc_pre_from_prev_sublayer)
            for kind, norm_name in (('attn', 'input_layernorm'), ('ffn', 'post_attention_layernorm')):
                for part in ('fn', 'scale', 'base'):
                    setattr(layer, f'hc_{kind}_{part}', torch.nn.Parameter(
                        raw[f'{kind}.{part}'].to(dev), requires_grad=False))
                norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps).to(dev)
                norm.weight.data = raw[f'{kind}.norm'].to(dev)
                setattr(layer, norm_name, norm)
            layer._init_hyper_connections = types.MethodType(
                DeepseekV4DecoderLayerBase._init_hyper_connections, layer)
            DeepseekV4DecoderLayerBase.refresh_mhc_norm_weight_cache(layer)
            for kind in ('attn', 'ffn'):
                hc = getattr(layer, f'{kind}_hc')
                assert hc.bf16_parts is not None and len(hc.bf16_parts) == 3, (stage, kind)
                group = f'mtp{stage}.{kind}'
                for part in ('fn', 'scale', 'base', 'norm'):
                    tensors[f'{group}.{part}'] = raw[f'{kind}.{part}']
                    sources[f'{group}.{part}'] = names[f'{kind}.{part}']
                for rows in ROWS:
                    for iteration in range(ITERATIONS):
                        x = torch.randn((rows, hc_cfg.mult, hc_cfg.hidden), generator=gen,
                                        device=dev).to(torch.bfloat16)
                        pre, post, comb = mhc.mix_stats(hc, x)
                        key = f'{group}.{rows}.{iteration}.'
                        tensors.update({key + 'x': x, key + 'pre': pre, key + 'post': post,
                                        key + 'comb': comb})
                    cases.append(dict(group=group, rows=rows))
    a.output.mkdir(parents=True, exist_ok=True)
    fixture = a.output / 'model.safetensors'
    save_file({k: v.detach().contiguous().cpu() for k, v in tensors.items()}, str(fixture),
              metadata={'upstream_revision': PIN})
    (a.output / 'model.safetensors.index.json').write_text(json.dumps(
        {'weight_map': {name: 'model.safetensors' for name in tensors}}))
    (a.output / 'metadata.json').write_text(json.dumps(dict(
        hc_mult=hc_cfg.mult, hidden_size=hc_cfg.hidden, rms_norm_eps=hc_cfg.rms_eps,
        hc_eps=hc_cfg.eps, sinkhorn_iters=hc_cfg.sinkhorn_iters, cases=cases,
        checkpoint_tensors=sources), indent=2) + '\n')
    (a.output / 'receipt.json').write_text(json.dumps(dict(
        passed=True, pin=PIN, cases=len(cases),
        outputs=3 * ITERATIONS * len(cases),
        fixture_sha256=hashlib.sha256(fixture.read_bytes()).hexdigest()), indent=2) + '\n')
    print(f'wrote {len(cases)} cases, {3 * ITERATIONS * len(cases)} outputs')


if __name__ == '__main__':
    main()
