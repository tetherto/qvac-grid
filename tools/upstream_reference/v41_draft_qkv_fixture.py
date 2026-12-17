#!/usr/bin/env python3
"""SGLang reference for the DeepSeek V4.1 DSpark draft attention's
independent Q and KV projections.

Builds the real DSparkAttention for DSpark stage 0 as one rank (rank 0) of
an attention-TP8 group, with the checkpoint's FP8 block-quantized mtp.0
projections loaded through its own weight loaders (DSpark's name mapping:
attn. -> self_attn., .scale -> .weight_scale_inv) and processed by its
quantization methods. For each row count it records, with deterministic
inputs and positions, the Q LoRA activation (q_norm(wq_a(x)), as
DSparkAttention._compute_q forms it), the query after wq_b and the in-place
RoPE (_compute_q), and the raw KV projection (kv_proj_only) that the draft
stores into the SWA cache. Rows on both sides of the SM90 multi-stream row
limit; four changed inputs per row count. One GPU; no native implementation
is used as the oracle.

  <venv>/bin/python tools/upstream_reference/v41_draft_qkv_fixture.py \\
      <V4.1 checkpoint> <output directory> [--device N]

Writes model.safetensors (+ index), config.json (the checkpoint's flattened
text config, as DeepseekV41Config normalizes it, plus replay_tp) and cases.json for
tests/deepseek/deepseek_v41_draft_attention_stream_differential.py
(QVAC_GRID_TEST_V41_DRAFT_QKV_FIXTURE).
"""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

import sglang
from sglang.srt.configs.deepseek_v41 import DeepseekV41Config, normalize_deepseek_v41_config
from sglang.srt.layers.quantization.fp8 import Fp8Config
from sglang.srt.model_loader.utils import set_default_torch_dtype
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.models.deepseek_v4_dspark import DSparkAttention
from sglang.srt.runtime_context import get_parallel, publish
from sglang.srt.server_args import prepare_server_args
import sys
sys.path.append(str(Path(__file__).resolve().parents[2] / "tools"))
from sglang_commit import SGLANG_COMMIT  # noqa: E402

PIN = SGLANG_COMMIT
TP = 8                                # the checkpoint's attention TP; rank 0's slices
ROWS = (1, 6, 12, 48, 64, 65)         # SM90's DSparkAttention multi-stream limit is 64 rows
ITERATIONS = 4
POSITIONS = 4096                      # recorded RoPE rows; positions are drawn below this
PROJECTIONS = ('wq_a', 'wkv', 'wq_b')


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
    raw_config = json.loads((a.checkpoint / 'config.json').read_text())
    config = DeepseekV41Config(**raw_config)
    assert config.model_type == 'deepseek_v41' and not config.q_head_norm
    # The model dtype the reference ModelConfig resolves for --dtype auto.
    assert raw_config.get('dtype', raw_config.get('torch_dtype')) == 'bfloat16'
    quant_config = Fp8Config.from_config(raw_config['quantization_config'])
    index = json.loads((a.checkpoint / 'model.safetensors.index.json').read_text())['weight_map']

    def load(name):
        with safe_open(a.checkpoint / index[name], framework='pt', device='cpu') as f:
            return f.get_tensor(name)

    args = prepare_server_args(['--model-path', str(a.checkpoint), '--tp-size', str(TP),
                                '--trust-remote-code'])
    args.resolve_once()
    publish(args, role='scheduler')
    tensors, recorded = {}, {}
    gen = torch.Generator(device=dev).manual_seed(4102)
    with get_parallel().override(tp_rank=0, attn_tp_rank=0, attn_dp_rank=0, attn_cp_rank=0,
                                 tp_group=None, attn_tp_group=None), \
            set_default_torch_dtype(torch.bfloat16), torch.device(dev):
        attention = DSparkAttention(config=config, layer_id=config.num_hidden_layers,
                                    quant_config=quant_config, prefix='stages.0.self_attn')
        assert attention.attn_tp_size == TP and attention.attn_tp_rank == 0
        params = dict(attention.named_parameters())
        for checkpoint_name in sorted(n for n in index if n.startswith('mtp.0.attn.')):
            # DeepseekV4ForCausalLMDSpark._remap_dspark_weight_name.
            name = checkpoint_name[len('mtp.0.attn.'):].replace('.scale', '.weight_scale_inv')
            if name.split('.')[0] not in (*PROJECTIONS, 'q_norm', 'kv_norm'):
                continue
            param = params[name]
            weight_loader = getattr(param, 'weight_loader', default_weight_loader)
            weight_loader(param, load(checkpoint_name))
            # The replay's parameter names; rank 0's partition as loaded.
            recorded['model.layers.0.self_attn.' + name] = param.detach().clone()
        for projection in PROJECTIONS:
            layer = getattr(attention, projection)
            layer.quant_method.process_weights_after_loading(layer)
        freqs = torch.view_as_real(attention.freqs_cis[:POSITIONS]).reshape(POSITIONS, -1).float()
        tensors.update(recorded)
        tensors['freqs'] = freqs
        with torch.inference_mode():
            for rows in ROWS:
                for iteration in range(ITERATIONS):
                    x = (torch.randn((rows, config.hidden_size), generator=gen, device=dev,
                                     dtype=torch.float32)
                         * (0.5 + iteration)).to(torch.bfloat16)
                    positions = torch.randint(0, POSITIONS, (rows,), generator=gen, device=dev)
                    q_lora, _ = attention.wq_a(x)
                    q_lora = attention.q_norm(q_lora)
                    q = attention._compute_q(x, positions)
                    kv = attention.kv_proj_only(x)
                    key = f'{rows}.{iteration}.'
                    tensors.update({key + 'input': x, key + 'positions': positions,
                                    key + 'q_lora': q_lora, key + 'q': q, key + 'kv_raw': kv})
    a.output.mkdir(parents=True, exist_ok=True)
    fixture = a.output / 'model.safetensors'
    save_file({k: v.detach().contiguous().cpu() for k, v in tensors.items()}, str(fixture),
              metadata={'upstream_revision': PIN})
    (a.output / 'model.safetensors.index.json').write_text(json.dumps(
        {'weight_map': {name: 'model.safetensors' for name in tensors}}))
    # The flattened text config DeepseekV41Config is built from, plus replay_tp.
    (a.output / 'config.json').write_text(json.dumps(
        dict(normalize_deepseek_v41_config(raw_config), replay_tp=TP), indent=2) + '\n')
    (a.output / 'cases.json').write_text(json.dumps(list(ROWS)) + '\n')
    (a.output / 'receipt.json').write_text(json.dumps(dict(
        pin=PIN, replay_tp=TP, rows=list(ROWS), iterations=ITERATIONS,
        fixture_sha256=hashlib.sha256(fixture.read_bytes()).hexdigest()), indent=2) + '\n')
    print(f'wrote {len(ROWS)} row cases x {ITERATIONS} inputs')


if __name__ == '__main__':
    main()
