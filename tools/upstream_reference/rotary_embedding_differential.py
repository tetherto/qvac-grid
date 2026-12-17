#!/usr/bin/env python3
"""Record SGLang's get_rope on CPU without replacing table math."""
import argparse
import itertools
import json
import os
import subprocess
import sys
from pathlib import Path

sys.dont_write_bytecode = True
os.environ['SGLANG_USE_CPU_ENGINE'] = '1'
import torch
import sglang
from safetensors.torch import save_file
from sglang.srt.layers.rotary_embedding.factory import get_rope, _ROPE_DICT
sys.path.append(str(Path(__file__).resolve().parents[2] / "tools"))
from sglang_commit import SGLANG_COMMIT  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', required=True)
    p.add_argument('--complex-cuda', action='store_true')
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    revision = subprocess.check_output(["git", "-C", str(Path(sglang.__file__).parent),
        "rev-parse", "HEAD"], text=True).strip()
    assert revision == SGLANG_COMMIT, revision
    torch.set_num_threads(1)
    torch.set_default_device('cpu')
    cases, tensors = [], {}
    scalings = [None, {'type': 'default'}, {'type': 'linear', 'rope_type': 'default'}]
    for section, interleaved, glm in itertools.product(
            [[11, 11, 10], [16, 24, 24], [0, 0, 0], [], None], [False, True], [False, True]):
        scalings.append(dict(rope_type='default', mrope_section=section,
                             mrope_interleaved=interleaved, mrope_interleaved_glm=glm))
    for kind, factor, truncate, magnitude in itertools.product(
            ['yarn', 'deepseek_yarn'], [1.0, 2.5, 4.0], [False, True], [False, True]):
        s = dict(type=kind, factor=factor, original_max_position_embeddings=127,
                 truncate=truncate, beta_fast=32, beta_slow=1,
                 extrapolation_factor=0.75, attn_factor=1.2)
        if magnitude: s.update(mscale=0.7, mscale_all_dim=0.3)
        scalings.append(s)
    scalings += [{'type': 'yarn'}, {'type': 'deepseek_yarn'}]
    for scaling, length, partial, neox in itertools.product(scalings, [17, 257], [0.25, 1.0], [False, True]):
        kw = dict(head_size=256, rotary_dim=256, max_position=length, base=1000000,
                  rope_scaling=scaling, partial_rotary_factor=partial, is_neox_style=neox)
        _ROPE_DICT.clear()
        rope = get_rope(**kw, dtype=torch.float32)
        assert get_rope(**kw, dtype=torch.float32) is rope
        idx = str(len(cases))
        c = dict(kwargs=kw, class_name=type(rope).__name__, id=idx,
                 axis=getattr(rope, 'axis_map', None) is not None)
        tensors[idx + '.cache'] = rope.cos_sin_cache.contiguous().clone()
        if c['axis']: tensors[idx + '.axis'] = rope.axis_map.contiguous().clone()
        c['extend_to'] = length * 5 + 287
        rope._ensure_cos_sin_cache_length(c['extend_to'])
        tensors[idx + '.extended'] = rope.cos_sin_cache.contiguous().clone()
        cases.append(c)
    for name, scaling in [
            ('qwen_plain', None),
            ('qwen_missing_type', {'rope_theta': 1000000}),
            ('qwen_mrope', dict(rope_type='default', mrope_section=[11, 11, 10], mrope_interleaved=True)),
            ('qwen_rescaled', dict(type='default', mrope_section=[16, 24, 24], mrope_interleaved=True))]:
        model_dir = os.path.join(args.out, name)
        os.makedirs(model_dir, exist_ok=True)
        with open(os.path.join(model_dir, 'config.json'), 'w') as f:
            json.dump(dict(head_dim=256, full_attention_interval=4, max_position_embeddings=257, rope_theta=1000000,
                           partial_rotary_factor=0.25, rope_parameters=scaling), f)
        effective = scaling if scaling and ('type' in scaling or 'rope_type' in scaling) else None
        kw = dict(head_size=256, rotary_dim=256, max_position=257, base=1000000,
                  partial_rotary_factor=0.25, rope_scaling=effective)
        _ROPE_DICT.clear()
        rope = get_rope(**kw, dtype=torch.float32)
        idx = str(len(cases))
        c = dict(kwargs=kw, class_name=type(rope).__name__, id=idx, model_dir=name,
                 axis=getattr(rope, 'axis_map', None) is not None)
        tensors[idx + '.cache'] = rope.cos_sin_cache.contiguous().clone()
        if c['axis']: tensors[idx + '.axis'] = rope.axis_map.contiguous().clone()
        c['extend_to'] = 257 * 5 + 287
        rope._ensure_cos_sin_cache_length(c['extend_to'])
        tensors[idx + '.extended'] = rope.cos_sin_cache.contiguous().clone()
        cases.append(c)
    # DeepSeek V4 uses precompute_freqs_cis rather than get_rope.
    from sglang.kernels.ops.attention.dsv4.rope import precompute_freqs_cis
    for dim, length, original, base, factor in itertools.product(
            [32, 64, 128], [17, 1025], [0, 512], [10000., 1000000.], [1., 2.5]):
        scaling = dict(rope_type='complex', factor=factor, beta_fast=32.,
                       beta_slow=1., original_max_position_embeddings=original)
        kw = dict(head_size=dim, rotary_dim=dim, max_position=length, base=base,
                  is_neox_style=False, rope_scaling=scaling)
        ref = precompute_freqs_cis(dim, length, original, base, factor, 32., 1.)
        idx = str(len(cases))
        cases.append(dict(kwargs=kw, class_name='ComplexRotaryEmbedding',
                          id=idx, axis=False))
        tensors[idx + '.cache'] = torch.view_as_real(ref).flatten(-2).contiguous()
    if args.complex_cuda:
        cases, tensors = [], {}
        for dim, length, original, base, factor in itertools.product(
                [32, 64, 128], [17, 1025], [0, 65536], [10000., 160000.], [1., 16.]):
            precompute_freqs_cis.cache_clear()
            with torch.device('cuda'):
                ref = precompute_freqs_cis(dim, length, original, base, factor, 32., 1.)
            idx = str(len(cases))
            cases.append(dict(id=idx, device='cuda:0', class_name='ComplexRotaryEmbedding',
                axis=False, kwargs=dict(head_size=dim, rotary_dim=dim, max_position=length,
                base=base, is_neox_style=False, rope_scaling=dict(rope_type='complex',
                factor=factor, beta_fast=32., beta_slow=1., original_max_position_embeddings=original))))
            tensors[idx + '.cache'] = torch.view_as_real(ref).flatten(-2).contiguous().cpu()
    # Native refuses variants the reference supports; unknown type and missing
    # type are rejected by both. Keep that distinction explicit.
    refused = ['linear', 'dynamic', 'llama3', 'longrope', 'proportional', 'unknown']
    for kind in refused:
        cases.append(dict(refuse=kind, kwargs=dict(head_size=64, rotary_dim=64,
            max_position=32, base=10000, rope_scaling={'rope_type': kind})))
    for scaling, name in [({}, 'missing rope_type/type'),
        ({'type': 'default', 'use_fope': True}, 'FourierRotaryEmbedding'),
        ({'type': 'default', 'mrope_section': [11,11,10], 'video_rope': True}, 'BailingMRotaryEmbedding'),
        ({'type': 'yarn', 'mrope_section': [11,11,10]}, 'YaRNScalingMRotaryEmbedding')]:
        cases.append(dict(refuse=name, kwargs=dict(head_size=64, rotary_dim=64,
            max_position=32, base=10000, rope_scaling=scaling)))
    cases.append(dict(refuse='DualChunkRotaryEmbedding', kwargs=dict(head_size=64,
        rotary_dim=64, max_position=32, base=10000, dual_chunk_attention_config={})))
    for scaling in [{}, {'type': 'unknown'}]:
        try:
            get_rope(64, 64, 32, 10000, rope_scaling=scaling)
        except ValueError:
            pass
        else:
            raise AssertionError('upstream accepted invalid scaling')
    save_file(tensors, os.path.join(args.out, 'tensors.safetensors'))
    with open(os.path.join(args.out, 'model.safetensors.index.json'), 'w') as f:
        json.dump({'weight_map': {k: 'tensors.safetensors' for k in tensors}}, f)
    with open(os.path.join(args.out, 'cases.json'), 'w') as f:
        json.dump(cases, f)
    print(f'upstream: {len(cases)} cases')


if __name__ == '__main__':
    main()
