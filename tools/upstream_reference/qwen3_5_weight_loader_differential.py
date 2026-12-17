#!/usr/bin/env python3
"""Run SGLang's Qwen3.5 target/MTP load_weights on CPU; record parameter shards."""
import argparse
import json
import random
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors.torch import save_file
from sglang.srt.layers.linear import QKVParallelLinear, MergedColumnParallelLinear, RowParallelLinear
from sglang.srt.layers.quantization import modelopt_quant
from sglang.srt.models.qwen3_5 import Qwen3_5ForCausalLM, Qwen3_5GatedDeltaNet
from sglang.srt.models.qwen3_5_mtp import Qwen3_5ForCausalLMMTP
from sglang.srt.layers.quantization.fp8 import Fp8Config
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.layers.vocab_parallel_embedding import VocabParallelEmbedding, ParallelLMHead
from sglang.srt.layers.attention.mamba.mamba import mamba_v2_sharded_weight_loader
from sglang.srt.model_loader.weight_utils import sharded_weight_loader, default_weight_loader
from sglang.srt.runtime_context import get_parallel

# CPU loading only: disable constructor hardware probes, keep create_weights and
# every weight_loader untouched. Compare before GPU-only quant postprocessing.
modelopt_quant.ModelOptFp4LinearMethod.__init__ = lambda self, quant_config: setattr(self, 'quant_config', quant_config)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tensors, cases = {}, []
    for quantized in (False, True):
        for mtp in (False, True):
            for tp in (1, 2, 4):
                for rank in range(tp):
                    with get_parallel().override(tp_size=tp, tp_rank=rank):
                        quant = modelopt_quant.ModelOptFp4Config(
                            is_checkpoint_nvfp4_serialized=True, kv_cache_quant_algo="FP8",
                            group_size=16, exclude_modules=[]) if quantized and not mtp else None
                        if quant:
                            quant.packed_modules_mapping = Qwen3_5ForCausalLM.packed_modules_mapping
                        common = dict(bias=False, params_dtype=torch.bfloat16, quant_config=quant)
                        modules = {
                            'model.layers.0.qkv_proj': QKVParallelLinear(128, 16, 8, 2, **common),
                            'model.layers.0.o_proj': RowParallelLinear(128, 128, reduce_results=False, **common),
                            'model.layers.0.mlp.gate_up_proj': MergedColumnParallelLinear(128, [256, 256], **common),
                            'model.layers.0.mlp.down_proj': RowParallelLinear(256, 128, reduce_results=False, **common),
                        }
                        if not mtp:
                            modules.update({
                                'model.layers.1.linear_attn.in_proj_qkvz': MergedColumnParallelLinear(128, [64, 64, 128, 128], **common),
                                'model.layers.1.linear_attn.in_proj_ba': MergedColumnParallelLinear(128, [8, 8], **common),
                            })
                            gdn = Qwen3_5GatedDeltaNet.__new__(Qwen3_5GatedDeltaNet)
                            for module in list(modules.values())[-2:]:
                                gdn._bind_packed_weight_loaders(module)
                        vocab_common = dict(params_dtype=torch.bfloat16)
                        modules['model.embed_tokens'] = VocabParallelEmbedding(137, 128, **vocab_common)
                        modules['lm_head'] = ParallelLMHead(137, 128, **vocab_common)
                        if not mtp:
                            fp8 = Fp8Config(is_checkpoint_fp8_serialized=True, activation_scheme='dynamic', weight_block_size=[32, 32])
                            block = MergedColumnParallelLinear(128, [128]*4, bias=False, params_dtype=torch.bfloat16, quant_config=fp8)
                            gdn._bind_packed_weight_loaders(block)
                            modules['model.layers.2.linear_attn.in_proj_qkvz'] = block
                        params = {prefix + '.' + name: p for prefix, m in modules.items() for name, p in m.named_parameters()}
                        # Keep input_scale at its default; never initialize it in the harness.
                        for name, p in params.items():
                            if not name.endswith('.input_scale'):
                                p.data.fill_(1)
                        if not mtp:
                            for suffix, shape, dtype, loader in [
                                ('conv1d.weight', (256//tp, 1, 4), torch.bfloat16,
                                 mamba_v2_sharded_weight_loader([(64,0,False),(64,0,False),(128,0,False)],tp,rank)),
                                ('A_log', (8//tp,), torch.float32, sharded_weight_loader(0, lambda: rank)),
                                ('dt_bias', (8//tp,), torch.bfloat16, sharded_weight_loader(0, lambda: rank)),
                                ('norm.weight', (16,), torch.bfloat16, default_weight_loader)]:
                                param = torch.nn.Parameter(torch.ones(shape, dtype=dtype), requires_grad=False)
                                param.weight_loader = loader
                                params['model.layers.1.linear_attn.' + suffix] = param
                        kv = SimpleNamespace()
                        kv_method = None
                        if quant:
                            attention = RadixAttention.__new__(RadixAttention)
                            kv_method = quant.get_quant_method(attention, 'model.layers.0.attn')
                            kv_method.create_weights(kv)
                            for name in ('k_scale', 'v_scale'):
                                param = getattr(kv, name)
                                param.weight_loader = default_weight_loader
                                params['model.layers.0.attn.' + name] = param
                        fake = SimpleNamespace(named_parameters=lambda **kwargs: params.items(), config=SimpleNamespace())
                        source_prefix = 'mtp' if mtp else ('model' if tp == 4 else 'model.language_model')
                        specs = [('layers.0.self_attn.q_proj', 128, 128),
                                 ('layers.0.self_attn.k_proj', 32, 128),
                                 ('layers.0.self_attn.v_proj', 32, 128),
                                 ('layers.0.self_attn.o_proj', 128, 128),
                                 ('layers.0.mlp.gate_proj', 256, 128),
                                 ('layers.0.mlp.up_proj', 256, 128),
                                 ('layers.0.mlp.down_proj', 128, 256)]
                        if not mtp:
                            specs += [('layers.1.linear_attn.in_proj_qkv', 256, 128),
                                      ('layers.1.linear_attn.in_proj_z', 128, 128),
                                      ('layers.1.linear_attn.in_proj_b', 8, 128),
                                      ('layers.1.linear_attn.in_proj_a', 8, 128)]
                        weights = []
                        for index, (name, rows, cols) in enumerate(specs):
                            n = source_prefix + '.' + name
                            if quant:
                                weights += [(n + '.weight', (torch.arange(rows * cols // 2).reshape(rows, cols // 2) % 251).to(torch.uint8)),
                                            (n + '.weight_scale', (torch.arange(rows * cols // 16).reshape(rows, cols // 16) % 8 + 1).to(torch.float8_e4m3fn)),
                                            (n + '.weight_scale_2', torch.tensor(0.5 + index)),
                                            (n + '.input_scale', torch.tensor(1.0 + index))]
                            else:
                                weights.append((n + '.weight', ((torch.arange(rows * cols).reshape(rows, cols) % 31) + index).to(torch.bfloat16)))
                        weights += [(source_prefix + '.embed_tokens.weight', torch.arange(137*128).reshape(137,128).to(torch.bfloat16)),
                                    ('lm_head.weight', torch.arange(137*128).reshape(137,128).remainder(71).to(torch.bfloat16))]
                        if mtp:
                            # The MTP load skips shared target embedding/head tensors.
                            params.pop('model.embed_tokens.weight')
                            params.pop('lm_head.weight')
                            weights = [(n,t) for n,t in weights if not n.endswith(('embed_tokens.weight','lm_head.weight'))]
                        if not mtp:
                            for suffix, shape, dtype in [('conv1d.weight',(256,1,4),torch.bfloat16),
                                                         ('A_log',(8,),torch.float32), ('dt_bias',(8,),torch.bfloat16),
                                                         ('norm.weight',(16,),torch.bfloat16)]:
                                weights.append((source_prefix+'.layers.1.linear_attn.'+suffix,
                                                torch.arange(torch.tensor(shape).prod()).reshape(shape).to(dtype)))
                            for suffix, rows in [('in_proj_qkv',384), ('in_proj_z',128)]:
                                name = source_prefix+'.layers.2.linear_attn.'+suffix
                                weights += [(name+'.weight', torch.arange(rows*128).reshape(rows,128).remainder(13).to(torch.float8_e4m3fn)),
                                            (name+'.weight_scale_inv', torch.arange(rows//32*4).reshape(rows//32,4).float()+1)]
                        kv_values = [(-1,-1),(0,0),(2,-1),(2,0),(2,3),(-1,3),(0,3)][tp-1+rank]
                        if quant:
                            for projection, value in zip(('k','v'), kv_values):
                                if value != -1:
                                    suffix = f'{projection}_proj.{projection}_scale' if rank % 2 else f'{projection}_scale'
                                    weights.append((source_prefix+'.layers.0.self_attn.'+suffix, torch.tensor(float(value))))
                            # Entirely absent and partially present default-valued stacks.
                            weights = [(n,t) for n,t in weights if not n.endswith('.input_scale') or
                                       (rank % 2 and '.k_proj.' in n)]
                        if not mtp:
                            weights.append((source_prefix+'.unknown_tensor', torch.ones(1)))
                        # These must never reach a parameter loader.
                        weights += [('model.visual.unused.weight', torch.ones(1)),
                                    ('model.layers.0.rotary_emb.inv_freq', torch.ones(1)),
                                    ('model.layers.0.q_proj.bias', torch.ones(128))]
                        random.Random(len(cases)).shuffle(weights)
                        case_id = str(len(cases))
                        calls = []
                        for name, p in params.items():
                            original = p.weight_loader
                            def wrapped(param, weight, *shard, name=name, original=original, **kwargs):
                                calls.append([name, shard[0] if shard else None])
                                return original(param, weight, *shard, **kwargs)
                            Qwen3_5GatedDeltaNet._override_weight_loader(p, wrapped)
                        load = Qwen3_5ForCausalLMMTP.load_weights if mtp else Qwen3_5ForCausalLM.load_weights
                        loaded = load(fake, iter(weights))
                        kv_error = False
                        if kv_method:
                            try:
                                kv_method.process_weights_after_loading(kv)
                            except AssertionError:
                                kv_error = True
                        for name, p in params.items():
                            tensors[f'out.{case_id}.{name}'] = p.detach().contiguous().clone()
                        inputs = []
                        for index, (name, tensor) in enumerate(weights):
                            key = f'in.{case_id}.{index}'
                            tensors[key] = tensor.contiguous()
                            inputs.append([name, key])
                        cases.append(dict(tp=tp, rank=rank, quantized=bool(quant), mtp=mtp, kv_error=kv_error,
                                          inputs=inputs, calls=calls, loaded=sorted(loaded), params=list(params)))
    save_file(tensors, out / 'tensors.safetensors')
    (out / 'model.safetensors.index.json').write_text(json.dumps({'weight_map': {name: 'tensors.safetensors' for name in tensors}}))
    (out / 'cases.json').write_text(json.dumps(cases))
    print(json.dumps({'cases': len(cases), 'parameters': sum(len(c['params']) for c in cases)}))


if __name__ == '__main__':
    main()
