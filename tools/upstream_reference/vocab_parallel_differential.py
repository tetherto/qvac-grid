#!/usr/bin/env python3
"""SGLang's vocabulary-parallel layers, recorded for the native replay.

  vocab_parallel_differential.py --out DIR

Builds VocabParallelEmbedding and ParallelLMHead on the CPU at every rank of
TP 1, 2, 4 and 8 for several vocabulary shapes (padded, unpadded, LoRA-added
rows), unquantized and, for the LM head, with ModelOpt FP8 and NVFP4
configs. It records each layer's shard indices and method, its parameters
after loading checkpoint-shaped tensors through weight_loader (parameters
start filled with -7, uint8 ones with 249), and for embeddings the local-shard lookup of a token
sweep over every valid id (_embed_local_shard without the all-reduce). Writes cases.json,
tensors.safetensors and model.safetensors.index.json.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os

import torch
from safetensors.torch import save_file

from sglang.srt.layers.quantization import modelopt_quant
from sglang.srt.layers.quantization.modelopt_quant import (
    ModelOptFp4Config,
    ModelOptFp8Config,
)
from sglang.srt.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
    get_masked_input_and_mask,
)
from sglang.srt.runtime_context import get_parallel

# The linear methods probe CUDA features in __init__; loading only needs
# their parameters.
for name in ("ModelOptFp8LinearMethod", "ModelOptFp4LinearMethod"):
    getattr(modelopt_quant, name).__init__ = lambda self, quant_config: setattr(
        self, "quant_config", quant_config)

FILL = -7.0
DIM = 32
SHAPES = [  # (num_embeddings, org_num_embeddings)
    (1000, None), (1024, None), (100, None), (1016, 1000), (64, None),
]
METHODS = ["unquantized", "modelopt_fp8", "modelopt_fp4"]


def config_of(method):
    if method == "modelopt_fp8":
        return ModelOptFp8Config(is_checkpoint_fp8_serialized=True, exclude_modules=[],
                                 packed_modules_mapping={})
    if method == "modelopt_fp4":
        return ModelOptFp4Config(is_checkpoint_nvfp4_serialized=True, group_size=16,
                                 exclude_modules=[], packed_modules_mapping={})
    return None


def checkpoint_tensors(method, org_vocab, generator):
    """Checkpoint tensors of an lm_head / embed_tokens with this method."""
    rand = lambda *shape: torch.randn(*shape, generator=generator)  # noqa: E731
    if method == "unquantized":
        return {"weight": rand(org_vocab, DIM).to(torch.bfloat16)}
    if method == "modelopt_fp8":
        return {"weight": rand(org_vocab, DIM).to(torch.float8_e4m3fn),
                "weight_scale": rand(()).abs(), "input_scale": rand(()).abs()}
    return {"weight": torch.randint(0, 256, (org_vocab, DIM // 2), generator=generator,
                                    dtype=torch.uint8),
            "weight_scale": rand(org_vocab, DIM // 16).to(torch.float8_e4m3fn),
            "weight_scale_2": rand(()).abs(), "input_scale": rand(()).abs()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    generator = torch.Generator().manual_seed(0)
    cases, tensors = [], {}
    groups = [(kind, shape, method) for kind, shape, method in itertools.product(
        ("embedding", "lm_head"), SHAPES, METHODS) if kind == "lm_head" or method == "unquantized"]
    for group, (kind, (num, org), method) in enumerate(groups):
        org_vocab = org or num
        loads = checkpoint_tensors(method, org_vocab, generator)
        for name, tensor in loads.items():
            tensors[f"in.{group}.{name}"] = tensor.contiguous()
        ids = torch.randperm(num, generator=generator)
        tensors[f"ids.{group}"] = ids
        for tp_size in (1, 2, 4, 8):
            for tp_rank in range(tp_size):
                case = {"id": len(cases), "group": group, "kind": kind, "num_embeddings": num,
                        "org_num_embeddings": org, "method": method, "tp_size": tp_size,
                        "tp_rank": tp_rank, "dim": DIM, "loads": list(loads)}
                with get_parallel().override(tp_size=tp_size, tp_rank=tp_rank):
                    cls = ParallelLMHead if kind == "lm_head" else VocabParallelEmbedding
                    try:
                        layer = cls(num, DIM, params_dtype=torch.bfloat16,
                                    org_num_embeddings=org, quant_config=config_of(method),
                                    prefix="lm_head" if kind == "lm_head" else "embed_tokens")
                    except Exception as error:  # noqa: BLE001 - recorded for the replay
                        case["construct_error"] = f"{type(error).__name__}: {error}"[:200]
                        cases.append(case)
                        continue
                    s = layer.shard_indices
                    case["shard_indices"] = [
                        s.padded_org_vocab_start_index, s.padded_org_vocab_end_index,
                        s.padded_added_vocab_start_index, s.padded_added_vocab_end_index,
                        s.org_vocab_start_index, s.org_vocab_end_index,
                        s.added_vocab_start_index, s.added_vocab_end_index]
                    case["num_embeddings_padded"] = layer.num_embeddings_padded
                    case["quant_method"] = type(layer.quant_method).__name__
                    with torch.no_grad():
                        for _, param in layer.named_parameters():
                            param.data.fill_(249 if param.dtype == torch.uint8 else FILL)
                        for name in loads:
                            param = getattr(layer, name)
                            param.weight_loader(param, tensors[f"in.{group}.{name}"])
                        case["params"] = []
                        for name, param in layer.named_parameters():
                            tensors[f"out.{case['id']}.{name}"] = param.data.clone().contiguous()
                            case["params"].append(name)
                        if kind == "embedding":
                            if tp_size > 1:
                                masked, mask = get_masked_input_and_mask(
                                    ids, s.org_vocab_start_index, s.org_vocab_end_index,
                                    s.num_org_vocab_padding, s.added_vocab_start_index,
                                    s.added_vocab_end_index)
                                looked_up = layer.quant_method.embedding(layer, masked.long())
                                looked_up.masked_fill_(mask.unsqueeze(-1), 0)
                            else:
                                looked_up = layer.quant_method.embedding(layer, ids)
                            tensors[f"lookup.{case['id']}"] = looked_up.contiguous()
                cases.append(case)
    save_file(tensors, os.path.join(args.out, "tensors.safetensors"))
    with open(os.path.join(args.out, "model.safetensors.index.json"), "w") as f:
        json.dump({"weight_map": {name: "tensors.safetensors" for name in tensors}}, f)
    with open(os.path.join(args.out, "cases.json"), "w") as f:
        json.dump(cases, f, indent=1)


if __name__ == "__main__":
    main()
