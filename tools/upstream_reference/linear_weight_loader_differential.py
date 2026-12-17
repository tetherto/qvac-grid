#!/usr/bin/env python3
"""SGLang's linear-layer weight loading, recorded for the native replay.

  linear_weight_loader_differential.py --out DIR

Builds ReplicatedLinear, ColumnParallelLinear, MergedColumnParallelLinear,
QKVParallelLinear and RowParallelLinear on the CPU at every rank of TP 1, 2, 4
and 8, each with UnquantizedLinearMethod (weight_loader) and with a probe
method whose parameters are one of each BasevLLMParameter class
(weight_loader_v2), feeds them checkpoint-shaped tensors through the loaders
a model's load_weights calls (per shard, fused and tuple shard ids), and
writes:

  cases.json                  the layers and load calls, with the calls
                              (and constructions) the reference rejected
  tensors.safetensors         inputs "in.<group>.<call>" (one group per layer
                              and method, shared by its TP ranks) and the parameters
                              after loading "out.<case>.<name>"
  model.safetensors.index.json

Parameters start filled with -7 so rows no load writes compare too.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os

import torch
from safetensors.torch import save_file

from sglang.srt.layers import linear
from sglang.srt.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    QKVParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from sglang.srt.layers.parameter import (
    BlockQuantScaleParameter,
    ChannelQuantScaleParameter,
    ModelWeightParameter,
    PerTensorScaleParameter,
    RowvLLMParameter,
)
from sglang.srt.layers.quantization.base_config import (
    LinearMethodBase,
    QuantizationConfig,
)
from sglang.srt.runtime_context import get_parallel

FILL = -7.0


def ceil_div(a, b):
    return (a + b - 1) // b


class ParameterProbeMethod(LinearMethodBase):
    """One parameter of each BasevLLMParameter class (weight_loader_v2)."""

    def __init__(self, quant_config):
        self.quant_config = quant_config

    def create_weights(self, layer, input_size_per_partition, output_partition_sizes,
                       input_size, output_size, params_dtype, **extra_weight_attrs):
        loader = extra_weight_attrs["weight_loader"]
        rows = sum(output_partition_sizes)
        block_n, block_k = self.quant_config.weight_block_size
        layer.register_parameter("weight", ModelWeightParameter(
            data=torch.empty(rows, input_size_per_partition), input_dim=1, output_dim=0,
            weight_loader=loader))
        scale = PerTensorScaleParameter(
            data=torch.empty(len(output_partition_sizes)), weight_loader=loader)
        scale.needs_scalar_to_array = True
        layer.register_parameter("weight_scale", scale)
        layer.register_parameter("weight_scale_inv", BlockQuantScaleParameter(
            data=torch.empty(ceil_div(rows, block_n),
                             ceil_div(input_size_per_partition, block_k)),
            input_dim=1, output_dim=0, weight_loader=loader))
        layer.register_parameter("channel_scale", ChannelQuantScaleParameter(
            data=torch.empty(rows, 1), output_dim=0, weight_loader=loader))
        layer.register_parameter("row_scale", RowvLLMParameter(
            data=torch.empty(input_size_per_partition), input_dim=0, weight_loader=loader))

    def apply(self, layer, x, bias=None):
        raise NotImplementedError


class ProbeConfig(QuantizationConfig):
    def __init__(self, weight_block_size):
        super().__init__()
        self.weight_block_size = weight_block_size

    def get_name(self):
        return "parameter_probe"

    def get_supported_act_dtypes(self):
        return [torch.float32]

    @classmethod
    def get_min_capability(cls):
        return 0

    @staticmethod
    def get_config_filenames():
        return []

    @classmethod
    def from_config(cls, config):
        return cls(config["weight_block_size"])

    def get_quant_method(self, layer, prefix):
        return ParameterProbeMethod(self)

    def get_scaled_act_names(self):
        return []


linear.WEIGHT_LOADER_V2_SUPPORTED.append("ParameterProbeMethod")

HIDDEN = 16
LAYERS = [
    {"kind": "replicated", "input_size": 16, "output_size": 24},
    {"kind": "column", "input_size": 16, "output_size": 24},
    {"kind": "column", "input_size": 16, "output_size": 12},
    {"kind": "merged", "input_size": 16, "output_sizes": [8, 16, 24]},
    {"kind": "merged", "input_size": 16, "output_sizes": [32, 32]},
    {"kind": "merged", "input_size": 16, "output_sizes": [8, 8, 16, 16]},
    {"kind": "qkv", "hidden_size": 16, "head_size": 4, "total_num_heads": 8,
     "total_num_kv_heads": 2},
    {"kind": "qkv", "hidden_size": 16, "head_size": 8, "total_num_heads": 8,
     "total_num_kv_heads": 8},
    {"kind": "qkv", "hidden_size": 16, "head_size": 4, "total_num_heads": 8,
     "total_num_kv_heads": 1, "v_head_size": 8},
    {"kind": "row", "input_size": 32, "output_size": 12},
    {"kind": "row", "input_size": 24, "output_size": 8},
]
METHODS = [
    {"method": "unquantized", "bias": True},
    {"method": "unquantized", "bias": False},
    {"method": "probe", "weight_block_size": [4, 4], "bias": False},
    {"method": "probe", "weight_block_size": [8, 8], "bias": False},
]


def build(spec, method):
    config = None
    if method["method"] == "probe":
        config = ProbeConfig(method["weight_block_size"])
    common = dict(bias=method["bias"], params_dtype=torch.float32, quant_config=config,
                  prefix="layer")
    kind = spec["kind"]
    if kind == "replicated":
        return ReplicatedLinear(spec["input_size"], spec["output_size"], **common)
    if kind == "column":
        return ColumnParallelLinear(spec["input_size"], spec["output_size"], **common)
    if kind == "merged":
        return MergedColumnParallelLinear(spec["input_size"], spec["output_sizes"], **common)
    if kind == "qkv":
        return QKVParallelLinear(spec["hidden_size"], spec["head_size"],
                                 spec["total_num_heads"], spec["total_num_kv_heads"],
                                 v_head_size=spec.get("v_head_size"), **common)
    if kind == "row":
        return RowParallelLinear(spec["input_size"], spec["output_size"],
                                 reduce_results=False, **common)
    raise ValueError(kind)


def logical_outputs(spec):
    """(shard id, rows) of each checkpoint matrix the layer fuses."""
    kind = spec["kind"]
    if kind == "merged":
        return [(i, size) for i, size in enumerate(spec["output_sizes"])]
    if kind == "qkv":
        heads, kv, head = spec["total_num_heads"], spec["total_num_kv_heads"], spec["head_size"]
        v_head = spec.get("v_head_size") or head
        return [("q", heads * head), ("k", kv * head), ("v", kv * v_head)]
    return [(None, spec["output_size"])]


def calls(spec, method, generator):
    """The load calls of one case: (parameter, shard id, tensor)."""
    kind = spec["kind"]
    input_size = spec.get("input_size", spec.get("hidden_size"))
    outputs = logical_outputs(spec)
    total = sum(rows for _, rows in outputs)
    result = []

    def rand(*shape):
        return torch.randn(*shape, generator=generator)

    fused = kind in ("merged", "qkv")
    probe = method["method"] == "probe"
    names = ["weight"] + (["bias"] if method["bias"] else [])
    if probe:
        names += ["weight_scale", "weight_scale_inv", "channel_scale", "row_scale"]
    block_n, block_k = method.get("weight_block_size", [1, 1])
    for name in names:
        def shaped(rows):
            if name == "weight":
                return rand(rows, input_size)
            if name in ("bias",):
                return rand(rows)
            if name == "weight_scale":
                return rand(())
            if name == "weight_scale_inv":
                return rand(ceil_div(rows, block_n), ceil_div(input_size, block_k))
            if name == "channel_scale":
                return rand(rows, 1)
            if name == "row_scale":
                return rand(input_size)
            raise ValueError(name)
        if fused:
            # Per logical matrix, as stacked_params_mapping drives them.
            for shard_id, rows in outputs:
                result.append((name, shard_id, shaped(rows)))
            # Fused in the checkpoint (no shard id).
            if name == "weight_scale":
                result.append((name, None, rand(())))
            else:
                result.append((name, None, shaped(total)))
            if kind == "merged" and len(outputs) > 1:
                # A tuple of output indices (one tensor for two outputs).
                ids = (0, 1)
                rows = sum(outputs[i][1] for i in ids)
                result.append((name, list(ids),
                               rand(()) if name == "weight_scale" else shaped(rows)))
        else:
            result.append((name, None, shaped(total)))
    return result


def shard_arg(shard_id):
    if isinstance(shard_id, list):
        return tuple(shard_id)
    return shard_id


def run_case(case, tensors):
    spec, method = case["layer"], case["method"]
    tp_size, tp_rank = case["tp_size"], case["tp_rank"]
    with get_parallel().override(tp_size=tp_size, tp_rank=tp_rank):
        try:
            layer = build(spec, method)
        except Exception as error:  # noqa: BLE001 - recorded for the replay
            case["construct_error"] = type(error).__name__
            return
        with torch.no_grad():
            for _, parameter in layer.named_parameters():
                parameter.data.fill_(FILL)
            for index, call in enumerate(case["calls"]):
                parameter = getattr(layer, call["param"])
                try:
                    tensor = tensors[f"in.{case['group']}.{index}"]
                    if call["shard_id"] is None:
                        parameter.weight_loader(parameter, tensor)
                    else:
                        parameter.weight_loader(parameter, tensor, shard_arg(call["shard_id"]))
                except Exception as error:  # noqa: BLE001 - recorded for the replay
                    case["calls"][index]["error"] = f"{type(error).__name__}: {error}"[:200]
        case["params"] = []
        for name, parameter in layer.named_parameters():
            tensors[f"out.{case['id']}.{name}"] = parameter.data.detach().clone().contiguous()
            case["params"].append(name)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    generator = torch.Generator().manual_seed(0)
    cases, tensors = [], {}
    for group, (spec, method) in enumerate(itertools.product(LAYERS, METHODS)):
        load_calls = calls(spec, method, generator)
        for index, (_, _, tensor) in enumerate(load_calls):
            tensors[f"in.{group}.{index}"] = tensor.contiguous()
        for tp_size in (1, 2, 4, 8):
            for tp_rank in range(tp_size):
                case = {"id": len(cases), "group": group, "layer": spec, "method": method,
                        "tp_size": tp_size, "tp_rank": tp_rank,
                        "calls": [{"param": name, "shard_id": shard_id}
                                  for name, shard_id, _ in load_calls]}
                run_case(case, tensors)
                cases.append(case)
    save_file(tensors, os.path.join(args.out, "tensors.safetensors"))
    with open(os.path.join(args.out, "model.safetensors.index.json"), "w") as f:
        json.dump({"weight_map": {name: "tensors.safetensors" for name in tensors}}, f)
    with open(os.path.join(args.out, "cases.json"), "w") as f:
        json.dump(cases, f, indent=1)
    stats = {
        "cases": len(cases),
        "construct_errors": sum("construct_error" in c for c in cases),
        "load_errors": sum("error" in call for c in cases for call in c["calls"]),
        "loads": sum(len(c["calls"]) for c in cases if "construct_error" not in c),
    }
    with open(os.path.join(args.out, "stats.json"), "w") as f:
        json.dump(stats, f)


if __name__ == "__main__":
    main()
