#!/usr/bin/env python3
"""SGLang's ModelOpt quantization config resolution and per-layer method
selection, recorded for the native replay.

  quant_method_selection_differential.py --out DIR

Writes one checkpoint directory per case (config.json, and
hf_quant_config.json when the case has one) and cases.json. For each case,
the harness resolves the quantization method as ModelConfig and get_quant_config
do without --quantization (_parse_modelopt_quant_config, the config's
from_config with Qwen3_5ForCausalLM.packed_modules_mapping), then picks the
linear method get_quant_method returns for every Qwen3.5 linear prefix. The
result is the method's class name, None, or the error raised.
"""

from __future__ import annotations

import argparse
import copy
import json
import os

from sglang.srt.configs.model_config import ModelConfig
from sglang.srt.layers.linear import LinearBase
from sglang.srt.layers.quantization import get_quantization_config
from sglang.srt.layers.quantization import modelopt_quant
from sglang.srt.models.qwen3_5 import Qwen3_5ForCausalLM

# The linear methods probe CUDA features in __init__; selection only needs
# their class, so they are built without that probing.
for name in ("ModelOptFp8LinearMethod", "ModelOptFp4LinearMethod",
             "ModelOptNvFp4A16LinearMethod"):
    getattr(modelopt_quant, name).__init__ = lambda self, quant_config: setattr(
        self, "quant_config", quant_config)
modelopt_quant.Fp8LinearMethod.__init__ = lambda self, quant_config: setattr(
    self, "quant_config", quant_config)

PREFIXES = []
for layer, kind in ((0, "linear_attn"), (3, "self_attn")):
    base = f"model.language_model.layers.{layer}"
    if kind == "linear_attn":
        PREFIXES += [f"{base}.linear_attn.{p}" for p in ("in_proj_qkvz", "in_proj_ba", "out_proj")]
    else:
        PREFIXES += [f"{base}.self_attn.{p}" for p in ("qkv_proj", "o_proj")]
    PREFIXES += [f"{base}.mlp.{p}" for p in ("gate_up_proj", "down_proj")]
PREFIXES += ["lm_head", "mtp.fc", "mtp.layers.0.mlp.gate_up_proj",
             "mtp.layers.0.self_attn.qkv_proj"]

L0 = "model.language_model.layers.0"
L3 = "model.language_model.layers.3"
PRODUCER = {"name": "modelopt", "version": "0.37.0"}


def nested(quantization):
    return {"producer": PRODUCER, "quantization": quantization}


CASES = [
    {"name": "unquantized"},
    {"name": "nested_fp8", "hf_quant_config": nested({
        "quant_algo": "FP8", "kv_cache_quant_algo": "FP8",
        "exclude_modules": ["lm_head", "model.visual*", "mtp*", "in_proj_b*"]})},
    {"name": "nested_nvfp4", "hf_quant_config": nested({
        "quant_algo": "NVFP4", "kv_cache_quant_algo": None, "group_size": 16,
        "exclude_modules": ["lm_head", "*linear_attn.in_proj_ba*", "mtp.*"]})},
    {"name": "nested_nvfp4_part_excluded", "hf_quant_config": nested({
        "quant_algo": "NVFP4", "group_size": 16,
        "exclude_modules": [f"{L3}.self_attn.q_proj"]})},
    {"name": "nested_nvfp4_both_gate_up", "hf_quant_config": nested({
        "quant_algo": "NVFP4", "group_size": 16,
        "exclude_modules": [f"{L0}.mlp.gate_proj", f"{L0}.mlp.up_proj"]})},
    {"name": "flat_modelopt_nvfp4", "quantization_config": {
        "quant_method": "modelopt", "quant_algo": "NVFP4", "group_size": 16,
        "kv_cache_scheme": {"type": "float", "num_bits": 8},
        "ignore": ["lm_head", "mtp*", "model.language_model.layers.3.self_attn*"]}},
    {"name": "flat_modelopt_fp8", "quantization_config": {
        "quant_method": "modelopt", "quant_algo": "FP8",
        "ignore": ["lm_head", "re:.*mtp.*", "linear_attn"]}},
    {"name": "flat_w4a16", "quantization_config": {
        "quant_method": "modelopt", "quant_algo": "W4A16_NVFP4", "group_size": 16,
        "ignore": ["lm_head"]}},
    {"name": "flat_nvfp4_awq", "quantization_config": {
        "quant_method": "modelopt", "quant_algo": "NVFP4_AWQ", "group_size": 16,
        "ignore": ["lm_head"]}},
    {"name": "mixed", "hf_quant_config": nested({
        "quant_algo": "MIXED_PRECISION", "kv_cache_quant_algo": "FP8",
        "exclude_modules": ["lm_head", "mtp*"],
        "quantized_layers": {
            f"{L0}.linear_attn.in_proj_qkv": {"quant_algo": "NVFP4", "group_size": 16},
            f"{L0}.linear_attn.in_proj_z": {"quant_algo": "NVFP4", "group_size": 16},
            f"{L0}.linear_attn.out_proj": {"quant_algo": "FP8"},
            f"{L0}.mlp.gate_proj": {"quant_algo": "NVFP4", "group_size": 16},
            f"{L0}.mlp.up_proj": {"quant_algo": "NVFP4", "group_size": 16},
            f"{L0}.mlp.down_proj": {"quant_algo": "FP8"},
            f"{L3}.self_attn.q_proj": {"quant_algo": "FP8"},
            f"{L3}.self_attn.k_proj": {"quant_algo": "FP8"},
            f"{L3}.self_attn.v_proj": {"quant_algo": "FP8"},
            f"{L3}.self_attn.o_proj": {"quant_algo": "nvfp4", "group_size": 16},
            f"{L3}.mlp.gate_proj": {"quant_algo": "FP8"},
            f"{L3}.mlp.up_proj": {"quant_algo": "NVFP4", "group_size": 16},
            f"{L3}.mlp.down_proj": {"quant_algo": "FP8_PB_WO", "group_size": 128},
        }})},
    {"name": "mixed_flat_hf_names", "quantization_config": {
        "quant_method": "modelopt", "quant_algo": "MIXED_PRECISION",
        "kv_cache_scheme": {"type": "float", "num_bits": 4},
        "ignore": ["lm_head"],
        "quantized_layers": {
            "language_model.model.layers.0.mlp.gate_proj": {"quant_algo": "NVFP4"},
            "language_model.model.layers.0.mlp.up_proj": {"quant_algo": "NVFP4"},
            "model.layers.3.mlp": {"quant_algo": "W4A16_NVFP4", "group_size": 16},
            f"{L0}.linear_attn.in_proj_b": {"quant_algo": "MXFP8"},
            f"{L0}.linear_attn.in_proj_a": {"quant_algo": "MXFP8"},
        }}},
    {"name": "mixed_without_nvfp4", "hf_quant_config": nested({
        "quant_algo": "MIXED_PRECISION",
        "quantized_layers": {f"{L0}.mlp.down_proj": {"quant_algo": "FP8"}}})},
    {"name": "nested_fp8_null_exclude", "hf_quant_config": nested({
        "quant_algo": "FP8", "exclude_modules": None})},
]


def checkpoint_config(case):
    """config.json's quantization_config, else hf_quant_config.json."""
    if "quantization_config" in case:
        quant_cfg = copy.deepcopy(case["quantization_config"])
        if "quant_method" not in quant_cfg or quant_cfg["quant_method"] == "modelopt":
            parsed = ModelConfig._parse_modelopt_quant_config(None, {"quantization": quant_cfg})
            if parsed:
                quant_cfg.update(parsed)
        return quant_cfg["quant_method"].lower(), copy.deepcopy(case["quantization_config"])
    if "hf_quant_config" in case:
        parsed = ModelConfig._parse_modelopt_quant_config(None, case["hf_quant_config"])
        return parsed["quant_method"].lower(), copy.deepcopy(case["hf_quant_config"])
    return None, None


def resolve(case):
    method, source = checkpoint_config(case)
    if method is None:
        return None
    quant_cls = get_quantization_config(method)
    source["packed_modules_mapping"] = Qwen3_5ForCausalLM.packed_modules_mapping
    section = source.get("quantization", source)
    if "hf_quant_config" in case and method.startswith("modelopt"):
        quant_algo = section.get("quant_algo")
        if quant_algo == "FP8" or method == "modelopt_fp8":
            quant_cls = modelopt_quant.ModelOptFp8Config
        elif "FP4" in quant_algo:
            quant_cls = modelopt_quant.ModelOptFp4Config
    return quant_cls.from_config(source)


def error(exc):
    return {"error": f"{type(exc).__name__}: {exc}"[:300]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    results = []
    probe = LinearBase(1, 1)
    for case in CASES:
        directory = os.path.join(args.out, case["name"])
        os.makedirs(directory, exist_ok=True)
        config = {"architectures": ["Qwen3_5ForConditionalGeneration"]}
        if "quantization_config" in case:
            config["quantization_config"] = case["quantization_config"]
        with open(os.path.join(directory, "config.json"), "w") as f:
            json.dump(config, f)
        if "hf_quant_config" in case:
            with open(os.path.join(directory, "hf_quant_config.json"), "w") as f:
                json.dump(case["hf_quant_config"], f)
        result = {"name": case["name"], "methods": {}}
        try:
            quant_config = resolve(case)
        except Exception as exc:  # noqa: BLE001 - recorded for the replay
            result["config"] = error(exc)
            results.append(result)
            continue
        result["config"] = quant_config.get_name() if quant_config else None
        for prefix in PREFIXES:
            if quant_config is None:
                result["methods"][prefix] = "UnquantizedLinearMethod"
                continue
            try:
                method = quant_config.get_quant_method(probe, prefix)
                result["methods"][prefix] = type(method).__name__ if method else None
            except Exception as exc:  # noqa: BLE001 - recorded for the replay
                result["methods"][prefix] = error(exc)
        results.append(result)
    with open(os.path.join(args.out, "cases.json"), "w") as f:
        json.dump({"prefixes": PREFIXES, "packed_modules_mapping":
                   Qwen3_5ForCausalLM.packed_modules_mapping, "cases": results}, f, indent=1)


if __name__ == "__main__":
    main()
