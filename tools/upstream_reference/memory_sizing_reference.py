#!/usr/bin/env python3
"""Pure reference for SGLang's KVCacheConfigurator sizing.

The formulas are those of KVCacheConfigurator and DefaultPoolConfigurator.
``--check-native`` compares the registered native smoke's fixed descriptor
cases without importing torch or requiring a GPU.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess

GIB = 1 << 30


def cases() -> dict[str, dict]:
    return {
        "qwen35_tp1_h100": {
            "attention": [(4, 256, 256, 2, 0, 0, 0)] * 16,
            "recurrent": [(10240, 3, 2, 48, 128, 128, 4)] * 48,
            "pre": 84365803520,
            "available": 29456007168,
            "mem_fraction": 0.7731040625,
            "multimodal": True,
            "context": 16384,
            "page": 1,
            "max_tokens": 0,
            "max_requests": 8,
            "max_mamba": 0,
            "mamba_full_ratio": 0.9,
            "radix": True,
            "overlap": True,
            "strategy": "extra_buffer",
            "eagle_layers": 0,
            "draft_tokens": 0,
        },
        "qwen35_tp2_h100": {
            "attention": [(2, 256, 256, 2, 0, 0, 0)] * 16,
            "recurrent": [(5120, 3, 2, 24, 128, 128, 4)] * 48,
            "pre": 83308838912,
            "available": 55800496128,
            "mem_fraction": 0.77125453125,
            "multimodal": True,
            "context": 16384,
            "page": 1,
            "max_tokens": 0,
            "max_requests": 8,
            "max_mamba": 0,
            "mamba_full_ratio": 0.9,
            "radix": True,
            "overlap": True,
            "strategy": "extra_buffer",
            "eagle_layers": 0,
            "draft_tokens": 0,
        },
        "plain": {
            "attention": [(2, 128, 128, 2, 0, 0, 0)] * 4,
            "recurrent": [(64, 3, 2, 4, 8, 16, 4)] * 3,
            "pre": 80 * GIB,
            "available": 60 * GIB,
            "mem_fraction": 0.8,
            "context": 32768,
            "page": 64,
            "max_tokens": 1_000_003,
            "max_requests": 16,
            "max_mamba": 0,
            "mamba_full_ratio": 0.9,
            "radix": True,
            "overlap": True,
            "strategy": "extra_buffer",
            "eagle_layers": 0,
            "draft_tokens": 0,
        },
        "qsa_eagle": {
            "attention": [(1, 128, 128, 2, 1, 128, 4)] * 8,
            "recurrent": [(32, 3, 2, 2, 16, 16, 4)] * 2,
            "pre": 10 * GIB,
            "available": 8 * GIB,
            "mem_fraction": 0.8,
            "context": 16384,
            "page": 16,
            "max_tokens": 123_457,
            "max_requests": 12,
            "max_mamba": 0,
            "mamba_full_ratio": 0.9,
            "radix": True,
            "overlap": True,
            "strategy": "extra_buffer",
            "eagle_layers": 1,
            "draft_tokens": 4,
        },
        "no_radix_requests": {
            "attention": [(4, 64, 64, 1, 0, 0, 0)] * 6,
            "recurrent": [(48, 2, 2, 2, 8, 8, 4)] * 5,
            "pre": 12 * GIB,
            "available": 9 * GIB,
            "mem_fraction": 0.75,
            "context": 8192,
            "page": 1,
            "max_tokens": 0,
            "max_requests": 10,
            "max_mamba": 0,
            "mamba_full_ratio": 0.9,
            "radix": False,
            "overlap": True,
            "strategy": "extra_buffer",
            "eagle_layers": 2,
            "draft_tokens": 3,
        },
        "explicit_mamba": {
            "attention": [(4, 64, 64, 1, 0, 0, 0)] * 6,
            "recurrent": [(48, 2, 2, 2, 8, 8, 4)] * 5,
            "pre": 12 * GIB,
            "available": 9 * GIB,
            "mem_fraction": 0.75,
            "context": 8192,
            "page": 1,
            "max_tokens": 0,
            "max_requests": 10,
            "max_mamba": 40,
            "mamba_full_ratio": 0.9,
            "radix": True,
            "overlap": True,
            "strategy": "extra_buffer",
            "eagle_layers": 2,
            "draft_tokens": 3,
        },
        # SGLang's measured profile (RTX 5090 host, TP2, FP8 KV, path-less
        # NEXTN: eagle_draft_num_layers comes from the target config, which
        # has no num_nextn_predict_layers). SGLang logged 62862 tokens.
        "qwen35_nextn_fp8_tp2_rtx5090": {
            "attention": [(2, 256, 256, 1, 0, 0, 0)] * 16,
            "recurrent": [(5120, 3, 2, 24, 128, 128, 4)] * 48,
            "pre": 32735625216,
            "available": 18745524224,
            "mem_fraction": 0.85,
            "multimodal": True,
            "context": 262144,
            "page": 1,
            "max_tokens": 0,
            "max_requests": 32,
            "max_mamba": 0,
            "mamba_full_ratio": 0.9,
            "radix": False,
            "overlap": True,
            "strategy": "extra_buffer",
            "eagle_layers": 0,
            "draft_tokens": 4,
        },
    }


def mamba_ratio(case: dict) -> int:
    if not case["radix"]:
        return 1
    if case["strategy"] == "no_buffer":
        return 3
    if case["strategy"] == "extra_buffer_lazy":
        if not case["overlap"]:
            raise ValueError("lazy requires overlap")
        return 4
    return 5 if case["overlap"] else 4


def solve(case: dict) -> dict[str, int]:
    cell = sum(
        heads * (key_dim + value_dim) * dtype_bytes
        + (qsa_heads * qsa_dim * 2 // qsa_ratio if qsa_ratio else 0)
        for (
            heads,
            key_dim,
            value_dim,
            dtype_bytes,
            qsa_heads,
            qsa_dim,
            qsa_ratio,
        ) in case["attention"]
    )
    if case["eagle_layers"]:
        cell = int(
            cell
            * (1 + case["eagle_layers"] / len(case["attention"]))
        )
    slot = sum(
        conv_width * conv_len * conv_dtype
        + state_heads * value_dim * key_dim * state_dtype
        for (
            conv_width,
            conv_len,
            conv_dtype,
            state_heads,
            value_dim,
            key_dim,
            state_dtype,
        ) in case["recurrent"]
    )
    ratio = mamba_ratio(case)
    rest_gib = case["available"] / GIB - case["pre"] / GIB * (
        1 - case["mem_fraction"]
    )
    if case.get("multimodal", False):
        rest_gib -= 100 / 1024  # mm_runtime_reservation_gb, default transport
    mamba = case["max_mamba"]
    draft = case["draft_tokens"]
    if slot:
        if not mamba:
            if not case["radix"] and case["max_requests"]:
                mamba = case["max_requests"]
            else:
                budget = (
                    rest_gib
                    * case["mamba_full_ratio"]
                    / (1 + case["mamba_full_ratio"])
                    * GIB
                )
                if draft:
                    mamba = math.floor(
                        (budget - slot * (1 + draft))
                        / (slot * (1 + draft / ratio))
                    )
                else:
                    mamba = math.floor((budget - slot) / slot)
        capped = min(case["max_requests"], mamba // ratio)
        # SGLang reserves slot * (capped + 1) * draft. Deviation: QVAC Grid
        # reserves no padding row, which its verify never addresses, so its
        # KV budget is one row's draft scratch larger.
        upstream_scratch = slot * (capped + 1) * draft
        scratch = upstream_scratch - slot * draft
        rest_gib -= scratch / GIB
        rest_gib -= (mamba + 1) * slot / GIB
    else:
        scratch = 0
    available_pool_bytes = int(rest_gib * GIB)
    profiled = available_pool_bytes // cell
    profiled = profiled // case["page"] * case["page"]
    tokens = profiled
    if case["max_tokens"]:
        tokens = min(tokens, case["max_tokens"])
        tokens = tokens // case["page"] * case["page"]
    estimated = max(min(int(tokens / case["context"] * 512), 4096), 2048)
    requests = min(case["max_requests"] or estimated, tokens // 2)
    if slot:
        requests = min(requests, mamba // ratio)
    return {
        "kv_cell_bytes": cell,
        "recurrent_slot_bytes": slot,
        "mamba_ratio": ratio,
        "max_mamba_cache_size": mamba,
        "speculative_scratch_bytes": scratch,
        "available_pool_bytes": available_pool_bytes,
        "profiled_token_capacity": profiled,
        "max_total_tokens": tokens,
        "max_running_requests": requests,
    }


def check_native(executable: str) -> None:
    output = subprocess.run(
        [executable, "--emit"], check=True, text=True, capture_output=True
    ).stdout
    native = {row["case"]: row for row in map(json.loads, output.splitlines())}
    expected = {name: solve(case) for name, case in cases().items()}
    if set(native) != set(expected):
        raise SystemExit(
            f"native cases {sorted(native)} != reference cases {sorted(expected)}"
        )
    for name, fields in expected.items():
        for key, value in fields.items():
            if native[name].get(key) != value:
                raise SystemExit(
                    f"{name}.{key}: native={native[name].get(key)} upstream={value}"
                )
    print(f"cases={len(expected)}")
    print("status=match")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check-native")
    args = parser.parse_args()
    if args.check_native:
        check_native(args.check_native)
    else:
        print(json.dumps({name: solve(case) for name, case in cases().items()}, indent=2))


if __name__ == "__main__":
    main()
