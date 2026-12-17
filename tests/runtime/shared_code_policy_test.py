#!/usr/bin/env python3
"""Shared code names no model.

AGENTS.md §2-3: every model uses the same shared components and
specializes only in its own classes (src/models/<family>/ and
include/qvac_grid/models/<family>/). This test strips comments from every other source file
under src/ and include/qvac_grid/ and counts identifiers and strings that
name a model family (including GLM and families not yet served). A count must equal the
pending entry in shared_code_policy.json: a new file or a higher count
fails, and a lower count fails until the entry is lowered, so each removal
is recorded.

The policy's "registries" are the tables that bind architecture and parser
names to classes. They name models as data, not in branches, and are not
counted; each must exist and give its reason.
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
POLICY = Path(__file__).with_name("shared_code_policy.json")
# DSpark is a speculative algorithm (SpeculativeAlgorithm.DSPARK), so "dspark"
# is not a model name; the dspark_* files are DeepSeek V4's draft model.
MODEL_NAME = re.compile(
    r"\b(?:\w*(?:qwen|deepseek|dsv[34]|glm|llama|mistral|mixtral|gemma|falcon|"
    r"baichuan|internlm|minicpm|olmo|granite|dbrx|jamba|nemotron|exaone|"
    r"grok|kimi|cohere|starcoder|smollm)\w*|"
    r"(?:phi|opt|yi)(?:[0-9_]|For|Model)\w*)\b", re.IGNORECASE)
# Exact shared algorithm/component names, never whole-file exemptions.
# DeepGemmAot and cublasGemmAlgo_t only happen to contain "gemma".
UPSTREAM_COMPONENTS = {
    "DeepseekScalingRotaryEmbedding", "deepseek_yarn", "llama3",
    "mrope_interleaved_glm", "GemmaRmsNorm", "gemma_rms_norm",
    "prepare_gemma_weight", "gemma_weight", "gemma_weight_",
    "gemma_rmsnorm", "gemma_rmsnorm_", "flashinfer_gemma_",
    "DeepGemmAot", "cublasGemmAlgo_t",
    # The shared pool configurator class.
    "DSV4PoolConfigurator",
}
SOURCES = {".cpp", ".h", ".hpp", ".cu", ".cuh"}


def strip_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", " ", text, flags=re.DOTALL)
    return re.sub(r"//[^\n]*", " ", text)


def model_family_file(path: Path) -> bool:
    relative = path.relative_to(ROOT)
    return (relative.parts[:2] == ("src", "models")
            or relative.parts[:3] == ("include", "qvac_grid", "models"))


def model_names(text: str) -> list[str]:
    return [hit for hit in MODEL_NAME.findall(strip_comments(text))
            if hit not in UPSTREAM_COMPONENTS]


def counts(registries: set[str]) -> dict[str, int]:
    result = {}
    for directory in ("src", "include/qvac_grid"):
        for path in sorted((ROOT / directory).rglob("*")):
            if path.suffix not in SOURCES or model_family_file(path):
                continue
            if str(path.relative_to(ROOT)) in registries:
                continue
            hits = model_names(path.read_text(errors="replace"))
            if hits:
                result[str(path.relative_to(ROOT))] = len(hits)
    return result


def main() -> int:
    # A family filename or a nested directory called models must not hide
    # model code in a shared component.
    for name, expected in {
        "src/models/qwen4_exp/qwen_generation.cpp": True,
        "include/qvac_grid/models/qwen3_5/qwen3_5_model.h": True,
        "src/model_executor/qwen_generation.cpp": False,
        "include/qvac_grid/qwen_generation.h": False,
        "src/layers/models/qwen_layer.cpp": False,
        "include/qvac_grid/layers/models/qwen_layer.h": False,
        "src/models/deepseek_v4/deepseek_v4_cuda_graph.cpp": True,
        "src/speculative/dspark_worker.cpp": False,
        "src/models/glm5_next/glm5_next_model.cpp": True,
        "include/qvac_grid/models/qwen3_vl/qwen3_vl_memory.h": True,
        "src/layers/models/glm_layer.cpp": False,
        "include/qvac_grid/glm5_next_runtime.h": False,
    }.items():
        if model_family_file(ROOT / name) != expected:
            print(f"FAIL model-family path exemption: {name}")
            return 1
    # Guard both identifiers and string dispatch, and keep exact shared
    # algorithm exceptions from hiding a neighbouring model branch.
    for source, expected in {
        'Glm5NextModel model; if (name == "GLM-5.3-Flash") {}': 2,
        'LlamaForCausalLM a; MistralModel b; GemmaModel c; Phi3Model d;': 4,
        'OPTForCausalLM a; YiModel b;': 2,
        'DSV3Model a; QwenModel b; DeepseekV41Model c;': 3,
        'if (mrope_interleaved_glm && is_glm_model) {}': 1,
        'GemmaRmsNorm norm; GemmaForCausalLM model;': 1,
        'DeepGemmAot ops; cublasGemmAlgo_t algo; optional opt; nearbyint(x);': 0,
        '// Glm5NextModel\n/* LlamaModel */ int model;': 0,
        'DSparkWorker worker; ModelOptFp4Linear layer;': 0,
        **{name: 0 for name in UPSTREAM_COMPONENTS},
    }.items():
        if len(model_names(source)) != expected:
            print(f"FAIL model-name policy coverage: {source}")
            return 1
    policy = json.loads(POLICY.read_text())
    pending = {name: entry["count"] for name, entry in policy["pending"].items()}
    registries = policy.get("registries", {})
    found = counts(set(registries))
    failures = []
    for name, reason in sorted(registries.items()):
        if not (ROOT / name).is_file():
            failures.append(f"{name}: listed registry does not exist")
        elif not reason:
            failures.append(f"{name}: registry entry gives no reason")
    for name, count in sorted(found.items()):
        expected = pending.get(name)
        if expected is None:
            sample = Counter(model_names((ROOT / name).read_text()))
            failures.append(f"{name}: {count} model names in shared code "
                            f"({', '.join(w for w, _ in sample.most_common(5))})")
        elif count != expected:
            failures.append(f"{name}: {count} model names, pending entry says {expected}"
                            + (" (lower the entry)" if count < expected else ""))
    for name in sorted(set(pending) - set(found)):
        failures.append(f"{name}: no model names left; remove its pending entry")
    for failure in failures:
        print("FAIL", failure)
    print(f"shared code: {sum(found.values())} pending model names in {len(found)} files")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
