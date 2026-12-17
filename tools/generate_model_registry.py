#!/usr/bin/env python3
"""Generate the model registry from an SGLang source checkout.

This is a release-time tool. Production C++ reads only the generated JSON and
never imports Python modules or scans a source checkout.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path
import subprocess
import sys
sys.path.append(str(Path(__file__).resolve().parents[1] / "tools"))
from sglang_commit import SGLANG_COMMIT  # noqa: E402


PINNED_COMMIT = SGLANG_COMMIT
DRAFT_MARKERS = ("nextn", "eagle", "mtp", "draft")
EXCLUDED_MARKERS = (
    "audio",
    "speech",
    "whisper",
    "video",
    "omni",
    "embedding",
    "embedder",
    "classification",
    "reward",
    "rerank",
    "encoder",
    "bert",
    "roberta",
    "clip",
    "bge",
    "jina",
)
IMAGE_MARKERS = (
    "vision",
    "visual",
    "_vl",
    "vlm",
    "ocr",
    "image",
    "llava",
    "pixtral",
    "janus",
    "internvl",
    "minicpmv",
    "mllama",
    "phi3v",
    "molmo",
    "conditionalgeneration",
    "multimodality",
)


def entry_names(value: ast.expr) -> list[str]:
    if isinstance(value, ast.Name):
        return [value.id]
    if isinstance(value, (ast.List, ast.Tuple)):
        result = []
        for item in value.elts:
            if not isinstance(item, ast.Name):
                raise ValueError("EntryClass contains a non-name expression")
            result.append(item.id)
        return result
    raise ValueError("EntryClass is not a class name or list of class names")


def capability(module: str, architecture: str) -> str:
    name = f"{module}.{architecture}".lower()
    if any(marker in name for marker in DRAFT_MARKERS):
        return "draft"
    if any(marker in name for marker in EXCLUDED_MARKERS):
        return "excluded"
    if any(marker in name for marker in IMAGE_MARKERS):
        return "still_image_or_ocr"
    return "text_generation"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--upstream-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--upstream-commit", default=PINNED_COMMIT)
    parser.add_argument(
        "--complete-aot-architecture",
        action="append",
        default=["Qwen4ExpForConditionalGeneration"],
    )
    parser.add_argument(
        "--aot-manifest-id", default="qwen4-exp-fp8-nvfp4-sm90-tp2-v1"
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    actual_commit = subprocess.run(
        ["git", "-C", str(args.upstream_root), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if actual_commit != args.upstream_commit or actual_commit != PINNED_COMMIT:
        raise RuntimeError(
            f"upstream checkout is {actual_commit}, expected {PINNED_COMMIT}"
        )

    models = args.upstream_root / "python" / "sglang" / "srt" / "models"
    entries: dict[str, dict[str, object]] = {}
    for path in sorted(models.glob("*.py")):
        tree = ast.parse(path.read_text(), filename=str(path))
        names: list[str] = []
        for node in tree.body:
            if not isinstance(node, (ast.Assign, ast.AnnAssign)):
                continue
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if not any(isinstance(target, ast.Name) and target.id == "EntryClass" for target in targets):
                continue
            value = node.value
            if value is not None:
                names = entry_names(value)
        if not names:
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        module = f"sglang.srt.models.{path.stem}"
        for architecture in names:
            if architecture in entries:
                raise RuntimeError(f"duplicate architecture: {architecture}")
            kind = capability(path.stem, architecture)
            complete = architecture in args.complete_aot_architecture
            entries[architecture] = {
                "architecture": architecture,
                "upstream_module": module,
                "capability": kind,
                "native_status": (
                    "complete"
                    if complete
                    else "excluded" if kind == "excluded" else "missing_aot_manifest"
                ),
                "aot_manifest_id": args.aot_manifest_id if complete else "",
                "source_sha256": digest,
            }

    # configs/deepseek_v41.py normalizes this checkpoint architecture to V4.
    # Preserve the public checkpoint name in our registry; model-owned config
    # normalization performs the aliasing, never shared runtime dispatch.
    v41_complete = "DeepseekV41ForCausalLM" in args.complete_aot_architecture
    entries["DeepseekV41ForCausalLM"] = dict(
        entries["DeepseekV4ForCausalLM"],
        architecture="DeepseekV41ForCausalLM",
        native_status="complete" if v41_complete else "missing_aot_manifest",
        aot_manifest_id=args.aot_manifest_id if v41_complete else "",
    )

    payload = {
        "format_version": 1,
        "upstream_commit": actual_commit,
        "upstream_version": "source-" + args.upstream_commit[:9],
        "generator": "tools/generate_model_registry.py",
        "entry_count": len(entries),
        "entries": [entries[name] for name in sorted(entries)],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(f"wrote {len(entries)} entries to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
