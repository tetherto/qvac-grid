#!/usr/bin/env python3
"""Convert an SGLang --debug-tensor-dump-output-folder run into fixtures.

Development/CI tool. The server's TensorDumper writes one Pass<N>.pt per forward
pass: a dict from module
name (checkpoint-style, e.g. model.layers.3.self_attn) to that module's output
tensor or tensor list. This tool writes, per pass,

  <out>/pass<N>.safetensors   every tensor, readable by the native
                              safetensors loader (list outputs get a
                              ".<index>" suffix)
  <out>/index.json            per tensor: pass, name, shape, dtype, SHA-256
                              of the raw bytes, fp32 sum / abs-mean / L2,
                              first values

index.json is small enough to commit as evidence; the .safetensors files stay
next to the run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import torch
from safetensors.torch import save_file


def flatten(value, name: str, out: dict[str, torch.Tensor]) -> None:
    if isinstance(value, torch.Tensor):
        out[name] = value
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            flatten(item, f"{name}.{index}", out)


def describe(tensor: torch.Tensor) -> dict:
    contiguous = tensor.detach().contiguous().cpu()
    raw = contiguous.view(torch.uint8) if contiguous.numel() else contiguous
    as_float = contiguous.float() if contiguous.is_floating_point() else contiguous.double()
    return {
        "shape": list(contiguous.shape),
        "dtype": str(contiguous.dtype).removeprefix("torch."),
        "sha256": hashlib.sha256(raw.numpy().tobytes()).hexdigest(),
        "sum": float(as_float.sum()) if contiguous.numel() else 0.0,
        "abs_mean": float(as_float.abs().mean()) if contiguous.numel() else 0.0,
        "l2": float(as_float.norm()) if contiguous.numel() else 0.0,
        "head": [float(v) for v in as_float.flatten()[:8]],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dump_dir", type=Path,
                        help="the TP*_PP*_Rank*_pid* directory upstream wrote")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    passes = sorted(args.dump_dir.glob("Pass*.pt"),
                    key=lambda p: int(re.sub(r"\D", "", p.stem)))
    if not passes:
        raise SystemExit(f"no Pass*.pt files under {args.dump_dir}")
    args.output.mkdir(parents=True, exist_ok=True)
    index = {"source": str(args.dump_dir), "passes": []}
    for path in passes:
        number = int(re.sub(r"\D", "", path.stem))
        dump = torch.load(path, map_location="cpu", weights_only=False)
        tensors: dict[str, torch.Tensor] = {}
        for name, value in dump.items():
            flatten(value, name, tensors)
        save_file({k: v.contiguous() for k, v in tensors.items()},
                  str(args.output / f"pass{number}.safetensors"))
        index["passes"].append({
            "pass": number,
            "tensors": {name: describe(t) for name, t in tensors.items()},
        })
        print(f"pass {number}: {len(tensors)} tensors")
    (args.output / "index.json").write_text(json.dumps(index, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
