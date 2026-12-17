"""Upstream sampling.argmax and renorm distributions, eager and changed-input graphs."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import shutil


def main():
    venv = os.environ.get("QVAC_GRID_TEST_UPSTREAM_VENV")
    python = str(Path(venv, "bin/python")) if venv else None
    manifest = os.environ.get("QVAC_GRID_TEST_QWEN3_5_MANIFEST")
    scratch = os.environ.get("TMPDIR")
    if not python or not manifest or not scratch:
        print("QVAC_GRID_TEST_SKIPPED: upstream venv/Qwen3.5 manifest/TMPDIR missing")
        return 77
    if Path(sys.prefix).resolve() != Path(venv).resolve():
        return subprocess.run([python, __file__, sys.argv[1]]).returncode
    import torch
    import sglang
    import flashinfer
    import importlib.metadata
    from safetensors.torch import save_file
    from sglang.kernels.ops.sampling import argmax
    from sglang.srt.layers import sampling_renorm as renorm
    from types import SimpleNamespace as NS
    from unittest.mock import patch
    if not torch.cuda.is_available():
        return 77
    assert importlib.metadata.version("flashinfer-python") == "0.7.4"
    root = Path(sglang.__file__).parent
    hashes = {p: hashlib.sha256((root / p).read_bytes()).hexdigest() for p in
              ["kernels/ops/sampling/argmax_jit.py", "kernels/ops/sampling/__init__.py",
               "srt/layers/sampling_renorm.py", "kernels/jit/csrc/sampling/argmax.cuh"]}
    source = os.environ.get("QVAC_GRID_TEST_UPSTREAM_SOURCE")
    if not source:
        return 77
    for p, digest in hashes.items():
        expected = Path(source) / "python/sglang" / p
        assert hashlib.sha256(expected.read_bytes()).hexdigest() == digest
    print(json.dumps(dict(source_sha256=hashes)), flush=True)
    tensors, cases = {}, []
    torch.manual_seed(731)
    for dtype in [torch.float32, torch.float16, torch.bfloat16]:
        for rows, cols, stride, offset, pad in [(0, 4096, 1, 0, 0), (1, 4096, 1, 0, 0),
                (4, 65536, 1, 0, 0), (65, 4096, 1, 0, 0), (385, 4096, 1, 0, 0),
                (4, 4095, 1, 0, 0), (4, 4096, 2, 0, 0),
                (4, 4096, 1, 1, 7), (4, 4096, 1, 0, 1)]:
            name = str(len(cases))
            cases.append(dict(name=name, kind="argmax", rows=rows, cols=cols,
                stride=stride, offset=offset, tp_size=1, deterministic=False))
            for i in range(3):
                storage = torch.randn(rows, cols * stride + pad, device="cuda", dtype=dtype)
                x = storage[:, offset:offset + cols * stride:stride]
                if rows:
                    x[:, i + 2] = 100
                    x[:, -2] = 100  # ties
                    x[0] = float("-inf")
                    if rows > 1:
                        x[1, 0] = float("nan")
                        x[1, 10] = float("inf")
                    if rows > 2:
                        x[2] = float("nan")
                tensors[f"{name}.{i}.x"] = storage.cpu()
                tensors[f"{name}.{i}.expected"] = argmax(x).cpu()
    for kind in ["top_k", "top_p", "joint"]:
        for tp, deterministic in [(1, False), (2, False), (1, True)]:
            for rows, cols in [(4, 4096), (65, 65536)]:
                name = str(len(cases))
                cases.append(dict(name=name, kind=kind, rows=rows, cols=cols, stride=1,
                    offset=0, tp_size=tp, deterministic=deterministic))
                ks = torch.tensor(([1, 7, 40, cols] * rows)[:rows], device="cuda", dtype=torch.int32)
                ps = torch.tensor(([.5, .9, 1., .05] * rows)[:rows], device="cuda")
                tensors[f"{name}.ks"], tensors[f"{name}.ps"] = ks.cpu(), ps.cpu()
                with patch.object(renorm, "get_parallel", return_value=NS(tp_size=tp)), \
                     patch.object(renorm, "get_exec", return_value=NS(deterministic=NS(
                         enable_deterministic_inference=deterministic))):
                    assert renorm.renorm_deterministic() == (tp > 1 or deterministic)
                    def run_renorm(x):
                        if kind == "top_k":
                            return renorm.top_k_renorm_prob(x, ks)
                        if kind == "top_p":
                            return renorm.top_p_renorm_prob(x, ps)
                        return renorm.top_k_renorm_prob(renorm.top_p_renorm_prob(x, ps), ks)
                    for i in range(3):
                        x = torch.softmax(torch.randn(rows, cols, device="cuda") * (2 + i), -1)
                        expected = run_renorm(x)
                        tensors[f"{name}.{i}.x"] = x.cpu()
                        tensors[f"{name}.{i}.expected"] = expected.cpu()
                        if not (tp > 1 or deterministic):
                            # Fast AIR's float histogram may move the cutoff,
                            # especially at p=1. Measure the reference's own
                            # envelope for these exact inputs; no main-relative
                            # allowance.
                            lower, upper = expected.clone(), expected.clone()
                            spread = torch.zeros(rows, device="cuda")
                            graph = torch.cuda.CUDAGraph()
                            with torch.cuda.graph(graph):
                                graph_out = run_renorm(x)
                            for _ in range(16):
                                repeat = run_renorm(x)
                                graph.replay()
                                for observation in (repeat, graph_out):
                                    lower = torch.minimum(lower, observation)
                                    upper = torch.maximum(upper, observation)
                                    spread = torch.maximum(spread, (observation - expected).abs().sum(1))
                            tensors[f"{name}.{i}.lower"] = lower.cpu()
                            tensors[f"{name}.{i}.upper"] = upper.cpu()
                            tensors[f"{name}.{i}.spread"] = spread.cpu()
                            print(name, i, "T-repeat-envelope", "eager+graph-repeats", 32,
                                "max-row-L1", spread.max().item(), flush=True)
    directory = tempfile.mkdtemp(dir=scratch, prefix="T-sampling-")
    p = Path(directory)
    save_file(tensors, str(p / "model.safetensors"))
    (p / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": {name: "model.safetensors" for name in tensors}}))
    (p / "cases.json").write_text(json.dumps(cases))
    rc = subprocess.run([sys.argv[1], directory, manifest]).returncode
    if rc:
        print("Retained target sampling fixture:", directory, flush=True)
    else:
        shutil.rmtree(directory)
    return rc


if __name__ == "__main__":
    sys.exit(main())
