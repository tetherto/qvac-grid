#!/usr/bin/env python3
"""Run original pinned sampling code on CPU, comparing production ATen filtering.

The random draw is intercepted to capture the exact weights and token permutation
fed to it; this checks distributions without Monte Carlo noise. Seeded kernel
execution is covered by the existing GPU sampler differential, not this test.
"""
import ast
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from typing import Any, Dict, List, Optional
from unittest.mock import patch
sys.path.append(str(Path(__file__).resolve().parents[2] / "tools"))
from sglang_commit import SGLANG_COMMIT  # noqa: E402

PIN = SGLANG_COMMIT


def main():
    root = os.environ.get("QVAC_GRID_TEST_UPSTREAM_SOURCE")
    if not root or not Path(root).is_dir():
        print("QVAC_GRID_TEST_SKIPPED: set QVAC_GRID_TEST_UPSTREAM_SOURCE")
        return 0
    try:
        import torch
    except ImportError:
        print("QVAC_GRID_TEST_SKIPPED: CPU PyTorch is required")
        return 0
    torch.set_num_threads(1)
    revision = subprocess.check_output(["git", "-C", root, "rev-parse", "HEAD"], text=True).strip()
    if revision != PIN:
        raise RuntimeError(f"expected {PIN}, got {revision}")
    hashes = {}

    def source(relative):
        raw = subprocess.check_output(["git", "-C", root, "show", f"{PIN}:{relative}"])
        if (Path(root) / relative).read_bytes() != raw:
            raise RuntimeError(f"modified reference: {relative}")
        hashes[relative] = hashlib.sha256(raw).hexdigest()
        return ast.parse(raw)

    sampler_path = "python/sglang/srt/layers/sampler.py"
    tree = source(sampler_path)
    name = "top_k_top_p_min_p_sampling_from_probs_torch"
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    ns = dict(torch=torch, Optional=Optional)
    exec(compile(ast.Module(body=[function], type_ignores=[]), sampler_path, "exec"), ns)
    batch_path = "python/sglang/srt/sampling/sampling_batch_info.py"
    batch_tree = source(batch_path)
    factory = next(n for n in ast.walk(batch_tree) if isinstance(n, ast.FunctionDef)
                   and n.name == "from_schedule_batch")
    # from_schedule_batch takes max_top_k from **_top_k_flags([...top_k for r in reqs]).
    flags_call = next(n.value for n in ast.walk(factory) if isinstance(n, ast.keyword)
                      and n.arg is None and isinstance(n.value, ast.Call)
                      and ast.unparse(n.value.func) == "_top_k_flags")
    flags = next(n for n in batch_tree.body if isinstance(n, ast.FunctionDef)
                 and n.name == "_top_k_flags")
    bound_ns = dict(TOP_K_ALL=1 << 30, Any=Any, Dict=Dict, List=List)
    exec(compile(ast.Module(body=[flags], type_ignores=[]), batch_path, "exec"), bound_ns)
    bound_code = compile(ast.Expression(body=flags_call), batch_path, "eval")
    host_cases = [[], [1], [1, 7, 3], [0, 7], [-1], [1 << 30], [7, 1 << 30],
                  [(1 << 30) - 1], [19, 2], [2, 19, 3]]
    wire = []
    expected_host = []
    for ks in host_cases:
        reqs = [SimpleNamespace(sampling_params=SimpleNamespace(top_k=k)) for k in ks]
        bound = eval(bound_code, dict(bound_ns, reqs=reqs))["max_top_k"]
        expected_host.append(-1 if bound is None else bound)
        wire.append("H " + str(len(ks)) + " " + " ".join(map(str, ks)))

    cases = []
    rng = torch.Generator().manual_seed(41652225)
    for vocab in (7, 32, 257):
        for ties in (False, True):
            probs = torch.rand((3, vocab), generator=rng)
            if ties:
                probs = (probs * 4).floor() + 1
            probs /= probs.sum(-1, keepdim=True)
            for ks in ([1, 2, 4], [1, 1 << 30, 4], [vocab, vocab, vocab]):
                bound = None if max(ks) == 1 << 30 else max(ks)
                # A loose bound is valid after filter_batch; no device reduction.
                for candidate_bound in {bound, None if bound is None else min(vocab, bound + 2)}:
                    for seeded, filtered, min_p in (
                            (False, False, False), (False, False, True),
                            (True, False, False), (True, False, True),
                            (False, True, False), (True, True, False)):
                        cases.append(dict(probs=probs.clone(), ks=torch.tensor(ks),
                            ps=torch.tensor([1., .8, .2]), ms=torch.tensor([.0, .1, .5]),
                            bound=candidate_bound, seeded=seeded, filtered=filtered, min_p=min_p))
    expected = []
    raw_records = []
    real_gather = torch.gather
    for case in cases:
        captured = {}

        def draw(weights, *args, **kwargs):
            captured["weights"] = weights.clone()
            return weights.argmax(-1, keepdim=True)

        def gather(tensor, dim, index, *args, **kwargs):
            if tensor.dtype == torch.int32:
                captured["indices"] = tensor.clone()
            return real_gather(tensor, dim, index, *args, **kwargs)

        ns["multinomial_with_seed"] = draw
        try:
            with patch.object(torch, "multinomial", draw), patch.object(torch, "gather", gather):
                ns[name](case["probs"], case["ks"], case["ps"], case["ms"], case["min_p"],
                         torch.ones(3, dtype=torch.int64) if case["seeded"] else None,
                         torch.ones(3, dtype=torch.int64),
                         return_filtered_probs=case["filtered"], max_top_k=case["bound"])
            expected.append(captured)
        except AssertionError:
            assert case["seeded"] and case["min_p"]
            expected.append(None)
        wire.append(" ".join(map(str, ["T", 3, case["probs"].shape[1],
            -1 if case["bound"] is None else case["bound"], int(case["seeded"]),
            int(case["filtered"]), int(case["min_p"]),
            *case["probs"].flatten().tolist(), *case["ks"].tolist(),
            *case["ps"].tolist(), *case["ms"].tolist()])))
    result = subprocess.run([sys.argv[1]], input="\n".join(wire) + "\n", text=True,
                            capture_output=True, check=True)
    lines = result.stdout.splitlines()
    assert len(lines) == len(host_cases) + len(cases), result.stdout
    assert list(map(int, lines[:len(host_cases)])) == expected_host
    for i, (case, ref, line) in enumerate(zip(cases, expected, lines[len(host_cases):])):
        native = json.loads(line)
        if ref is None:
            assert native == {"error": "seeded_min_p"}, (i, native)
        else:
            weights = torch.tensor(native["weights"], dtype=torch.float32).view(3, -1)
            if case["seeded"]:
                weights = weights.double().log()
            assert torch.equal(weights, ref["weights"]), (i, "weights")
            indices = torch.tensor(native["indices"], dtype=torch.int32).view(3, -1)
            assert torch.equal(indices, ref["indices"]), (i, "indices")
        raw_records.append(dict(input=wire[len(host_cases) + i], native=native,
                                upstream=None if ref is None else {
                                    k: v.tolist() for k, v in ref.items()}))
    summary = dict(upstream=PIN, torch=torch.__version__, source_sha256=hashes,
                   host_bound_cases=len(host_cases), filtering_cases=len(cases),
                   exact_weights_and_permutations=True)
    if len(sys.argv) > 2:
        out = Path(sys.argv[2])
        out.mkdir(parents=True, exist_ok=True)
        (out / "reference.json").write_text(json.dumps(summary, indent=2) + "\n")
        (out / "cases.json").write_text(json.dumps(raw_records) + "\n")
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
