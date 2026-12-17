#!/usr/bin/env python3
"""Compare graph maximum resolution with the new-pin memory hook, CPU only."""
from __future__ import annotations

import ast
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
sys.path.append(str(Path(__file__).resolve().parents[2] / "tools"))
from sglang_commit import SGLANG_COMMIT  # noqa: E402

PIN = SGLANG_COMMIT


def source_tree(root, path):
    return ast.parse(subprocess.check_output(["git", "-C", root, "show", f"{PIN}:{path}"]))


def main():
    root = os.environ.get("QVAC_GRID_TEST_UPSTREAM_SOURCE")
    if not root or not Path(root).is_dir():
        print("QVAC_GRID_TEST_SKIPPED: set QVAC_GRID_TEST_UPSTREAM_SOURCE")
        return 0
    prefix = "python/sglang/srt/arg_groups/"
    tree = source_tree(root, prefix + "memory_hook.py")
    hook = next(n for n in tree.body
                if isinstance(n, ast.FunctionDef) and n.name == "handle_gpu_memory_settings")
    # Execute the original condition and CUDA bucket materialization unchanged.
    # Hardware tiers are inputs here, so no CUDA/platform probing is imported.
    clamp = next(n for n in hook.body if isinstance(n, ast.If)
                 and any(isinstance(v, ast.Name) and v.id == "decode_max_bs_is_default"
                         for v in ast.walk(n.test)))
    materialize = next(n for n in hook.body if isinstance(n, ast.If)
                       and ast.unparse(n.test) == "cfg.device != 'cpu'")
    program = compile(ast.Module(body=[clamp, materialize], type_ignores=[]),
                      prefix + "memory_hook.py", "exec")
    graph_tree = source_tree(root, prefix + "cuda_graph_hook.py")
    generator = next(n for n in graph_tree.body if isinstance(n, ast.FunctionDef)
                     and n.name == "generate_decode_cuda_graph_batch_sizes")
    namespace = {"Any": object, "resolving_view": lambda args: args}
    exec(compile(ast.Module(body=[generator], type_ignores=[]),
                 prefix + "cuda_graph_hook.py", "exec"), namespace)
    output = subprocess.check_output([sys.argv[1], "--dump-defaults"], text=True)
    expected = []
    for line in output.splitlines():
        hardware, running, configured, actual = json.loads(line)
        graph = SimpleNamespace(max_bs=hardware,
            bs=[int(v) for v in configured.split(",")] if configured else None)
        cfg = SimpleNamespace(max_running_requests=running or None, device="cuda",
                              disable_cuda_graph_padding=False, speculative_algorithm=None)
        namespace.update(cfg=cfg, server_args=cfg, decode_cuda_graph_config=graph,
                         decode_max_bs_is_default=True)
        exec(program, namespace)
        expected.append([hardware, running, configured, graph.max_bs])
        if actual != graph.max_bs:
            raise AssertionError((hardware, running, configured, actual, graph.max_bs))
    assert len(expected) == 126, "incomplete defaults sweep"
    if len(sys.argv) > 2:
        evidence = Path(sys.argv[2])
        evidence.mkdir(parents=True, exist_ok=True)
        (evidence / "native.jsonl").write_text(output)
        (evidence / "upstream.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in expected))
    print(f"{len(expected)}/{len(expected)} graph maxima match upstream {PIN}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
