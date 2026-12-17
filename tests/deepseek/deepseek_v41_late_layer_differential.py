"""Compare the actual pinned whole-extend/tail helpers, without CUDA/imports."""
import ast
import hashlib
import itertools
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from typing import Optional
sys.path.append(str(Path(__file__).resolve().parents[2] / "tools"))
from sglang_commit import SGLANG_COMMIT  # noqa: E402

PIN = SGLANG_COMMIT

def main():
    source = os.environ.get("QVAC_GRID_TEST_UPSTREAM_SOURCE")
    if not source: return 77
    namespace = dict(List=list, Optional=Optional, ForwardBatch=object,
                     CaptureHiddenMode=SimpleNamespace(FULL=1))
    hashes = {}
    for path, functions in [
        ("python/sglang/srt/layers/attention/deepseek_v4_backend.py",
         {"_late_layer_whole_extend", "late_layer_whole_extend"}),
        ("python/sglang/kernels/ops/attention/dsv4/attn_metadata_kernels.py",
         {"late_layer_tail_lens"}),
    ]:
        raw = subprocess.check_output(["git", "-C", source, "show", PIN + ":" + path])
        hashes[path] = hashlib.sha256(raw).hexdigest()
        nodes = [node for node in ast.parse(raw).body if isinstance(node, ast.FunctionDef) and node.name in functions]
        assert len(nodes) == len(functions)
        exec(compile(ast.Module(body=nodes, type_ignores=[]), path, "exec"), namespace)
    cases = []
    for full, dspark, lengths in itertools.product([0, 1], [0, 1],
            [[1], [127], [128], [129], [2048], [2048, 256], [1, 129, 2048]]):
        patterns = [None, [0] * len(lengths), list(lengths), [max(0, n - 1) for n in lengths]]
        if len(lengths) > 1: patterns.append([0] + lengths[1:])
        for starts in patterns:
            batch = SimpleNamespace(extend_seq_lens_cpu=lengths, return_logprob=starts is not None,
                extend_logprob_start_lens_cpu=starts, capture_hidden_mode=full)
            whole = namespace["late_layer_whole_extend"](batch, dspark=bool(dspark))
            tail = namespace["late_layer_tail_lens"](lengths, 128, whole)
            line = [full, dspark, int(starts is not None), len(lengths), *lengths, *(starts or [])]
            cases.append((" ".join(map(str, line)), list(map(int, whole or [])), tail))
    result = subprocess.run([sys.argv[1], "--probe"], input="\n".join(row[0] for row in cases) + "\n",
        text=True, capture_output=True, check=True)
    lines = result.stdout.splitlines(); assert len(lines) == len(cases)
    for output, case in zip(lines, cases):
        flags, tail = output.split("|")
        assert list(map(int, flags.split())) == case[1] and list(map(int, tail.split())) == case[2], (case, output)
    print(f"FULL x DSpark x prompt-logprob/tail pinned differential PASS: {len(cases)} cases; source hashes {hashes}")

if __name__ == "__main__": sys.exit(main())
