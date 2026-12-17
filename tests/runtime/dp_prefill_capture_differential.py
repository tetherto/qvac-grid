"""Unchanged DP table construction from SGLang's capture_prepare vs the native runner."""
import ast
from enum import IntEnum, auto
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace as NS


def main():
    root = os.environ.get("QVAC_GRID_TEST_UPSTREAM_SOURCE")
    if not root:
        print("SKIP: QVAC_GRID_TEST_UPSTREAM_SOURCE is not set")
        return 77
    srt = Path(root) / "python/sglang/srt"
    paths = {
        "model_executor/runner/prefill_cuda_graph_runner.py": "f49d8d10de8f79581de5f8b578a832965520bab69454af9c6b7ccad2a00dbc9d",
        "layers/dp_attention.py": "cdd40bddc6709329e0ce1d9583d5c1f6a427744d4a21a2a95742a326ea5f58ea",
    }
    for path, digest in paths.items():
        if not (srt / path).is_file():
            print("SKIP: missing T source " + path)
            return 77
        assert hashlib.sha256((srt / path).read_bytes()).hexdigest() == digest, path
    try:
        import torch
    except ImportError:
        print("SKIP: CPU torch is unavailable")
        return 77
    tree = ast.parse((srt / next(iter(paths))).read_text())
    cls = next(n for n in tree.body if getattr(n, "name", "") == "PrefillCudaGraphRunner")
    method = next(n for n in cls.body if getattr(n, "name", "") == "capture_prepare")
    # Execute the two complete top-level branches; leave CUDA buffer
    # allocation and model warmup to the registered loaded-model GPU test.
    blocks = [n for n in method.body if isinstance(n, ast.If) and ast.unparse(n.test) in
              ("self.require_mlp_tp_gather", "global_num_tokens_cpu is not None")]
    assert len(blocks) == 2
    code = compile(ast.Module(body=blocks, type_ignores=[]), "T capture_prepare", "exec")
    from dp_attention_foundation_differential import extract
    scope = dict(IntEnum=IntEnum, auto=auto, torch=torch, _USE_ROCM700A_WA=False)
    extract(srt / "layers/dp_attention.py", {"DpPaddingMode", "get_dp_local_info"}, scope)
    inputs, expected = [], []
    for tp, dp in ((1, 1), (2, 1), (4, 1), (2, 2), (4, 2), (4, 4), (8, 2), (8, 4), (8, 8)):
        for rank in range(tp):
            for rows in (4, 8, 16, 64):
                env = dict(torch=torch, self=NS(require_mlp_tp_gather=dp > 1,
                           require_attn_tp_gather=False, num_dp_ranks=dp, device="cpu"), num_tokens=rows)
                exec(code, env)
                counts = env["global_num_tokens_cpu"]
                scope["dp_slot_in"] = lambda counts: rank // (tp // dp)
                batch = NS(global_num_tokens_gpu=env["global_num_tokens_gpu"],
                           dp_local_start_pos=None, dp_local_num_tokens=None)
                start, local = scope["get_dp_local_info"](batch) if dp > 1 else (None, None)
                def values(t):
                    return t.flatten().tolist() if t is not None else None
                expected.append(dict(counts=counts, gpu=values(env["global_num_tokens_gpu"]),
                    logprob_gpu=values(env["global_num_tokens_for_logprob_gpu"]),
                    buffer=env["global_dp_buffer_len"] or 0,
                    padding=int(scope["DpPaddingMode"].get_default_mode_in_cuda_graph()) if dp > 1 else None,
                    start=values(start), local=values(local)))
                inputs.append(dict(tp=tp, dp=dp, rank=rank, rows=rows))
    run = subprocess.run([sys.argv[1], "--prefill-capture"],
                         input="\n".join(map(json.dumps, inputs)) + "\n",
                         text=True, capture_output=True, check=True)
    actual = list(map(json.loads, run.stdout.splitlines()))
    assert len(actual) == len(expected)
    for case, native, upstream in zip(inputs, actual, expected):
        assert native == upstream, (case, native, upstream)
    print(f"PASS: {len(actual)} T prefill capture DP counts, offsets and padding cases")
    return 0


if __name__ == "__main__":
    sys.exit(main())
