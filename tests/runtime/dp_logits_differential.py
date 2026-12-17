"""Compact LM-head metadata vs SGLang's unchanged, hash-checked method."""
import ast
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
from types import SimpleNamespace as NS


def main():
    root = os.environ.get("QVAC_GRID_TEST_UPSTREAM_SOURCE")
    source = Path(root or "") / "python/sglang/srt/layers/logits_processor.py"
    if not root or not source.is_file():
        print("SKIP: QVAC_GRID_TEST_UPSTREAM_SOURCE is unavailable")
        return 77
    assert hashlib.sha256(source.read_bytes()).hexdigest() == "4137f309ab25b4fdc01e7224def41a0e3ec19ee5d413af18cac12ba1b1a1afe2"
    try:
        import torch
    except ImportError:
        print("SKIP: CPU torch is unavailable")
        return 77
    cls = next(n for n in ast.parse(source.read_text()).body if getattr(n, "name", None) == "LogitsMetadata")
    method = next(n for n in cls.body if getattr(n, "name", None) == "compute_dp_attention_metadata")
    scope = dict(torch=torch, get_dp_hidden_size=lambda: 3, get_dp_dtype=lambda: torch.float32,
                 get_dp_device=lambda: torch.device("cpu"))
    exec(compile(ast.Module([method], type_ignores=[]), str(source), "exec"), scope)
    inputs, expected = [], []
    rng = random.Random(11810)
    for tp in (1, 2, 4, 8):
        for dp in range(1, tp + 1):
            if tp % dp:
                continue
            for rank in range(tp):
                for host in (False, True):
                    for case in range(8):
                        counts = [rng.randrange(12) for _ in range(dp)]
                        if case % 2 == 0:
                            counts[rank // (tp // dp)] = 0
                        capacity = sum(counts) + 5
                        scope['get_parallel'] = lambda: NS(attn_dp_rank=rank // (tp // dp))
                        b = NS(global_num_tokens_for_logprob_gpu=torch.tensor(counts),
                               global_num_tokens_for_logprob_cpu=counts if host else None,
                               global_dp_buffer_len=capacity)
                        scope['compute_dp_attention_metadata'](b)
                        inputs.append(dict(tp=tp, dp=dp, rank=rank, counts=counts, host=host, capacity=capacity))
                        expected.append(dict(start=b.dp_local_start_pos.item(), count=b.dp_local_num_tokens.item(),
                                             capacity=b.gathered_buffer.shape[0]))
    result = subprocess.run([sys.argv[1]], input='\n'.join(map(json.dumps, inputs)) + '\n',
                            text=True, capture_output=True, check=True)
    actual = list(map(json.loads, result.stdout.splitlines()))
    assert len(actual) == len(expected)
    for t, a, e in zip(inputs, actual, expected):
        assert a == e, dict(test=t, native=a, upstream=e)
    print(f"T DP logits metadata exact: {len(actual)} cases; unchunked logprob/idle checks pass")
    return 0


if __name__ == '__main__':
    sys.exit(main())
