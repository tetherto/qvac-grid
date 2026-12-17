"""SGLang's gather_draft_embedding versus the native full table.

Executes the gather unchanged on the reference VocabParallelEmbedding shard
geometry (constructor prefix and _get_indices, as dp_vocab_differential.py
does), with the group's all_gather supplied on CPU. No GPU or serving runtime
is needed.
"""
import ast
import dataclasses
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace as NS

HASHES = {
    "layers/vocab_parallel_embedding.py": "b819e9841a0dbadde511f76ce433347fe55c855903daac2a23d5021c1c7ffd18",
    "speculative/dflash_dp.py": "bc7ab3ad1a004a08b4cc6f3171172cb20a2dcec9db14f6d53d1c442ec5169a15",
}


def main():
    root = os.environ.get("QVAC_GRID_TEST_UPSTREAM_SOURCE")
    srt = Path(root or "") / "python/sglang/srt"
    if not root or not all((srt / name).is_file() for name in HASHES):
        print("QVAC_GRID_TEST_SKIPPED: upstream source required")
        return 77
    try:
        import torch
    except ImportError:
        print("QVAC_GRID_TEST_SKIPPED: CPU torch required")
        return 77
    for name, sha in HASHES.items():
        assert hashlib.sha256((srt / name).read_bytes()).hexdigest() == sha, name
    path = srt / "layers/vocab_parallel_embedding.py"
    tree = ast.parse(path.read_text())
    cls = next(n for n in tree.body if getattr(n, "name", None) == "VocabParallelEmbedding")
    ctor = next(n for n in cls.body if getattr(n, "name", None) == "__init__")
    end = next(i for i, n in enumerate(ctor.body) if isinstance(n, ast.Assign) and
               any(isinstance(t, ast.Attribute) and t.attr == "embedding_dim" for t in n.targets))
    ctor.body = ctor.body[:end + 1]
    indices = next(n for n in cls.body if getattr(n, "name", None) == "_get_indices")
    cls.body = [ctor, indices]
    names = {"pad_vocab_size", "vocab_range_from_per_partition_vocab_size",
             "vocab_range_from_global_vocab_size", "VocabParallelEmbeddingShardIndices"}
    prefix = ast.parse("from __future__ import annotations").body
    selected = prefix + [n for n in tree.body if getattr(n, "name", None) in names] + [cls]

    def divide(n, d):
        assert n % d == 0
        return n // d
    parallel = None
    scope = dict(torch=NS(nn=NS(Module=object)), dataclass=dataclasses.dataclass, divide=divide,
                 DEFAULT_VOCAB_PADDING_SIZE=64, _resolve_linear_group=lambda name: name,
                 get_parallel=lambda: parallel)
    exec(compile(ast.Module(selected, type_ignores=[]), str(path), "exec"), scope)
    Embedding = scope["VocabParallelEmbedding"]

    class Unquantized:
        pass
    gather_path = srt / "speculative/dflash_dp.py"
    function = next(n for n in ast.parse(gather_path.read_text()).body
                    if getattr(n, "name", None) == "gather_draft_embedding")
    gather_scope = dict(torch=torch, nn=torch.nn, VocabParallelEmbedding=Embedding,
                        UnquantizedEmbeddingMethod=Unquantized)
    exec(compile(ast.Module(prefix + [function], type_ignores=[]), str(gather_path), "exec"),
         gather_scope)
    gather = gather_scope["gather_draft_embedding"]

    torch.set_num_threads(1)
    hidden = 3
    inputs, expected = [], []
    for tp in (1, 2, 4, 8):
        for vocab, org, padding in ((64, 64, 64), (100, 100, 64), (1016, 1000, 64), (31, 31, 1),
                                    (100, 100, 8), (1016, 1000, 8), (37, 37, 8), (130, 120, 16)):
            layers, weights = [], []
            for rank in range(tp):
                parallel = NS(tp_size=tp, tp_rank=rank, attn_tp_size=tp, attn_tp_rank=rank)
                layer = Embedding(vocab, hidden, org_num_embeddings=org, padding_size=padding)
                rows = layer.num_embeddings_padded // layer.tp_size
                layer.weight = (rank * 10000 + torch.arange(rows, dtype=torch.float).unsqueeze(1) * 10
                                + torch.arange(hidden, dtype=torch.float))
                layer.quant_method, layer.output_dtype = Unquantized(), None
                layers.append(layer)
                weights.append(layer.weight)
            for layer in layers:
                layer.tp_group = NS(all_gather=lambda weight, dim: torch.cat(weights, dim=dim))
            full = gather(layers[0])
            inputs.append(dict(tp=tp, vocab=vocab, org=org, padding=padding, hidden=hidden))
            expected.append(dict(rows=full.shape[0], values=full.long().flatten().tolist()))
    result = subprocess.run([sys.argv[1], "--table"], input="\n".join(map(json.dumps, inputs)) + "\n",
                            text=True, capture_output=True)
    if result.returncode:
        raise RuntimeError(result.stderr)
    actual = list(map(json.loads, result.stdout.splitlines()))
    assert len(actual) == len(expected), (len(actual), len(expected))
    for case, a, e in zip(inputs, actual, expected):
        assert a == e, dict(case=case, native_rows=a["rows"], upstream_rows=e["rows"])
    print(f"T gather_draft_embedding exact: {len(actual)} vocabulary layouts")
    return 0


if __name__ == "__main__":
    sys.exit(main())
