"""Attention/parent/replicated vocabulary geometry against SGLang's constructor."""
import ast
import dataclasses
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace as NS


def main():
    root = os.environ.get("QVAC_GRID_TEST_UPSTREAM_SOURCE")
    path = Path(root or "") / "python/sglang/srt/layers/vocab_parallel_embedding.py"
    if not root or not path.is_file():
        print("SKIP: QVAC_GRID_TEST_UPSTREAM_SOURCE is unavailable")
        return 77
    assert hashlib.sha256(path.read_bytes()).hexdigest() == "b819e9841a0dbadde511f76ce433347fe55c855903daac2a23d5021c1c7ffd18"
    tree = ast.parse(path.read_text())
    cls = next(n for n in tree.body if getattr(n, "name", None) == "VocabParallelEmbedding")
    ctor = next(n for n in cls.body if getattr(n, "name", None) == "__init__")
    # Execute the unchanged construction prefix through embedding_dim. Weight
    # allocation and quantization have their own full-layer differential.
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
    inputs, expected = [], []
    for tp in (1, 2, 4, 8):
        for dp in range(1, tp + 1):
            if tp % dp:
                continue
            for rank in range(tp):
                parallel = NS(tp_size=tp, tp_rank=rank, attn_tp_size=tp//dp, attn_tp_rank=rank % (tp//dp))
                for enable in (False, True):
                    for attention in (False, True):
                        for vocab, org, padding in ((64,64,64), (100,100,64), (1016,1000,64), (31,31,1)):
                            inputs.append(dict(tp=tp,dp=dp,rank=rank,enable_tp=enable,use_attn=attention,
                                               vocab=vocab,org=org,padding=padding))
                            try:
                                layer = scope["VocabParallelEmbedding"](vocab, 3, org_num_embeddings=org,
                                    padding_size=padding, enable_tp=enable, use_attn_tp_group=attention)
                                expected.append(dict(rank=parallel.attn_tp_rank if attention else rank if enable else 0,
                                    size=layer.tp_size, padded=layer.num_embeddings_padded,
                                    indices=list(dataclasses.astuple(layer.shard_indices))))
                            except (AssertionError, ValueError):
                                expected.append(dict(error=True))
    result = subprocess.run([sys.argv[1]], input='\n'.join(map(json.dumps,inputs))+'\n',
                            text=True, capture_output=True, check=True)
    actual = list(map(json.loads, result.stdout.splitlines()))
    assert len(actual) == len(expected)
    for t, a, e in zip(inputs,actual,expected):
        assert a == e, dict(test=t,native=a,upstream=e)
    print(f"T DP vocabulary geometry exact: {len(actual)} cases; embedding/head weights and lookups pass")
    return 0


if __name__ == "__main__":
    sys.exit(main())
