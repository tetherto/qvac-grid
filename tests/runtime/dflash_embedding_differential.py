"""SGLang's actual method and torch.save archives versus native startup mutation."""
import ast
import hashlib
import itertools
import json
import logging
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace as NS

SHA = "287f8ad21272e22d219b75e51472c98a571bb79029a663ee8a47e3680e02dc10"


def main():
    venv = os.environ.get("QVAC_GRID_TEST_UPSTREAM_VENV")
    python = str(Path(venv, "bin/python")) if venv else None
    if venv and Path(sys.prefix).resolve() != Path(venv).resolve():
        return subprocess.call([python, __file__, *sys.argv[1:]])
    source = os.environ.get("QVAC_GRID_TEST_UPSTREAM_SOURCE")
    if not source:
        print("QVAC_GRID_TEST_SKIPPED: upstream source required")
        return 77
    try:
        import torch
    except ImportError:
        print("QVAC_GRID_TEST_SKIPPED: target torch required")
        return 77
    gpu = "--gpu" in sys.argv
    if gpu and not torch.cuda.is_available():
        print("QVAC_GRID_TEST_SKIPPED: CUDA required")
        return 77
    path = Path(source) / "python/sglang/srt/speculative/dflash_worker_v2.py"
    if not path.is_file():
        print("QVAC_GRID_TEST_SKIPPED: target worker source missing")
        return 77
    raw = path.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == SHA
    sys.path.insert(0, str(Path(source) / "python"))
    cls = next(n for n in ast.parse(raw).body if isinstance(n, ast.ClassDef) and n.name == "DFlashWorkerV2")
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "_maybe_merge_trained_mask_embedding")
    scope = dict(torch=torch, os=os, get_parallel=lambda: NS(tp_rank=1), logger=logging.getLogger(__name__))
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), "exec"), scope)
    merge = scope[method.name]
    torch.set_num_threads(1)
    device = torch.device("cuda:0" if gpu else "cpu")
    cases, expected = [], []
    with tempfile.TemporaryDirectory(prefix="dflash-embedding-") as scratch:
        for index, (hidden, source_dtype, variant) in enumerate(itertools.product(
                [7, 128], ["float32", "float16", "bfloat16"],
                ["vector", "scalar", "strided", "bad-shape", "mismatch", "per-position", "both", "missing", "none"])):
            directory = Path(scratch) / str(index)
            directory.mkdir()
            emb = torch.arange(hidden * 2, dtype=torch.float32)[::2] / 7
            if variant == "scalar": emb = torch.tensor(0.6875)
            elif variant == "bad-shape": emb = torch.zeros(hidden + 1)
            elif variant != "strided": emb = emb.contiguous()
            saved = dict(embedding=emb.to(getattr(torch, source_dtype)),
                         mask_token_id=12 if variant in ("mismatch", "both") else 13)
            if variant in ("per-position", "both"): saved["per_position"] = True
            elif index % 2: saved["per_position"] = False
            if variant not in ("missing", "none"): torch.save(saved, directory / "mask_embedding.pt")
            for dtype, tp in itertools.product(["float32", "float16", "bfloat16"], [1, 2, 4]):
                for rank in range(tp):
                    # Original-vocab and added-vocab boundaries: only
                    # org_vocab indices are considered, deliberately, even for
                    # an added ID.
                    for org_vocab in [9, 23]:
                        padded = (org_vocab + 7) // 8 * 8
                        if padded % tp: padded = (org_vocab + 8 * tp - 1) // (8 * tp) * (8 * tp)
                        total = (padded + 31 - org_vocab + 7) // 8 * 8
                        start, end = min(rank * padded // tp, org_vocab), min((rank + 1) * padded // tp, org_vocab)
                        weight = torch.full((total // tp, hidden), -3.25, dtype=getattr(torch, dtype), device=device)
                        module = NS(weight=weight, shard_indices=NS(org_vocab_start_index=start, org_vocab_end_index=end))
                        model = NS(get_input_embeddings=lambda: module)
                        draft_path = None if variant == "none" else str(directory)
                        worker = NS(server_args=NS(speculative_draft_model_path=draft_path), device=device,
                                    _mask_token_id=13, _target_worker=NS(model_runner=NS(model=model)))
                        result = dict(ok=True, start=start, end=end, rows=weight.shape[0])
                        try: merge(worker)
                        except Exception as error:
                            result.update(ok=False)
                            if variant in ("mismatch", "per-position", "both"): result["error"] = str(error)
                        result["bytes"] = weight.cpu().view(torch.uint8).numpy().tobytes().hex()
                        cases.append(dict(path=draft_path, mask_id=13, hidden=hidden, dtype=dtype,
                                          tp=tp, rank=rank, vocab=31, org_vocab=org_vocab))
                        expected.append(result)
        replay = subprocess.run([sys.argv[1]] + (["--gpu"] if gpu else []),
                                input="".join(json.dumps(c) + "\n" for c in cases),
                                text=True, capture_output=True, check=True)
        actual = [json.loads(line) for line in replay.stdout.splitlines()]
        assert len(actual) == len(expected), replay.stderr
        for index, (got, want) in enumerate(zip(actual, expected)):
            if "error" not in want: got.pop("error", None)
            assert got == want, (index, cases[index], {k: (got.get(k), want[k]) for k in want if got.get(k) != want[k]})
    print(f"{len(cases)} exact T archive/embedding/shard/error cases passed ({device})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
