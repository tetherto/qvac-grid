#!/usr/bin/env python3
"""CPU corpus lifecycle tests and exact upstream corpus token/ancestor-mask differential."""
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
sys.path.append(str(Path(__file__).resolve().parents[2] / "tools"))
from sglang_commit import SGLANG_COMMIT  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
PIN = SGLANG_COMMIT


def get(ids, tokens, lengths=None):
    return dict(op="get", ids=ids, tokens=tokens,
                lengths=lengths if lengths is not None else list(map(len, tokens)))


def scenarios():
    cases = []
    for mode in ("BFS", "PROB"):
        for width in (1, 4, 8, 16):
            for depth in (4, 12):
                rng = random.Random(6000 + width + depth)
                ops = [get(["empty"], [[1, 2, 3]]), dict(op="erase", ids=["empty", "missing"])]
                for step in range(12):
                    # Repeated inserts, tied branches, frequency/recency flips,
                    # misses and suffixes longer than the configured depth.
                    seq = [1, 2, 3] + [rng.randrange(4, 16) for _ in range(8)]
                    ops += [dict(op="put", tokens=[seq, [9, 3, 4, 7, 8], seq]), dict(op="sync")]
                    ops += [get(["live", "miss", f"fresh-{step}"],
                                [[1, 2, 3], [31, 32, 33], seq[:6]], [3 + step, 3, 6])]
                ops += [dict(op="erase", ids=["live", "miss"]), get(["live"], [[1, 2, 3]]),
                        dict(op="reset"), get(["live"], [[1, 2, 3]]),
                        dict(op="put", tokens=[[1, 2, 3, 99]]), dict(op="sync"),
                        get(["live"], [[1, 2, 3]]), get([], [])]
                cases.append(dict(options=dict(match_type=mode, capacity=300,
                    max_trie_depth=depth, draft_token_num=width), operations=ops))

        # Stale incremental anchors after eviction; comparison also checks a
        # fresh request at the same suffix after each mutation.
        ops = [dict(op="put", tokens=[list(range(5000, 5030))]), dict(op="sync"),
               get(["stale"], [[5000, 5001, 5002]])]
        for step in range(6):
            start = 6000 + step * 30
            ops += [dict(op="put", tokens=[list(range(start, start + 30))]), dict(op="sync"),
                    get(["stale", f"new-{step}"], [[5000, 5001, 5002]] * 2)]
        cases.append(dict(options=dict(match_type=mode, capacity=150,
            max_trie_depth=6, draft_token_num=4), operations=ops))

        ops = [dict(op="put", tokens=[[1, 2, 3]]), dict(op="sync"),
               get(["leaf"], [[2, 3]]), dict(op="put", tokens=[[9, 2, 3, 4]]),
               dict(op="sync"), get(["leaf", "fresh"], [[2, 3]] * 2)]
        cases.append(dict(options=dict(match_type=mode, capacity=150,
            max_trie_depth=4, draft_token_num=4), operations=ops))

        for budget in (0, 2, 5):
            ops = [dict(op="load", id="first", chunks=[[1, 2, 3, 20, 21], [-2147483648, 4, 5, 6]]),
                   dict(op="list"), dict(op="remaining"),
                   dict(op="put", tokens=[[1, 2, 3, 10, 11]]), dict(op="sync"),
                   get(["a", "boundary"], [[1, 2, 3], [20, 21]]),
                   dict(op="load", id="second", chunks=[[1, 2, 3, 30, 31]]),
                   get(["a"], [[1, 2, 3]]), dict(op="list"),
                   dict(op="reset"), get(["a"], [[1, 2, 3]]), dict(op="list"),
                   dict(op="load", id="first", chunks=[[99]]),
                   dict(op="load", id="empty", chunks=[]),
                   dict(op="load", id="too-big", chunks=[[1] * 100]),
                   dict(op="load", id="broken", chunks=[[7, 8], [9]], fail_after=1),
                   dict(op="list"), dict(op="remaining"),
                   dict(op="remove", id="absent"), dict(op="remove", id="first"),
                   dict(op="remaining"), dict(op="list"),
                   dict(op="load", id="first", chunks=[[1, 2, 3, 40]]),
                   get(["a"], [[1, 2, 3]]), dict(op="remove", id="second"),
                   dict(op="remove", id="first"), dict(op="list"), dict(op="remaining")]
            cases.append(dict(options=dict(match_type=mode, capacity=300, draft_token_num=6,
                external_sam_budget=budget, external_corpus_max_tokens=30), operations=ops))
    return cases


def check_semantics(case, results):
    assert len(results) == len(case["operations"])
    width = case["options"]["draft_token_num"]
    for op, result in zip(case["operations"], results):
        expected_error = op["op"] == "load" and (
            op["id"] in ("empty", "too-big", "broken") or op.get("chunks") == [[99]])
        assert (isinstance(result, dict) and "error" in result) == expected_error, (op, result)
        if op["op"] == "get":
            assert len(result["tokens"]) == len(op["ids"]) * width
            assert len(result["mask"]) == len(op["ids"]) * width * width
            for row, tail in enumerate(op["tokens"]):
                assert result["tokens"][row * width] == tail[-1]
                assert result["mask"][row * width * width] == 1
    if case["operations"][-1]["op"] == "remaining":
        assert results[-1] == 30 and results[-2] == {}
    if case["options"]["capacity"] == 150:
        last = results[-1]
        assert last["tokens"][:width] == last["tokens"][width:]
        assert last["mask"][:width * width] == last["mask"][width * width:]


def oracle(source, cases):
    spec = json.loads((ROOT / "kernels/specs/ngram_corpus_sources.json").read_text())
    assert spec["upstream_commit"] == PIN
    for name, digest in spec["sha256"].items():
        assert hashlib.sha256((source / spec["source_dir"] / name).read_bytes()).hexdigest() == digest, name
    for name, digest in spec["python_sha256"].items():
        assert hashlib.sha256((source / name).read_bytes()).hexdigest() == digest, name
    sys.path.insert(0, str(source / "python"))
    from sglang.srt.speculative.cpp_ngram.ngram_corpus import NgramCorpus
    outputs = []
    for case in cases:
        corpus = NgramCorpus(**case["options"])
        results = []
        for op in case["operations"]:
            result = None
            try:
                kind = op["op"]
                if kind == "put":
                    corpus.batch_put(op["tokens"])
                elif kind == "sync":
                    corpus.synchronize()
                elif kind == "get":
                    tokens, mask = corpus.batch_get(op["ids"], op["tokens"], op["lengths"])
                    result = dict(tokens=tokens.tolist(), mask=mask.tolist())
                elif kind == "erase":
                    corpus.erase_match_state(op["ids"])
                elif kind == "reset":
                    corpus.reset()
                elif kind == "load":
                    def chunks():
                        for i, chunk in enumerate(op["chunks"]):
                            if i == op.get("fail_after"):
                                raise RuntimeError("injected chunk failure")
                            yield chunk
                    result = corpus.load_external_corpus_named(op["id"], chunks())
                    corpus.commit_external_corpus_load(op["id"], result)
                elif kind == "remove":
                    corpus.remove_external_corpus(op["id"])
                elif kind == "list":
                    result = corpus.list_external_corpora()
                elif kind == "remaining":
                    result = corpus.remaining_token_budget
            except Exception:
                result = dict(error=True)
            results.append(result)
        corpus.synchronize()
        outputs.append(results)
    return outputs


def main():
    cases = scenarios()
    if sys.argv[1] == "--oracle":
        print(json.dumps(oracle(Path(sys.argv[2]), cases)))
        return 0
    probe = sys.argv[1]
    native = []
    for case in cases:
        result = subprocess.run([probe], input=json.dumps(case), text=True,
                                capture_output=True, check=True, timeout=30)
        output = json.loads(result.stdout)
        check_semantics(case, output)
        native.append(output)
    for options in (dict(max_trie_depth=1), dict(min_bfs_breadth=0),
                    dict(min_bfs_breadth=9, max_bfs_breadth=8),
                    dict(draft_token_num=0), dict(match_type="invalid")):
        result = subprocess.run([probe], input=json.dumps(dict(options=options, operations=[])),
                                text=True, capture_output=True, timeout=30)
        assert result.returncode != 0 and result.stderr
    if "--native-only" in sys.argv:
        print(f"NGRAM corpus lifecycle: {len(cases)} scenarios pass; 5 invalid configurations rejected")
        return 0
    source = os.environ.get("QVAC_GRID_TEST_UPSTREAM_SOURCE")
    if not source or not (Path(source) / "python/sglang/kernels/jit/csrc/ngram_corpus").is_dir():
        print("SKIP: set QVAC_GRID_TEST_UPSTREAM_SOURCE to the upstream checkout")
        return 77
    venv = os.environ.get("QVAC_GRID_TEST_UPSTREAM_VENV")
    python = str(Path(venv, "bin/python")) if venv else sys.executable
    if shutil.which(python) is None:
        print("SKIP: QVAC_GRID_TEST_UPSTREAM_VENV is unavailable")
        return 77
    result = subprocess.run([python, __file__, "--oracle", source],
        text=True, capture_output=True, check=True, timeout=240)
    upstream = json.loads(result.stdout)
    for i, (case, actual, expected) in enumerate(zip(cases, native, upstream)):
        check_semantics(case, expected)
        for j, (a, b) in enumerate(zip(actual, expected)):
            assert a == b, (i, j, case["operations"][j], a, b)
    assert len(upstream) == len(native)
    print(f"NGRAM T differential: {len(cases)} scenarios, "
          f"{sum(len(c['operations']) for c in cases)} operations exact")
    return 0


if __name__ == "__main__":
    sys.exit(main())
