"""SGLang's FutureMap publication/host-mirror methods, unchanged and hash-checked."""
import ast
from functools import partial
import hashlib
import itertools
import json
import os
from pathlib import Path
import random
import subprocess
import sys
from types import ModuleType, SimpleNamespace as NS
sys.path.append(str(Path(__file__).resolve().parents[2] / "tools"))
from sglang_commit import SGLANG_COMMIT  # noqa: E402


def check_backend_policy(tree, path, native):
    method = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and
                  n.name == "decide_needs_cpu_seq_lens")
    spec_module = ModuleType("sglang.srt.speculative.spec_info")
    spec_module.SpeculativeAlgorithm = NS(from_string=lambda value: NS(is_ngram=lambda: value == "NGRAM"))
    sys.modules[spec_module.__name__] = spec_module
    execution, spec = NS(overlap=NS(enable_two_batch_overlap=False)), NS(speculative_algorithm="DFLASH")
    scope = dict(get_exec=lambda: execution, get_spec=lambda: spec)
    module = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0),
                             method], type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), str(path), "exec"), scope)
    cases, expected = [], []
    for count in range(5):
        for flags in itertools.product((None, "default", False, True), repeat=count):
            backends = [None if value is None else NS() if value == "default"
                        else NS(needs_cpu_seq_lens=value) for value in flags]
            for tbo, ngram in itertools.product((False, True), repeat=2):
                execution.overlap.enable_two_batch_overlap = tbo
                spec.speculative_algorithm = "NGRAM" if ngram else "DFLASH"
                expected.append(scope["decide_needs_cpu_seq_lens"](backends))
                cases.append(dict(policy=True, backends=flags, tbo=tbo, ngram=ngram))
    run = subprocess.run([native], input="".join(json.dumps(c) + "\n" for c in cases),
                         text=True, capture_output=True)
    assert run.returncode == 0, run.stderr
    actual = [json.loads(line) for line in run.stdout.splitlines()]
    assert len(actual) == len(expected)
    for case, got, want in zip(cases, actual, expected):
        assert got == want, (case, got, want)
    return len(cases)


def main():
    source = os.environ.get("QVAC_GRID_TEST_UPSTREAM_SOURCE")
    venv = os.environ.get("QVAC_GRID_TEST_UPSTREAM_VENV")
    python = str(Path(venv, "bin/python")) if venv else None
    if not source or not python or not Path(source).is_dir() or not Path(python).is_file():
        print("QVAC_GRID_TEST_SKIPPED: upstream source/venv required")
        return 77
    if Path(sys.prefix).resolve() != Path(venv).resolve():
        return subprocess.run([python, __file__, *sys.argv[1:]]).returncode
    import torch
    torch.set_num_threads(1)
    gpu = "--gpu" in sys.argv
    if gpu and not torch.cuda.is_available():
        print("QVAC_GRID_TEST_SKIPPED: CUDA required")
        return 77
    path = Path(source) / "python/sglang/srt/managers/overlap_utils.py"
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    assert sha == "e0e7ebf3bf688b456d824678156379cc874505ce89dd6dfdf8bd0916948d45c0"
    tree = ast.parse(path.read_text())
    policy_cases = check_backend_policy(tree, path, sys.argv[1]) if not gpu else 0
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "FutureMap")
    methods = [n for n in cls.body if isinstance(n, ast.FunctionDef) and
               n.name in ("publish", "resolve_seq_lens_cpu", "stash_bonus_tokens", "_resolve_spec_extras")]
    scope = dict(torch=torch, _DEBUG_ASSERT=False, _is_hip=False)
    module = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), *methods], type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), str(path), "exec"), scope)
    device = "cuda:0" if gpu else "cpu"
    rng = random.Random(1981)
    cases, expected = [], []
    for needs_cpu in (False, True):
        for variant in range(12):
            relay = NS(device=device, new_seq_lens_buf=torch.arange(17, device=device) + 100,
                       output_tokens_buf=torch.arange(17, device=device) + 200,
                       spec_algo=NS(is_some=lambda: True, is_ngram=lambda: False), needs_confidence_relay=False,
                       need_topk=False, need_hidden_states=False,
                       takes_deferred_relay=lambda batch: False,
                       needs_cpu_seq_lens=needs_cpu, _relay=None, publish_ready=None,
                       flush_deferred_relay=lambda: None,
                       new_seq_lens_cpu_pinned=torch.empty(17, dtype=torch.int64, pin_memory=True) if gpu else None,
                       fwd_prepare_d2h_stream=torch.cuda.Stream() if gpu else None)
            for name in ("publish", "resolve_seq_lens_cpu", "stash_bonus_tokens", "_resolve_spec_extras"):
                setattr(relay, name, partial(scope[name], relay))
            ops, results = [], []
            for step in range(24):
                rows = rng.sample(range(17), rng.randrange(18))
                lengths = [rng.randrange(65536) for _ in rows]
                fi = rng.sample(range(17), rng.randrange(18)) if step % 7 else None
                host = list(reversed(fi or [])) if step % 3 else (fi or [])
                op = dict(slots=rows, lengths=lengths, future=fi, host=host,
                          publish=step > 1, ordered=bool(step % 2), int32=bool(variant % 2))
                # Bootstrap, missing handle, empty publication, reordering,
                # slot reuse and both host/GPU-only policies share one trace.
                if op["publish"]:
                    idx = torch.tensor(rows, dtype=torch.int64, device=device)
                    lens = torch.tensor(lengths, dtype=torch.int32 if op["int32"] else torch.int64, device=device)
                    relay.stash_bonus_tokens(idx, lens + 1000)
                    relay.publish(idx, lens)
                    lens.zero_()
                draft = NS(future_indices=None if fi is None else torch.tensor(fi, dtype=torch.int64, device=device),
                           bonus_tokens=torch.tensor([-7, -8], device=device),
                           new_seq_lens=torch.tensor([-9], device=device), future_dsa_topk_indices_available=False)
                batch = NS(spec_info=draft,
                           req_pool_indices_cpu=torch.tensor(host, dtype=torch.int64),
                           seq_lens=None, seq_lens_cpu=None, seq_lens_sum=None)
                relay.resolve_seq_lens_cpu(batch, stream_ordered=op["ordered"])
                relay._resolve_spec_extras(batch if fi is not None else NS(spec_info=None))
                results.append(None if fi is None else [batch.seq_lens.tolist(),
                    batch.seq_lens_cpu.tolist() if batch.seq_lens_cpu is not None else None,
                    batch.seq_lens_sum, relay.output_tokens_buf[batch.spec_info.future_indices].tolist(),
                    draft.bonus_tokens.tolist(), draft.new_seq_lens.tolist()])
                ops.append(op)
            cases.append(dict(device=device, needs_cpu=needs_cpu, ops=ops))
            expected.append(results)
    run = subprocess.run([sys.argv[1]], input="".join(json.dumps(c) + "\n" for c in cases),
                         text=True, capture_output=True)
    assert run.returncode == 0, run.stderr
    actual = [json.loads(line) for line in run.stdout.splitlines()]
    assert len(actual) == len(expected)
    for case, (got, want) in enumerate(zip(actual, expected)):
        for step, (g, w) in enumerate(zip(got, want)):
            assert g == w, (case, step, g, w, cases[case]["ops"][step])
        assert len(got) == len(want)
    print(json.dumps(dict(pin=SGLANG_COMMIT[:9], source_sha256=sha, device=device,
                          policy_cases=policy_cases, scenarios=len(cases),
                          operations=sum(len(c["ops"]) for c in cases), passed=True)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
