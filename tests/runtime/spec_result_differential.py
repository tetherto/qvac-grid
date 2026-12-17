"""Unchanged upstream result-resolution and request-histogram methods on host tensors."""
import ast
import copy
import hashlib
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace as NS
from enum import IntEnum, auto
from http import HTTPStatus
import logging
import threading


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
    scope = {}
    future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)

    def load(relative, sha, names, cls=None):
        path = Path(source) / "python/sglang/srt" / relative
        assert hashlib.sha256(path.read_bytes()).hexdigest() == sha
        nodes = ast.parse(path.read_text()).body
        if cls:
            nodes = next(n.body for n in nodes if isinstance(n, ast.ClassDef) and n.name == cls)
        selected = [n for n in nodes if isinstance(n, ast.FunctionDef) and n.name in names]
        assert len(selected) == len(names)
        exec(compile(ast.fix_missing_locations(ast.Module(body=[future, *selected], type_ignores=[])),
                     str(path), "exec"), scope)

    processor = "managers/scheduler_components/batch_result_processor.py"
    sha = "5d05e24ff44db1976ed1d60acd6176e2f44312107067a01de30f2ab028f89653"
    load(processor, sha, ["_get_speculative_output_stride"])
    load(processor, sha, ["_resolve_spec_v2_tokens", "advance_grammar_fsm", "_accept_grammar_tokens"], "SchedulerBatchResultProcessor")
    load("managers/schedule_batch.py", "4493f7dad287c713d68d69bcf4c517eb8ed48be3678a1c92bdaf07aeee37f50a",
         ["update_spec_correct_drafts_histogram", "update_spec_cap_lens_histogram"], "Req")
    cases, expected = [], []
    for n, width, flags, non_draft in itertools.product((0, 1, 8), (2, 4, 8), range(32), (1, 2)):
        stride = width + 2 if flags & 1 else width
        accepted = [non_draft + (i % (stride - non_draft + 1)) for i in range(n)]
        tokens = list(range(10, 10 + n * stride))
        live = [not (flags & 2 and i % 2 == 0) for i in range(n)]
        grammar = [bool(flags & 4) and i % 2 == 0 for i in range(n)]
        c = dict(width=width, stride=stride if flags & 1 else None, non_draft=non_draft,
                 accepted=accepted, tokens=tokens, live=live, grammar=grammar,
                 blocks=[i % 3 for i in range(n)] if flags & 8 else None,
                 caps=[i % 4 for i in range(n)] if flags & 16 else None,
                 retained=[tokens[i * stride:i * stride + i % (accepted[i] + 1)]
                           if grammar[i] and live[i] else None for i in range(n)])
        cases.append(c)
    for width, stride in ((None, None), (0, None), (-1, None), (8, 0), (8, -1), (None, 4)):
        cases.append(dict(width=width, stride=stride, non_draft=1, accepted=[1], tokens=[7, 8, 9, 10],
                          live=[True], grammar=[False], blocks=None, caps=None, retained=[None]))

    for c in cases:
        events, iterations, reqs = [], [], []
        result = NS(next_token_ids=torch.tensor(c["tokens"], dtype=torch.int64),
                    accept_lens=torch.tensor(c["accepted"], dtype=torch.int32),
                    speculative_num_draft_tokens=c["width"], speculative_output_stride=c["stride"],
                    num_non_draft_tokens_per_req=c["non_draft"], num_correct_drafts=0,
                    block_accept_lens=None if c["blocks"] is None else torch.tensor(c["blocks"], dtype=torch.int32),
                    cap_lens=None if c["caps"] is None else torch.tensor(c["caps"], dtype=torch.int64),
                    grammar_advanced=False, grammar_retained_tokens=None)
        for i in range(len(c["live"])):
            req = NS(grammar=object() if c["grammar"][i] else None, committed=100, spec_verify_ct=0,
                     spec_num_correct_drafts=0, spec_correct_drafts_histogram=[],
                     spec_num_block_accept_tokens=0, spec_num_cap_tokens=0, spec_cap_lens_histogram=[])
            def commit(count, req=req, i=i):
                events.append(["commit", i, count])
                req.committed += count
            req.kv = NS(commit_decode=commit)
            req.update_spec_correct_drafts_histogram = lambda count, req=req: scope["update_spec_correct_drafts_histogram"](req, count)
            req.update_spec_cap_lens_histogram = lambda count, req=req: scope["update_spec_cap_lens_histogram"](req, count)
            reqs.append(req)
        batch = NS(reqs=reqs)

        def advance(result, batch):
            events.append(["grammar", result.grammar_advanced])
            if not result.grammar_advanced:
                result.grammar_retained_tokens = c["retained"]
                result.grammar_advanced = True

        scheduler = NS(metrics_reporter=NS(snapshot_spec_decode_metrics=lambda b, r: events.append(["snapshot", r.num_correct_drafts])),
                       model_worker=NS(on_verify_complete_cpu=lambda values, batch_size: events.append(["adaptive", values, batch_size])),
                       advance_grammar_fsm=advance)
        try:
            for _ in range(2):
                tokens = scope["_resolve_spec_v2_tokens"](scheduler, result, batch, c["live"])
                stats = [[r.committed, r.spec_verify_ct, r.spec_num_correct_drafts,
                          r.spec_correct_drafts_histogram, r.spec_num_block_accept_tokens,
                          r.spec_num_cap_tokens, r.spec_cap_lens_histogram] for r in reqs]
                iterations.append(copy.deepcopy([tokens, result.num_correct_drafts_per_req_cpu,
                    result.num_correct_drafts, result.num_block_accept_tokens, result.num_cap_tokens, stats, events]))
            expected.append(iterations)
        except RuntimeError as exc:
            expected.append([str(exc)])
    resolution_count = len(cases)
    # Execute the unmodified reference grammar barrier and token acceptance.
    # Only the request/matcher/copy services are fixtures; errors and
    # termination are deliberately independent of the native implementation.
    path = Path(source) / "python/sglang/srt/model_executor/forward_mode.py"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == "fd163e125055d2e7fe0a88443bd3211035176b17efac00dcd7c3896e41a6e0bc"
    node = next(n for n in ast.parse(path.read_text()).body if isinstance(n, ast.ClassDef) and n.name == "ForwardMode")
    mode_scope = dict(IntEnum=IntEnum, auto=auto)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), mode_scope)
    Mode = mode_scope["ForwardMode"]
    path = Path(source) / "python/sglang/srt/managers/async_d2h_copy_worker.py"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == "4d28960931a66b5461f6f9a2443030b49719b554f0524790d45e9239d418659b"
    node = next(n for n in ast.parse(path.read_text()).body if isinstance(n, ast.ClassDef) and n.name == "HostCopyDone")
    copy_scope = dict(threading=threading)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[future, node], type_ignores=[])), str(path), "exec"), copy_scope)
    logger = logging.getLogger("grammar_barrier")
    logger.addHandler(logging.NullHandler()); logger.propagate = False
    scope.update(HTTPStatus=HTTPStatus, logger=logger,
                 FINISH_ABORT=lambda message, status, kind: [message, int(status), kind])
    for mode, n, flags in itertools.product(Mode, (0, 1, 8), range(64)):
        width = 4
        stride = 6 if flags & 1 else width
        tokens = [10 + i % 4 for i in range(n * stride if mode == Mode.DECODE else n)]
        c = dict(mode=int(mode) if mode != Mode.DLLM_EXTEND else 9,
                 width=width, stride=stride if flags & 1 else None,
                 tokens=tokens, accepted=[1 + i % stride for i in range(n)] if flags & 2 else None,
                 advanced=bool(flags & 4), has_grammar=not bool(flags & 8),
                 copy_error=bool(flags & 16), stop=11 if flags & 32 else -1,
                 reject=-1, fatal=False, live=[i % 3 != 1 for i in range(n)],
                 grammar=[i % 3 != 2 for i in range(n)], chunked=0)
        cases.append(c)
    # Rejections after an accepted prefix, unexpected matcher failures and
    # missing-stride errors: failed calls must not publish idempotence state.
    for mode, reject, fatal, stride, chunked in itertools.product((1, 2, 3), (10, 11, 12), (False, True), (None, 0), (-1, 0)):
        cases.append(dict(mode=mode, width=4, stride=stride,
            tokens=[10, 11, 12, 13] * 3 if mode == 2 else [10, 11, 12],
            accepted=[4, 3, 2], advanced=False, has_grammar=True, copy_error=False,
            stop=-1, reject=reject, fatal=fatal, live=[True, True, True],
            grammar=[True, True, True], chunked=chunked))

    for c in cases[resolution_count:]:
        finishes, iterations, reqs, grammars = [], [], [], []
        class Grammar:
            def __init__(self): self.accepted = []
            def accept_token(self, token):
                if token == c["reject"]:
                    raise RuntimeError("unexpected matcher failure") if c["fatal"] else ValueError("rejected token")
                self.accepted.append(token)
            def is_terminated(self): return bool(self.accepted and self.accepted[-1] == c["stop"])
        for i in range(len(c["live"])):
            g = Grammar(); grammars.append(g)
            reqs.append(NS(rid=str(i), grammar=g if c["grammar"][i] else None,
                request_finish=lambda reason, i=i: finishes.append([i, *reason])))
        copy_done = copy_scope["HostCopyDone"]()
        copy_done.set_done(RuntimeError("copy failed") if c["copy_error"] else None)
        result = NS(grammar_advanced=c["advanced"], grammar_retained_tokens=None,
                    next_token_ids=torch.tensor(c["tokens"], dtype=torch.int64),
                    accept_lens=None if c["accepted"] is None else torch.tensor(c["accepted"], dtype=torch.int32),
                    copy_done=copy_done,
                    speculative_num_draft_tokens=c["width"], speculative_output_stride=c["stride"])
        mode = Mode.DLLM_EXTEND if c["mode"] == 9 else Mode(c["mode"])
        batch = NS(reqs=reqs, has_grammar=c["has_grammar"], forward_mode=mode,
                   chunked_req=reqs[c["chunked"]] if 0 <= c["chunked"] < len(reqs) else None)
        scheduler = NS(_rows_still_in_batch=lambda b: c["live"],
                       _accept_grammar_tokens=lambda req, tokens: scope["_accept_grammar_tokens"](None, req, tokens))
        for _ in range(2):
            error = None
            try: scope["advance_grammar_fsm"](scheduler, result, batch)
            except RuntimeError as exc:
                # The existing native HostCopyDone renders Python's chained
                # cause inline; compare both messages, preserving that contract.
                error = str(exc) + (": " + str(exc.__cause__) if exc.__cause__ else "")
            iterations.append(copy.deepcopy([result.grammar_advanced, result.grammar_retained_tokens,
                [g.accepted for g in grammars], finishes, error]))
        expected.append(iterations)

    p = subprocess.run([sys.argv[1]], input="".join(json.dumps(c) + "\n" for c in cases),
                       capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
    actual = [json.loads(line) for line in p.stdout.splitlines()]
    assert len(actual) == len(expected), (len(actual), len(expected), p.stderr)
    for case, a, e in zip(cases, actual, expected):
        assert a == e, (case, a, e)
    print(f"{resolution_count} exact T result resolution and {len(cases) - resolution_count} grammar barrier cases PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
