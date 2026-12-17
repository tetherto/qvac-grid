"""SGLang's hash-checked verify adjustments and chain-cache lifecycle oracle.

Sampling callbacks are recorded boundaries, not sampling-distribution tests.
No native serving or throughput qualification is implied.
"""
from __future__ import annotations
import ast
import dataclasses
import hashlib
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace
from typing import Any, Optional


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
    device = "cuda:0" if gpu else "cpu"
    path = Path(source) / "python/sglang/srt/speculative/dflash_utils.py"
    if not path.is_file():
        print("QVAC_GRID_TEST_SKIPPED: target DFlash utilities required")
        return 77
    assert hashlib.sha256(path.read_bytes()).hexdigest() == "296c47d4ba6a769535767ba2aad94c558419583aa8be0f3c85db88457816c3fb"
    def custom(logits, info, num_tokens_in_batch):
        info.custom(logits, num_tokens_in_batch)
    scope = dict(torch=torch, Any=Any, Optional=Optional,
                 apply_custom_logit_processor=custom, _DFLASH_CHAIN_VERIFY_BUFFERS={})
    names = {"apply_dflash_verify_logits_adjustments", "_get_or_create_chain_verify_buffers"}
    nodes = [n for n in ast.parse(path.read_text()).body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert {n.name for n in nodes} == names
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), scope)
    adjust = scope["apply_dflash_verify_logits_adjustments"]
    chain = scope["_get_or_create_chain_verify_buffers"]
    sampling_path = Path(source) / "python/sglang/srt/sampling/sampling_batch_info.py"
    if not sampling_path.is_file():
        print("QVAC_GRID_TEST_SKIPPED: target sampling snapshot source required")
        return 77
    assert hashlib.sha256(sampling_path.read_bytes()).hexdigest() == "53d716d87cf46d36b5cbb505168b186b0a16056742927ec747139f47c2631a49"
    sampling_class = next(n for n in ast.parse(sampling_path.read_text()).body
                          if isinstance(n, ast.ClassDef) and n.name == "SamplingBatchInfo")
    copy_forward = next(n for n in sampling_class.body
                        if isinstance(n, ast.FunctionDef) and n.name == "copy_for_forward")
    snapshot_scope = dict(dataclasses=dataclasses, _fast_copy_enabled=lambda: False)
    exec(compile(ast.Module(body=[copy_forward], type_ignores=[]), str(sampling_path), "exec"), snapshot_scope)
    worker_path = Path(source) / "python/sglang/srt/speculative/dflash_worker_v2.py"
    if not worker_path.is_file():
        print("QVAC_GRID_TEST_SKIPPED: target DFlash worker required")
        return 77
    assert hashlib.sha256(worker_path.read_bytes()).hexdigest() == "287f8ad21272e22d219b75e51472c98a571bb79029a663ee8a47e3680e02dc10"
    worker = next(n for n in ast.parse(worker_path.read_text()).body
                  if isinstance(n, ast.ClassDef) and n.name == "DFlashWorkerV2")
    selector = next(n for n in worker.body if isinstance(n, ast.FunctionDef)
                    and n.name == "_selector_sampling_accept")
    future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[future, selector], type_ignores=[])),
                 str(worker_path), "exec"), scope)
    grammar_path = Path(source) / "python/sglang/srt/speculative/spec_utils.py"
    assert hashlib.sha256(grammar_path.read_bytes()).hexdigest() == "4c8c42564a052347487dd7cf675b3562695ac8d92237d121dfc115a68aea0151"
    grammar_scope = dict(torch=torch, time=time, TREE_TRAVERSE_TIME_THRESHOLD=float("inf"))
    grammar_nodes = [n for n in ast.parse(grammar_path.read_text()).body
                     if isinstance(n, ast.FunctionDef) and n.name in {"traverse_tree", "generate_token_bitmask"}]
    assert len(grammar_nodes) == 2
    exec(compile(ast.fix_missing_locations(ast.Module(body=[future, *grammar_nodes], type_ignores=[])),
                 str(grammar_path), "exec"), grammar_scope)

    def snapshot(t):
        # Singleton strided views may count as contiguous while retaining a
        # non-unit final stride, which dtype reinterpretation rejects.
        host = torch.empty(t.shape, dtype=t.dtype, device="cpu")
        host.copy_(t)
        return [list(t.shape), host.view(torch.uint8).numpy().tobytes().hex()]
    def grammar_masks(c):
        class Grammar:
            def __init__(self, row, kind):
                self.next = 30 + row % 3
                self.end = self.next if kind == 2 else self.next + 3
                self.reject = self.next + 1 if kind == 3 else -1
            def is_terminated(self): return self.next >= self.end
            def accept_token(self, token):
                if token == self.reject: raise ValueError("rejected")
                self.next += 1
            def rollback(self, count): self.next -= count
            def allocate_vocab_mask(self, vocab_size, batch_size, device):
                return torch.full((batch_size, (vocab_size + 31) // 32), -1,
                                  dtype=torch.int32, device=device)
            def fill_vocab_mask(self, mask, row):
                mask[row].zero_()
                for token in (self.next, self.next + 1):
                    bit = 1 << (token % 32)
                    mask[row, token // 32] |= bit if bit < 2**31 else bit - 2**32
        bs, width = c["bs"], c["width"]
        owned = [Grammar(row, kind) for row, kind in enumerate(c["grammars"])]
        reqs = [SimpleNamespace(grammar=g if kind else None) for g, kind in zip(owned, c["grammars"])]
        children = torch.full((bs, width), -1, dtype=torch.int64)
        children[:, :-1] = torch.arange(1, width)
        siblings = torch.full_like(children, -1)
        candidates = torch.tensor(c["tokens"], dtype=torch.int64).view(bs, width)
        mask, _ = grammar_scope["generate_token_bitmask"](reqs, children, siblings, candidates, 65)
        return [snapshot(mask) if mask is not None else None, [g.next for g in owned]]
    def adjustments(c):
        bs, width, vocab, rows = (c[k] for k in ("bs", "width", "vocab", "rows"))
        logits = ((torch.arange(rows*vocab, device=device, dtype=torch.float32) % 19-9)/7).to(getattr(torch, c["dtype"])).reshape(rows, vocab)
        if c["strided"]: logits = torch.stack((logits, logits), -1).select(-1, 0)
        if c["dim"] != 2: logits = logits.flatten()
        fields = ((torch.arange(bs*vocab, device="cpu" if c["host_fields"] else device,
                                dtype=torch.float32) % 7-3).reshape(bs, vocab)/13).to(getattr(torch, c["field_dtype"]))
        class Info(SimpleNamespace):
            def __len__(self): return bs
        info = Info(acc_linear_penalties=fields if c["linear"] else None,
                    acc_additive_penalties=fields if c["additive"] else None,
                    acc_scaling_penalties=fields if c["scaling"] else None,
                    logit_bias=fields+0.7 if c["bias"] else None,
                    penalizer_orchestrator=SimpleNamespace(is_required=True) if c["penalizer"] else None,
                    grammar_mask=object() if c["grammar"] else None,
                    has_custom_logit_processor=c["custom"])
        calls = []
        def processor(x, repeat):
            calls.append(repeat)
            x.mul_(0.75).add_(0.3)
            if c["throw_custom"]: raise ValueError("processor failure")
        def bias(x):
            calls.append(-1)
            if c["additive"]: x.add_(fields.to(device=device, dtype=torch.float32))
            if c["scaling"]: x.copy_(torch.where(x < 0, x*1.75, x/1.75))
            if c["penalizer"]: x.sub_(0.25)
            if c["grammar"] and vocab: x[:, -1].fill_(float("-inf"))
            if info.logit_bias is not None: x.add_(info.logit_bias.to(device=device, dtype=torch.float32))
        info.custom, info.apply_logits_bias = processor, bias
        if c["kind"] == "snapshot":
            # Frozen tensor values are the accumulation boundary; execute the
            # actual copy_for_forward to remove the live orchestrator. The
            # worker has rebuilt the chain mask and cleared the prefill mask.
            cls = dataclasses.make_dataclass("Snapshot", [(name, Any) for name in vars(info)],
                namespace={"__len__": lambda self: bs, "update_penalties": lambda self: None})
            info = snapshot_scope["copy_for_forward"](cls(**vars(info)))
            info.grammar_mask = None
            assert info.penalizer_orchestrator is None
        ok = True
        try:
            adjust(next_token_logits=logits, sampling_info=None if c["none"] else info,
                   draft_token_num=width)
        except (ValueError, RuntimeError): ok = False
        return [ok, snapshot(logits), calls]

    def chains(c):
        result, previous = [], {}
        for op in c["ops"]:
            bs, width = op["bs"], op["width"]
            try:
                values = chain(bs=bs, draft_token_num=width, device=torch.device(device))
                old = previous.get(width)
                aliases = [old is not None and a.untyped_storage()._cdata == old[i].untyped_storage()._cdata
                           for i, a in enumerate(values)]
                result.append([True, [snapshot(x) for x in values], aliases])
                for i, value in enumerate(values[3:], 3): value.fill_(op["fill"]+i)
                previous[width] = values
            except (AssertionError, RuntimeError): result.append([False])
        return result

    def selector_accept(c):
        worker = SimpleNamespace(_draft_probs_buf=None, _block_verification=False)
        results = []
        for op in c["ops"]:
            bs, block, vocab, k, offset = (op[n] for n in ("bs", "block", "vocab", "k", "offset"))
            ids = ((torch.arange(bs*(block-1)*k, device=device)+offset) % vocab).view(bs, block-1, k)
            q = (torch.arange(ids.numel(), dtype=torch.float32, device=device) % 13/16).view(ids.shape).to(getattr(torch, op["dtype"]))
            if op["strided"]:
                ids = torch.stack((ids, ids), -1).select(-1, 0)
                q = torch.stack((q, q), -1).select(-1, 0)
            candidates = torch.zeros((bs, block), dtype=torch.int64, device=device)
            logits = torch.zeros((bs*block, vocab), device=device)
            previous = worker._draft_probs_buf
            seen, calls = None, 0
            def accept_sampling(**kw):
                nonlocal seen, calls
                assert kw["candidates"] is candidates and kw["target_logits"] is logits
                assert kw["gamma"] == block-1 and kw["verify_num_draft_tokens"] == block
                assert kw["cutoff_verify_lens"] is None and not kw["block_verification"]
                calls += 1
                seen = kw["draft_probs"].clone()
                if op["throw"]:
                    raise RuntimeError("acceptance failure")
                return torch.arange(bs, device=device) % block, torch.arange(bs, device=device, dtype=torch.int32)+offset, None
            scope["accept_sampling"] = accept_sampling
            ok = True
            try:
                lengths, bonus = scope["_selector_sampling_accept"](worker, candidates=candidates,
                    next_token_logits=logits, candidate_ids=ids, q_rows=q,
                    sampling_info=None, draft_input=None)
            except RuntimeError:
                ok = False
            buffer = worker._draft_probs_buf
            row = [ok, calls, snapshot(seen), snapshot(buffer),
                   previous is not None and previous.untyped_storage()._cdata == buffer.untyped_storage()._cdata]
            if ok:
                assert lengths.dtype == torch.int32 and bonus.dtype == torch.int64
                row.extend((snapshot(lengths), snapshot(bonus)))
            results.append(row)
            ids.fill_((offset+7) % vocab)
        return results

    cases = []
    for dtype, bs, width in itertools.product(("float32", "float16", "bfloat16"), (0, 1, 8), (1, 7)):
        for bits in range(64):
            i = len(cases)
            c = dict(kind="adjust", device=device, dtype=dtype,
                     bs=bs, width=width, rows=bs*width, vocab=(1, 13, 129)[i % 3],
                     field_dtype=("float32", "float16", "bfloat16")[(i // 3) % 3],
                     linear=bool(bits & 1), bias=bool(bits & 2),
                     penalizer=bool(bits & 4), grammar=bool(bits & 8),
                     additive=bool(bits & 16), scaling=bool(bits & 32),
                     custom=i % 3 == 0, throw_custom=False, none=False,
                     strided=i % 2 == 0, dim=2, host_fields=gpu and i % 5 == 0,
                     graph=False)
            # All branch combinations run eagerly; selected nonempty cases
            # also capture/replay using the actual native utility.
            c["graph"] = gpu and bs > 0 and not c["host_fields"] and bits in (0, 3, 12, 63)
            cases.append(c)
    base = dict(cases[-1], graph=False, custom=True, dim=2, bs=1, rows=7)
    # Scheduler-owned snapshots drop penalties in BOTH scheduling modes. Keep
    # the bias cast/broadcast, including changed-input native graph replay.
    for bs, width, dtype, additive, scaling, bias in itertools.product(
            (1, 8), (1, 7), ("float32", "bfloat16"), (False, True), (False, True), (False, True)):
        cases.append(dict(cases[-1], kind="snapshot", bs=bs, width=width, rows=bs*width,
            dtype=dtype, field_dtype="float32", vocab=129, linear=False,
            bias=bias, additive=additive, scaling=scaling, penalizer=True, grammar=True,
            custom=False, host_fields=False, strided=False, graph=gpu))
    for none, dim, width, rows, fail in itertools.product((False, True), (1, 2), (0, 7), (6, 7), (False, True)):
        cases.append(dict(base, none=none, dim=dim, width=width, rows=rows, throw_custom=fail))
    operations = []
    for round_, bs in enumerate((0, 1, 8, 2, 9, 0, 33, 1)):
        for width in (1, 7, 16): operations.append(dict(bs=bs, width=width, fill=round_ * 10))
    cases.append(dict(kind="chain", device=device, ops=operations))
    selector_ops = []
    # Success/exception, shrink/grow, geometry changes, empty draft (block1),
    # dtype conversion and noncontiguous sampler views, followed by ID reuse.
    for i, (bs, block, vocab) in enumerate(((1, 8, 17), (8, 8, 17), (3, 8, 17),
            (9, 8, 17), (1, 4, 33), (2, 4, 33), (0, 4, 33), (3, 1, 17), (1, 8, 17))):
        for fail in (False, True, False):
            selector_ops.append(dict(bs=bs, block=block, vocab=vocab, k=min(vocab, 4),
                offset=i+int(fail), dtype=("float32", "float16", "bfloat16")[i % 3],
                strided=i % 2 == 0, throw=fail))
    cases.append(dict(kind="selector", device=device, ops=selector_ops, graph=False))
    if gpu:
        cases.append(dict(kind="selector", device=device,
                          ops=[op for op in selector_ops if not op["throw"]], graph=True))
    # Valid, rejected, terminated, unconstrained and mixed chains; include
    # vocabulary-word boundaries and stale mask/matcher disagreement.
    for bs, width, pattern, shift in itertools.product((1, 8), (1, 4, 8), range(5), (-1, 0, 1, 40)):
        kinds = [pattern if pattern < 4 else row % 4 for row in range(bs)]
        tokens = [0 if col == 0 else (30 + row % 3 + col - 1 + shift) % 67
                  for row in range(bs) for col in range(width)]
        cases.append(dict(kind="grammar", device=device, bs=bs, width=width,
                          grammars=kinds, tokens=tokens))
    expected = [grammar_masks(c) if c["kind"] == "grammar" else chains(c) if c["kind"] == "chain" else selector_accept(c)
                if c["kind"] == "selector" else adjustments(c) for c in cases]
    run = subprocess.run([sys.argv[1]], input="".join(json.dumps(c)+"\n" for c in cases), text=True, capture_output=True)
    if run.returncode:
        print(run.stderr[-8000:])
        return run.returncode
    actual = [json.loads(line) for line in run.stdout.splitlines()]
    assert len(actual) == len(expected), (len(actual), len(expected))
    for i, (want, got) in enumerate(zip(expected, actual)):
        if want != got:
            print("case", i, json.dumps(cases[i])); print("T:", want); print("N:", got)
            return 1
    print(f"PASS {sum(c['kind'] == 'adjust' for c in cases)} verify-logit cases, {len(operations)} chain-cache operations, "
          f"{sum(len(c['ops']) for c in cases if c['kind'] == 'selector')} selector-buffer operations; "
          f"{sum(c.get('graph', False) for c in cases)} native graph cases, "
          f"{sum(c['kind'] == 'grammar' for c in cases)} exact T grammar chains, "
          f"{sum(c['kind'] == 'snapshot' for c in cases)} scheduler sampling snapshots")
    return 0


if __name__ == "__main__":
    sys.exit(main())
