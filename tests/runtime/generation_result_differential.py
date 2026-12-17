"""Run SGLang's unchanged result-copy methods, including device relay alias checks."""
import ast
import dataclasses
import weakref
from contextlib import contextmanager
import hashlib
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace as NS
from functools import partial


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
    root = Path(source) / "python"
    sys.path.insert(0, str(root))
    from sglang.srt.utils.device import is_pin_memory_available
    scope = dict(torch=torch, is_pin_memory_available=is_pin_memory_available)
    future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
    def load(relative, sha, name, cls=None):
        path = root / "sglang/srt" / relative
        assert hashlib.sha256(path.read_bytes()).hexdigest() == sha
        nodes = ast.parse(path.read_text()).body
        if cls:
            nodes = next(n.body for n in nodes if isinstance(n, ast.ClassDef) and n.name == cls)
        node = next(n for n in nodes if isinstance(n, ast.FunctionDef) and n.name == name)
        exec(compile(ast.fix_missing_locations(ast.Module(body=[future, node], type_ignores=[])),
                     str(path), "exec"), scope)
    load("utils/device.py", "dae8d0d64be7a94fcb831fde4626faa5cc01a73662aa168cf4201ca20aca43a0", "async_d2h")
    scope["_async_d2h"] = scope["async_d2h"]
    load("managers/utils.py", "dcfb2fab1df6313fe773778d9b0a4e79ec7645f713cf8e6346af26e874f04021",
         "copy_to_cpu", "GenerationBatchResult")
    scope["partial"] = partial
    load("managers/scheduler.py", "e13fb71302ba3b40123ef5950b5595d67e3972988c5e8933d0552b49f79f3ea2",
         "_copy_result_to_cpu", "Scheduler")
    # Execute the post-isolation handoff statements unchanged. Worker
    # execution, stream ownership and the cache hook are recording boundaries
    # here.
    scheduler_tree = ast.parse((root / "sglang/srt/managers/scheduler.py").read_text())
    run_batch = next(n for n in ast.walk(scheduler_tree)
                     if isinstance(n, ast.FunctionDef) and n.name == "run_batch")
    for node in ast.walk(run_batch):
        for _, body in ast.iter_fields(node):
            if not isinstance(body, list): continue
            for i, stmt in enumerate(body):
                if isinstance(stmt, ast.Assign) and ast.unparse(stmt.targets[0]) == "new_seq_lens" and ast.unparse(stmt.value) == "batch_result.new_seq_lens":
                    sync_tail = body[i - 1:i + 4]
                if (isinstance(stmt, ast.Assign) and ast.unparse(stmt.targets[0]) == "batch.input_ids"
                        and i + 1 < len(body) and isinstance(body[i + 1], ast.If)
                        and ast.unparse(body[i + 1].test) == "not batch.spec_algorithm.is_none()"):
                    overlap_tail = body[i:i + 2]
    for name, body in (("sync_handoff", sync_tail), ("overlap_handoff", overlap_tail)):
        method = ast.parse(f"def {name}(self, batch, batch_result, future_indices=None, is_verify_round=False, relay_input=None): pass").body[0]
        method.body = body
        exec(compile(ast.fix_missing_locations(ast.Module(body=[future, method], type_ignores=[])),
                     "T scheduler handoff", "exec"), scope)
    cases, expected = [], []
    if gpu:
        from sglang.srt.managers.async_d2h_copy_worker import AsyncD2HCopyWorker, HostCopyDone
        worker_impl = AsyncD2HCopyWorker(torch.cuda)
        producer, copy_stream = torch.cuda.Stream(), torch.cuda.Stream()

    device = "cuda:0" if gpu else "cpu"
    base = ((n, w, f, worker, dspark, None) for n, w, f, worker, dspark in
            itertools.product((0, 1, 8), (1, 8), range(32), (False, True) if gpu else (False,), (False, True) if gpu else (False,)))
    handoffs = ((n, 1, f, worker, False, (overlap, alias, needs_cpu))
                for n, f, worker, overlap, alias, needs_cpu in itertools.product(
                    (0, 1, 8), (1, 9, 25), (False, True) if gpu else (False,),
                    (False, True), (False, True), (False, True)))
    for n, width, flags, worker, dspark, handoff in itertools.chain(base, handoffs):
        c = dict(device=device, n=n, width=width, accept=bool(flags & 1), block=bool(flags & 2),
                 cap=bool(flags & 4), hidden=bool(flags & 8), return_hidden=bool(flags & 16), worker=worker, dspark=dspark)
        def make(count, dtype, offset):
            if gpu:
                with torch.cuda.stream(producer):
                    return (torch.arange(count * 2, device=device, dtype=dtype) + offset)[::2]
            return (torch.arange(count * 2, device=device, dtype=dtype) + offset)[::2]
        logits = NS(hidden_states=make(n * width * 3, torch.float32, 4).view(n * width, 3) if c["hidden"] else None,
                    sampling_mask_output=None)
        result = NS(logits_output=logits, next_token_ids=make(n * width, torch.int64, 10),
            accept_lens=make(n, torch.int32, 1) if c["accept"] else None,
            block_accept_lens=make(n, torch.int32, 2) if c["block"] else None,
            cap_lens=make(n, torch.int64, 3) if c["cap"] else None,
            new_seq_lens=make(n, torch.int64, 100), routed_experts_output=None,
            indexer_topk_output=None, kv_weight_version_record=None, expert_distribution_metrics=None,
            copy_auxiliary_output_to_cpu=lambda: None,
            copy_done=torch.cuda.Event() if gpu else NS(record=lambda: None))
        draft = NS(bonus_tokens=result.next_token_ids, new_seq_lens=result.new_seq_lens)
        result.next_draft_input = draft
        if handoff is not None:
            overlap, alias, needs_cpu = handoff
            c.update(handoff=True, overlap=overlap, alias_lengths=alias, needs_cpu=needs_cpu)
            initial_lengths = list(range(40, 40 + n * 2, 2))
            batch = NS(seq_lens=make(n, torch.int64, 40),
                seq_lens_cpu=torch.tensor(initial_lengths) if needs_cpu else None,
                seq_lens_sum=sum(initial_lengths), input_ids=[11], spec_info=None,
                spec_algorithm=NS(is_none=lambda: False))
            if alias: result.new_seq_lens = draft.new_seq_lens = batch.seq_lens
            draft.dsa_topk_indices = None
            cache_updates = []
            if not overlap:
                def cache_hook(b, r):
                    assert b.input_ids is None and b.spec_info is draft
                    assert r.next_token_ids is draft.bonus_tokens
                    cache_updates.append(True)
                if gpu:
                    with torch.cuda.stream(producer):
                        scope["sync_handoff"](NS(update_cache_from_scheduler=cache_hook), batch, result)
                else:
                    scope["sync_handoff"](NS(update_cache_from_scheduler=cache_hook), batch, result)
        fields = lambda: [result.next_token_ids, result.accept_lens, result.block_accept_lens,
                          result.cap_lens, result.logits_output.hidden_states]
        before = fields()
        if gpu and (handoff is None or overlap):
            result.copy_to_cpu = partial(scope["copy_to_cpu"], result)
            scheduler = NS(copy_stream=copy_stream, forward_stream=producer,
                copy_stream_ctx=torch.cuda.stream(copy_stream), enable_async_d2h_copy=worker,
                async_d2h_worker=worker_impl)
            batch = NS(return_logprob=False, return_hidden_states=c["return_hidden"],
                spec_algorithm=NS(is_dspark=lambda: dspark))
            original = torch.cuda.current_stream()
            scope["_copy_result_to_cpu"](scheduler, result, batch)
            assert torch.cuda.current_stream() == original
            result.copy_done.synchronize()
        else:
            if gpu:
                with torch.cuda.stream(producer):
                    scope["copy_to_cpu"](result, return_logprob=False, return_hidden_states=c["return_hidden"])
                result.copy_done.synchronize()
            else:
                scope["copy_to_cpu"](result, return_logprob=False, return_hidden_states=c["return_hidden"])
        def describe(t, original):
            if t is None: return None
            return [str(t.dtype).removeprefix("torch."), list(t.shape), str(t.device), t.is_pinned(),
                    t is original, t.flatten().to("cpu", torch.int64).tolist()]
        expected.append([*[describe(t, b) for t, b in zip(fields(), before)],
            result.next_draft_input is draft and draft.bonus_tokens is before[0] and
            draft.new_seq_lens is result.new_seq_lens, True])
        if gpu: expected[-1].append(isinstance(result.copy_done, HostCopyDone))
        if handoff is not None:
            # The overlap copy helper above uses a separate metadata view.
            if overlap:
                batch = NS(seq_lens=make(n, torch.int64, 40),
                    seq_lens_cpu=torch.tensor(initial_lengths) if needs_cpu else None,
                    seq_lens_sum=sum(initial_lengths), input_ids=[11], spec_info=None,
                    spec_algorithm=NS(is_none=lambda: False))
                if alias: batch.seq_lens = result.new_seq_lens
                scope["overlap_handoff"](None, batch, result, future_indices=list(range(1, n + 1)))
            expected[-1].append([batch.spec_info is draft, batch.input_ids is None,
                len(cache_updates), batch.seq_lens_cpu.tolist() if needs_cpu else initial_lengths,
                batch.seq_lens_sum, batch.seq_lens is result.new_seq_lens,
                hasattr(draft, "future_indices"), True])
        cases.append(c)
    # Execute the transactional snapshot and two-iteration overlap record.
    scope.update(dataclasses=dataclasses, contextmanager=contextmanager)
    for name in ("_forward_isolation", "record_batch_in_overlap"):
        load("managers/scheduler.py", "e13fb71302ba3b40123ef5950b5595d67e3972988c5e8933d0552b49f79f3ea2",
             name, "Scheduler")
    sampling_path = root / "sglang/srt/sampling/sampling_batch_info.py"
    # copy_for_forward's unchanged fallback; native freezes penalties at construction.
    scope["_fast_copy_enabled"] = lambda: False
    load("sampling/sampling_batch_info.py", "53d716d87cf46d36b5cbb505168b186b0a16056742927ec747139f47c2631a49", "copy_for_forward", "SamplingBatchInfo")
    @dataclasses.dataclass
    class Sampling:
        penalties: object
        penalizer_orchestrator: object = None
        def update_penalties(self): pass
        def copy_for_forward(self): return scope["copy_for_forward"](self)
    @dataclasses.dataclass
    class Input:
        new_seq_lens: object
    @dataclasses.dataclass
    class Batch:
        spec_algorithm: object
        input_ids: object
        seq_lens: object
        spec_info: object
        sampling_info: object
        forward_mode: str = "decode"
    for overlap, fail, n in itertools.product((False, True), (False, True), (0, 1, 8)):
        scheduler = NS(batch_record_ct=0, batch_record_buf=[None, None], uocr_runtime=None)
        record_count = [0]
        def record(batch):
            record_count[0] += 1
            scope["record_batch_in_overlap"](scheduler, batch)
        scheduler.record_batch_in_overlap = record
        refs, observations = [], []
        def run(step):
            lengths = torch.full((n,), step, dtype=torch.int64, device=device)
            draft = Input(lengths)
            refs.append(weakref.ref(draft))
            sampling = Sampling(torch.full((1,), step, dtype=torch.float32, device=device), object())
            batch = Batch(NS(is_none=lambda: False), [step], lengths, draft, sampling)
            threw, snapshot_ok = False, False
            try:
                with scope["_forward_isolation"](scheduler, batch, overlap=overlap):
                    snapshot_ok = (batch.sampling_info is not sampling and
                        batch.sampling_info.penalizer_orchestrator is None and
                        batch.sampling_info.penalties is sampling.penalties and
                        record_count[0] == ((step + 1) if overlap else 0))
                    batch.seq_lens.add_(1)
                    batch.sampling_info.penalties.add_(1)
                    batch.input_ids = [99]
                    batch.forward_mode = "verify"
                    batch.spec_info = Input(None)
                    batch.seq_lens = torch.full_like(lengths, 99)
                    if fail: raise RuntimeError("worker failure")
            except RuntimeError as e:
                assert str(e) == "worker failure"
                threw = True
            return [snapshot_ok, threw, batch.spec_info is draft, batch.forward_mode == "decode",
                batch.input_ids == [step], batch.seq_lens is lengths,
                bool(torch.all(batch.seq_lens == step + 1)), int(sampling.penalties.item()), record_count[0]]
        for step in range(4):
            observation = run(step)
            observation.append([ref() is not None for ref in refs])
            observations.append(observation)
        cases.append(dict(isolation=True, device=device, overlap=overlap, fail=fail, n=n))
        expected.append(observations)
    if gpu: worker_impl.shutdown()
    p = subprocess.run([sys.argv[1]], input="".join(json.dumps(c) + "\n" for c in cases),
                       text=True, capture_output=True)
    if p.returncode:
        print(p.stderr, file=sys.stderr)
        return p.returncode
    actual = [json.loads(line) for line in p.stdout.splitlines()]
    assert len(actual) == len(expected), p.stdout
    for c, a, e in zip(cases, actual, expected):
        assert a == e, (c, a, e)
    print(f"{len(cases)} exact T generation result copies, relay aliases, scheduler handoffs and completion receipts PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
