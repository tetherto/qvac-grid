"""SGLang's actual DFlash input methods; allocator and plan-stream boundary isolated."""
from __future__ import annotations
import ast
import contextlib
import copy
import dataclasses
import functools
import hashlib
import itertools
import json
import logging
import os
from pathlib import Path
import subprocess
import types
from unittest.mock import patch
import sys
from types import SimpleNamespace
from typing import List, Optional, Union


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
    root = Path(source) / "python"
    path = root / "sglang/srt/speculative/dflash_info_v2.py"
    if not path.is_file():
        print("QVAC_GRID_TEST_SKIPPED: target DFlash input source required")
        return 77
    assert hashlib.sha256(path.read_bytes()).hexdigest() == "1aa3d8d88953772a0ccc5c257cd574f781386164dd9128c6b7f53a68389c2198"
    sys.path.insert(0, str(root))
    from sglang.srt.utils.device import is_pin_memory_available
    class SpecInput:
        def __init__(self, **kwargs): self.__dict__.update(kwargs)
    recorded = {}
    def allocate(*args, **kwargs): recorded.update(kwargs)
    scope = dict(torch=torch, dataclass=dataclasses.dataclass, Optional=Optional, List=List,
                 SpecInput=SpecInput, SpecInputType=SimpleNamespace(DFLASH_DRAFT=1),
                 is_pin_memory_available=is_pin_memory_available,
                 _get_overlap_plan_stream=lambda d: (None, contextlib.nullcontext()),
                 get_spec=lambda: SimpleNamespace(speculative_num_draft_tokens=8),
                 page_aligned_decode_alloc_lens=lambda reqs, **kw: (recorded["cur"], recorded["nxt"], 0),
                 add_spec_decode_headroom_pages=lambda batch, nxt, needed, **kw: (nxt, needed),
                 alloc_for_spec_decode=allocate)
    cls = next(n for n in ast.parse(path.read_text()).body if isinstance(n, ast.ClassDef) and n.name == "DFlashDraftInputV2")
    future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[future, cls], type_ignores=[])), str(path), "exec"), scope)
    Input = scope["DFlashDraftInputV2"]
    batch_path = root / "sglang/srt/managers/schedule_batch.py"
    assert hashlib.sha256(batch_path.read_bytes()).hexdigest() == "4493f7dad287c713d68d69bcf4c517eb8ed48be3678a1c92bdaf07aeee37f50a"
    from sglang.srt.model_executor.forward_mode import CaptureHiddenMode, ForwardMode
    batch_class = next(n for n in ast.parse(batch_path.read_text()).body
                       if isinstance(n, ast.ClassDef) and n.name == "ScheduleBatch")
    methods = [n for n in batch_class.body if isinstance(n, ast.FunctionDef)
               and n.name in ("filter_batch", "merge_batch", "prepare_for_decode")]
    batch_scope = dict(torch=torch, Optional=Optional, Union=Union, List=List,
        Req=SimpleNamespace, strip_beam_tail=lambda b: None,
        is_pin_memory_available=is_pin_memory_available, CaptureHiddenMode=CaptureHiddenMode,
        ForwardMode=ForwardMode,
        get_batch_return_hidden_states_mode=lambda rows: CaptureHiddenMode.NULL)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[future, *methods], type_ignores=[])),
                 str(batch_path), "exec"), batch_scope)
    spec_path = root / "sglang/srt/speculative/spec_utils.py"
    assert hashlib.sha256(spec_path.read_bytes()).hexdigest() == "4c8c42564a052347487dd7cf675b3562695ac8d92237d121dfc115a68aea0151"
    spec_prepare = next(n for n in ast.parse(spec_path.read_text()).body
        if isinstance(n, ast.FunctionDef) and n.name == "spec_prepare_for_decode")
    spec_scope = dict(get_exec=lambda: SimpleNamespace(mamba=SimpleNamespace(
        enable_mamba_extra_buffer_lazy=False)))
    exec(compile(ast.fix_missing_locations(ast.Module(body=[future, spec_prepare], type_ignores=[])),
        str(spec_path), "exec"), spec_scope)
    spec_module = types.ModuleType("sglang.srt.speculative.spec_utils")
    spec_module.spec_prepare_for_decode = spec_scope["spec_prepare_for_decode"]
    reset_fields = ("mamba_track_seqlens_cpu", "input_embeds", "replace_embeds", "replace_positions",
        "mamba_cow_src_indices", "mamba_cow_dst_indices", "mamba_clear_indices", "mamba_track_mask_cpu")
    def preparation_snapshot(b):
        return [b.forward_mode == ForwardMode.DECODE, [getattr(b, key) is None for key in reset_fields],
            b.input_ids, b.seq_lens, b.seq_lens_sum, b.mamba_track_indices, b.positions, len(b.reqs)]
    def schedule_prepare(op):
        calls = []
        def prepare(b):
            calls.append(preparation_snapshot(b))
            if op["fail"]: raise RuntimeError("prepare failure")
            b.seq_lens, b.seq_lens_sum = [101], 101
        input = SimpleNamespace(prepare_for_decode=prepare) if op["has_input"] else None
        batch = SimpleNamespace(spec_info=input, forward_mode=ForwardMode.EXTEND,
            reqs=[object() for _ in range(op["n"])], input_ids=[17], seq_lens=[19], seq_lens_sum=19,
            mamba_track_indices=[23], positions=[29],
            spec_algorithm=SimpleNamespace(is_none=lambda: False, is_dflash_family=lambda: True))
        for key in reset_fields: setattr(batch, key, None)
        results = []
        with patch.dict(sys.modules, {spec_module.__name__: spec_module}):
            for iteration in range(2):
                for bit, key in enumerate(reset_fields):
                    if op["bits"] & (1 << bit): setattr(batch, key, object())
                failed = False
                try: batch_scope["prepare_for_decode"](batch)
                except (RuntimeError, AttributeError): failed = True
                results.append([failed, preparation_snapshot(batch), batch.spec_info is input])
        return [calls, results]
    def batch_for(s, n):
        batch = SimpleNamespace(spec_info=s, device=device,
            reqs=[SimpleNamespace(rid=i, finished=lambda: False, return_logprob=False,
                grammar=None, sampling_params=SimpleNamespace(top_k=1)) for i in range(n)],
            model_config=SimpleNamespace(is_encoder_decoder=False), multimodal_inputs=None,
            input_ids=None, seq_lens_cpu=None, return_logprob=False, has_grammar=False,
            return_hidden_states_mode=CaptureHiddenMode.NULL, is_prefill_only=False,
            sampling_info=SimpleNamespace(filter_batch=lambda *a: None,
                merge_batch=lambda *a: None, refresh_top_k_flags=lambda *a: None))
        for name in ("req_pool_indices", "seq_lens", "orig_seq_lens"):
            setattr(batch, name, torch.arange(n, device=device))
        batch.req_pool_indices_cpu = torch.arange(n)
        return batch
    alloc_path = root / "sglang/srt/mem_cache/allocation_sizing.py"
    assert hashlib.sha256(alloc_path.read_bytes()).hexdigest() == "e761348aa072e75551cb2a86f9a0faca23777a32af7a010cc8f064fe03fec4bb"
    allocation_names = {"page_aligned_decode_alloc_lens", "_spec_decode_headroom_pages", "add_spec_decode_headroom_pages"}
    allocation_nodes = [n for n in ast.parse(alloc_path.read_text()).body
                        if isinstance(n, ast.FunctionDef) and n.name in allocation_names]
    assert {n.name for n in allocation_nodes} == allocation_names
    policy = {}
    def fit(allocator, demand):
        policy["demands"].append(demand)
        return demand <= policy["capacity"]
    alloc_scope = dict(functools=functools, List=List, tokens_fit=fit,
        logger=logging.getLogger("headroom-oracle"), envs=SimpleNamespace(
            SGLANG_OPT_SPEC_DECODE_HEADROOM_PAGES=SimpleNamespace(
                get=lambda: policy["pages"], is_set=lambda: False)))
    exec(compile(ast.fix_missing_locations(ast.Module(body=[future, *allocation_nodes], type_ignores=[])),
                 str(alloc_path), "exec"), alloc_scope)
    stub_plan, stub_headroom = scope["page_aligned_decode_alloc_lens"], scope["add_spec_decode_headroom_pages"]
    names = ("topk_p", "topk_index", "bonus_tokens", "new_seq_lens", "hidden_states", "nxt_kv_lens_cpu", "future_indices")
    scratch = tuple("_prepare_" + n + "_buf" for n in ("batch_seq_lens_cpu", "cur_kv_lens_cpu", "nxt_kv_lens_cpu", "cur_kv_lens_gpu", "nxt_kv_lens_gpu"))
    scalars = ("max_top_k", "uniform_top_k_value", "nxt_kv_lens_sum", "verify_token_budget", "num_tokens_per_req", "num_tokens_for_logprob_per_req")
    def descriptor(t):
        return None if t is None else [str(t.dtype).removeprefix("torch."), list(t.shape), str(t.device), t.is_pinned()]
    def tensor_snapshot(t):
        return None if t is None else [descriptor(t), t.flatten().long().tolist()]
    def snapshot(s):
        return [[tensor_snapshot(getattr(s, n)) for n in names], [getattr(s, n) for n in scalars],
                [descriptor(getattr(s, n)) for n in scratch]]
    def tensor(v, dtype=torch.int64, dev=device):
        return None if v is None else torch.tensor(v, dtype=dtype, device=dev)
    def make(c):
        n, width, offset = (c[k] for k in ("n", "width", "offset"))
        s = Input.create_idle_input(torch.device(device))
        s.topk_p = (torch.arange(n*width, device=device, dtype=torch.float32)+offset).reshape(n, width)
        s.topk_index = (torch.arange(n*width, device=device)+offset+10).reshape(n, width)
        s.hidden_states = (torch.arange(n*width, device=device, dtype=torch.float16)+offset+20).reshape(n, width)
        s.bonus_tokens = torch.arange(n, device=device)+offset+30
        s.new_seq_lens = torch.arange(n, device=device)+offset+40
        s.future_indices = tensor(c["future"])
        s.nxt_kv_lens_cpu = tensor(c["nxt"], torch.int32, "cpu")
        s.nxt_kv_lens_sum = None if c["nxt"] is None else sum(c["nxt"])
        s.max_top_k, s.uniform_top_k_value, s.verify_token_budget = c["max_top_k"], c["uniform"], 17
        return s
    def oracle(c):
        states = [make(s) for s in c["states"]]
        result = []
        for op in c["ops"]:
            s = states[op["state"]]; before = [getattr(s, n) for n in scratch]
            extra, status = None, "ok"
            try:
                name = op["op"]
                if name == "schedule_prepare":
                    extra = schedule_prepare(op)
                elif name == "idle":
                    s = states[op["state"]] = Input.create_idle_input(torch.device(device))
                elif name in ("schedule_filter", "schedule_merge"):
                    batch = batch_for(s, op["n"])
                    queued = copy.copy(batch)
                    if name == "schedule_filter":
                        if op["explicit"]:
                            batch_scope["filter_batch"](batch, keep_indices=op["ids"])
                        else:
                            excluded = [batch.reqs[i] for i in op["excluded"]]
                            for i in op["finished"]: batch.reqs[i].finished = lambda: True
                            batch_scope["filter_batch"](batch, reqs_to_exclude=
                                (excluded[0] if excluded else None) if op["single"] else excluded)
                    else:
                        batch_scope["merge_batch"](batch, batch_for(states[op["other"]], op["other_n"]))
                    extra = [[r.rid for r in batch.reqs], len(queued.reqs), batch.spec_info is queued.spec_info]
                elif name == "filter":
                    ids = tensor(op["ids"])
                    if op["strided"]: ids = torch.stack((ids, ids), 1).select(1, 0)
                    s.filter_batch(ids, op["cpu_ids"])
                elif name == "merge": s.merge_batch(states[op["other"]])
                elif name == "ensure": s._ensure_prepare_length_buffers(op["n"], torch.device(op["device"]))
                elif name == "mutate_nxt": s.nxt_kv_lens_cpu.add_(op["delta"])
                elif name in ("prepare", "allocation"):
                    recorded.clear()
                    if name == "allocation":
                        policy.update(pages=op["pages"], capacity=op["capacity"], demands=[])
                        alloc_scope["_spec_decode_headroom_pages"].cache_clear()
                        scope["page_aligned_decode_alloc_lens"] = alloc_scope["page_aligned_decode_alloc_lens"]
                        scope["add_spec_decode_headroom_pages"] = alloc_scope["add_spec_decode_headroom_pages"]
                        scope["get_spec"] = lambda: SimpleNamespace(speculative_num_draft_tokens=op["block"])
                    else:
                        recorded.update(cur=op["cur"], nxt=op["nxt"])
                        scope["page_aligned_decode_alloc_lens"], scope["add_spec_decode_headroom_pages"] = stub_plan, stub_headroom
                        scope["get_spec"] = lambda: SimpleNamespace(speculative_num_draft_tokens=8)
                    reqs = [SimpleNamespace(kv=SimpleNamespace(kv_committed_len=length,
                        kv_allocated_len=op["allocated"][i] if name == "allocation" else 0),
                        sampling_params=SimpleNamespace(top_k=k), decode_batch_idx=0)
                        for i, (length, k) in enumerate(zip(op["committed"], op["top"]))]
                    batch = SimpleNamespace(device=torch.device(op["device"]), reqs=reqs,
                        batch_size=lambda: len(reqs), maybe_evict_swa=lambda: None,
                        token_to_kv_pool_allocator=SimpleNamespace(page_size=op.get("page", 1)),
                        hisparse_coordinator=object() if op.get("hisparse") else None,
                        tree_cache=None, req_to_token_pool=SimpleNamespace(
                            req_to_token=SimpleNamespace(shape=(1, op.get("row_cap", 0)))), req_pool_indices=None)
                    s.prepare_for_decode(batch)
                    if reqs:
                        extra = [tensor_snapshot(batch.seq_lens_cpu),
                            *[tensor_snapshot(recorded[n]) for n in ("cur_kv_lens_cpu", "nxt_kv_lens_cpu", "cur_kv_lens", "nxt_kv_lens")],
                            batch.seq_lens_sum, s.nxt_kv_lens_sum]
                        if name == "allocation": extra += [recorded["num_needed_tokens"], policy["demands"]]
                elif name != "snapshot": raise ValueError(name)
            except (AssertionError, IndexError, RuntimeError, ValueError): status = "error"
            result.append([status, [snapshot(s) for s in states], extra,
                           [a is not None and a is getattr(s, n) for a, n in zip(before, scratch)]])
        return result
    def state(n=8, width=3, offset=0, nxt=True, future=False):
        return dict(n=n, width=width, offset=offset, nxt=[20+i for i in range(n)] if nxt else None,
                    future=[100+i for i in range(n)] if future else None, max_top_k=7, uniform=3)
    def op(name, state=0, **kwargs): return dict(op=name, state=state, **kwargs)
    cases = []
    for n, width, future, nxt, cpu in itertools.product((0, 1, 8), (0, 1, 3), (False, True), (False, True), (False, True)):
        ids = [n-1, 0, 0] if n else []
        ops = [op("snapshot"), op("filter", ids=ids, cpu_ids=list(reversed(ids)) if cpu else None, strided=True),
               op("filter", ids=[], cpu_ids=[] if cpu else None, strided=False), op("idle")]
        cases.append(dict(device=device, states=[state(n, width, future=future, nxt=nxt)], ops=ops))
    for n1, n2, f1, f2, k1, k2 in itertools.product((0, 3), (0, 5), (False, True), (False, True), (False, True), (False, True)):
        states = [state(n1, future=f1, nxt=k1), state(n2, offset=9, future=f2, nxt=k2)]
        ops = [op("merge", other=1)]
        if k2: ops += [op("mutate_nxt", state=1, delta=3), op("snapshot")]
        cases.append(dict(device=device, states=states, ops=ops))
    # Scratch capacities, no-op idle prepare, host/device migration, committed
    # vs reserved metadata, and uniform/nonuniform (including disabled) top-k.
    for future, top_mode in itertools.product((False, True), range(4)):
        ops = []
        for n in (0, 1, 8, 33, 0, 65, 2):
            top = [(-1, 0, 1, 50)[top_mode]]*n if top_mode < 3 else [i % 3-1 for i in range(n)]
            ops.append(op("prepare", committed=[2**31+i for i in range(n)], cur=[100+i for i in range(n)],
                          nxt=[200+i for i in range(n)], top=top, device=device))
        for dev in (("cpu", device) if gpu else (device,)):
            for n in (0, 1, 129, 3): ops.append(op("ensure", n=n, device=dev))
        cases.append(dict(device=device, states=[state(future=future)], ops=ops))
    # Empty shapes/dtypes are observable; unlike ordinary filter/merge, the
    # future branch leaves the legacy fields (including incompatible widths) alone.
    for future in (False, True):
        cases.append(dict(device=device, states=[state(width=1, future=future), state(width=3, future=future)],
                          ops=[op("merge", other=1)]))
    if not gpu:
        cases.append(dict(device=device, states=[state()], ops=[op("filter", ids=[100], cpu_ids=None, strided=False)]))
    # Full ScheduleBatch methods delegate lifecycle to the actual input.
    # Empty/all-row short circuits intentionally do not filter draft tensors.
    for n, future_indices, nxt in itertools.product((0, 1, 8), (False, True), (False, True)):
        filters = [[], list(range(n)), list(reversed(range(n)))]
        if n > 1: filters += [[n-1, 0], [0, 0, n-1]]
        for ids in filters:
            cases.append(dict(device=device, states=[state(n, future=future_indices, nxt=nxt)],
                ops=[op("schedule_filter", n=n, ids=ids, explicit=True)]))
        for single in (False, True):
            cases.append(dict(device=device, states=[state(n, future=future_indices, nxt=nxt)],
                ops=[op("schedule_filter", n=n, ids=[], explicit=False, single=single,
                    excluded=[0] if n else [], finished=[n-1] if n > 1 else [])]))
    for n, m, future_indices, nxt in itertools.product((0, 3), (0, 5), (False, True), (False, True)):
        cases.append(dict(device=device, states=[state(n, future=future_indices, nxt=nxt),
            state(m, offset=9, future=future_indices, nxt=nxt)],
            ops=[op("schedule_merge", n=n, other=1, other_n=m)]))
    # Real reservation/headroom functions, with allocation itself recorded.
    # Multiple prepares exercise grow/shrink/idle and reused pinned staging.
    for page, pages, hisparse, capacity in itertools.product((1, 16, 64), (-1, 0, 1, 8, 19), (False, True), (0, 10**7)):
        ops = []
        for n, block in ((0, 0), (1, 1), (8, 8), (33, 17), (2, 8), (0, -1)):
            committed = [100 + i * 17 for i in range(n)]
            allocated = [((v + page-1)//page + (i % 3)*10)*page for i, v in enumerate(committed)]
            ops.append(op("allocation", committed=committed, allocated=allocated,
                top=[i % 4 - 1 for i in range(n)], block=block, page=page,
                pages=pages, row_cap=1023, capacity=capacity, hisparse=hisparse, device=device))
        cases.append(dict(device=device, states=[state()], ops=ops))
    # Inclusive capacity boundary: need16 + batch page16 + 4*extra16 = 96.
    # Also cover no allocation, row caps, and never shrinking mapped rows.
    for capacity, allocated, row_cap in itertools.product((95, 96, 97), (16, 32, 128), (32, 48, 63, 127)):
        cases.append(dict(device=device, states=[state()], ops=[op("allocation",
            committed=[16], allocated=[allocated], top=[1], block=8, page=16,
            pages=1, row_cap=row_cap, capacity=capacity, hisparse=False, device=device)]))
    for block in (0, -1):
        cases.append(dict(device=device, states=[state()], ops=[op("allocation",
            committed=[16], allocated=[16], top=[1], block=block, page=16,
            pages=1, row_cap=63, capacity=96, hisparse=False, device=device)]))
    # Actual ScheduleBatch -> spec_utils dispatch, with the allocator-owned
    # method recorded. Check clearing before dispatch, retained fields, missing
    # input, exceptions and repeated preparation even for idle row sets.
    for n, bits, fail, has_input in itertools.product((0, 1, 8), (0, 1, 85, 170, 255), (False, True), (False, True)):
        cases.append(dict(device=device, states=[state()], ops=[op("schedule_prepare",
            n=n, bits=bits, fail=fail, has_input=has_input)]))
    expected = [oracle(c) for c in cases]
    process = subprocess.run([sys.argv[1]], input="".join(json.dumps(c)+"\n" for c in cases), text=True, capture_output=True)
    if process.returncode:
        print(process.stderr[-8000:]); return process.returncode
    actual = [json.loads(line) for line in process.stdout.splitlines()]
    assert len(actual) == len(expected), (len(actual), len(expected))
    for i, (want, got) in enumerate(zip(expected, actual)):
        if want != got:
            for step, (w, g) in enumerate(zip(want, got)):
                if w != g:
                    print("case", i, "step", step, json.dumps(cases[i])); print("T:", w); print("N:", g); return 1
            raise AssertionError((i, want, got))
    print(f"{len(cases)} {device} input-state scenarios / {sum(len(c['ops']) for c in cases)} operations exact vs T")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
