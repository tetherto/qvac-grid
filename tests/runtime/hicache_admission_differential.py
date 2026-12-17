"""Execute SGLang's admission/selection/static budget methods unchanged; no DMA oracle."""
import ast
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from enum import Enum, auto
import hashlib
import itertools
import logging
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace as NS


def main():
    source = os.environ.get("QVAC_GRID_TEST_UPSTREAM_SOURCE")
    if not source:
        print("QVAC_GRID_TEST_SKIPPED: T sources missing")
        return 77
    root = Path(source) / "python/sglang/srt"
    sources = {
        "managers/schedule_policy.py": "3113cbeaae724e6903fe6ba7d241cb6f2354d52bdc0e9ae2d9075346556466e3",
        "mem_cache/prefill_budget.py": "5fbe7c32f7cf6faf839b0ff1463e9c62b64d59ca1b75d2249202226c5a3e4278",
    }
    modules = {}
    for name, digest in sources.items():
        path = root / name
        if not path.is_file():
            print("QVAC_GRID_TEST_SKIPPED: T sources missing")
            return 77
        raw = path.read_bytes()
        assert hashlib.sha256(raw).hexdigest() == digest, name
        modules[name] = ast.parse(raw)
    class Tree:
        disable = False
        buffer_pipeline = None
        linker = None
        def load_back_is_cache_owned(self): return True
    ns = dict(dataclass=dataclass, Enum=Enum, auto=auto, nullcontext=nullcontext,
              capacity_decision=lambda f: f, UnifiedRadixCache=Tree,
              InitLoadBackParams=lambda **kw: NS(**kw), CLIP_MAX_NEW_TOKENS=4096,
              is_cp_sharded_padded=lambda: False, is_swa_req_ring=lambda _: False,
              logger=logging.getLogger(__name__))
    declarations = ast.parse("from __future__ import annotations").body
    for node in modules["mem_cache/prefill_budget.py"].body:
        if isinstance(node, ast.FunctionDef) and node.name in {"estimate_swa_kv_tokens", "_single_window_hit"}:
            declarations.append(node)
        if isinstance(node, ast.ClassDef) and node.name in {"PrefillBudget", "SWAPrefillBudget"}:
            declarations.append(node)
    methods = {"add_one_req", "_select_prefill_admission", "_prefill_charge",
               "_state_slots_for_req", "_request_rows_for_req", "_swa_new_tokens",
               "_check_prefill_budget", "_refused"}
    for node in modules["managers/schedule_policy.py"].body:
        if isinstance(node, ast.ClassDef) and node.name in {"AddReqResult", "_PrefillAdmission"}:
            declarations.append(node)
        if isinstance(node, ast.ClassDef) and node.name == "PrefillAdder":
            node.bases = []
            node.body = [n for n in node.body if isinstance(n, ast.FunctionDef) and n.name in methods]
            declarations.append(node)
    exec(compile(ast.fix_missing_locations(ast.Module(declarations, [])), "T-admission", "exec"), ns)
    cases, expected = [], []
    for page, window, chunk, shape, mode, tight in itertools.product(
            (1, 4), (0, 16), (0, 16, 32), (0, 1, 2, 3), (-1, 0, 1, 2, 3), (0, 1, 2)):
        length, prefix = 64, 8
        host = 16 if shape < 2 else 0
        side = 8 if shape in (1, 2) else 0
        result = {-1: -1, 0: 0, 1: host, 2: 32, 3: 4}[mode]
        capacity = (256, 64, 72)[tight]
        swa_capacity = 64 if tight != 2 else 32
        deduction = 16 if mode == 0 and tight else 0
        cases.append((page, window, capacity, swa_capacity, chunk, length,
                      prefix, host, side, result, deduction))
        tree = Tree()
        counts = NS(loads=0, locks=0, committed=None, capacity=capacity)
        allocator = NS(page_size=page, available_size=lambda: counts.capacity,
                       full_available_size=lambda: counts.capacity, size_swa=swa_capacity,
                       swa_available_size=lambda: swa_capacity)
        tree.supports_mamba = lambda: False
        tree.evictable_size = tree.full_evictable_size = lambda: 0
        tree.sliding_window_size = window
        budget = ns["SWAPrefillBudget" if window else "PrefillBudget"](allocator, tree)
        # The fixture supplies the static window's current free/evictable
        # count; no Python CUDA module is imported to identify its pool name.
        budget._window_evictable = lambda: 0
        adder = ns["PrefillAdder"]()
        adder.memory_budget = budget
        adder.tree_cache = tree
        adder.page_size = page
        adder.per_req_token_overhead = page
        adder.prefill_max_requests = None
        adder.chunked_req_waits = False
        adder.prefill_delayer_single_pass = None
        adder.kv_shard_scratch_spec = None
        adder.exact_chunk_fill = False
        adder.dllm_config = None
        adder.can_run_list = []
        adder.rem_input_tokens = 16384
        adder.rem_chunk_tokens = chunk or None
        adder.ceil_paged_tokens = budget.ceil_paged_tokens
        adder._request_slot_reserve_for_req = lambda *a, **kw: 0
        adder._replay_len = lambda *a: 0
        adder._check_prefill_tile_budget = lambda *a: None
        adder._defer_staged_for_capacity_if_idle = lambda *a, **kw: None
        adder.budget_state = lambda: ns["AddReqResult"].CONTINUE
        req = NS(rid="hit", prefix_len=prefix, host_hit_length=host,
                 mamba_host_hit_length=0, window_host_hit_lengths={"window": side} if side else {},
                 host_loaded_length=0, last_node=1, best_match_node=2,
                 full_untruncated_fill_ids=[1]*length, output_ids=[],
                 sampling_params=NS(ignore_eos=False, max_new_tokens=8))
        req.needs_host_load_back = lambda: host > 0 or side > 0
        protected = [0]
        req.kv = NS(protect_prefix=lambda n: protected.__setitem__(0, n))
        @contextmanager
        def lock_node(node, lock_host=False):
            if not lock_host: counts.locks += 1
            try: yield
            finally:
                if not lock_host: counts.locks -= 1
        adder._lock_node = lock_node
        def load(params):
            assert counts.locks == 1
            counts.loads += 1
            counts.capacity -= deduction
            return None if result == -1 else (result, 2)
        tree.init_load_back = load
        def commit(req, admission, state):
            assert counts.locks == 1
            assert req.prefix_len == admission.prefix_len
            counts.committed = (admission.prefix_len, admission.prefix_len + admission.extend_len,
                                admission.max_new_tokens)
        adder._commit_prefill_admission = commit
        error = False
        try: adder.add_one_req(req, False, None)
        except RuntimeError: error = True
        assert counts.locks == 0
        expected.append((int(error), counts.loads, int(counts.committed is not None),
                         *(counts.committed or (-1, -1, -1)),
                         req.host_loaded_length, protected[0]))
    proc = subprocess.run([sys.argv[1]], input="".join(" ".join(map(str, row))+"\n" for row in cases),
                          text=True, capture_output=True, check=True)
    actual = [tuple(map(int, row.split())) for row in proc.stdout.splitlines()]
    assert len(actual) == len(expected), (len(actual), len(expected), proc.stderr)
    for case, got, want in zip(cases, actual, expected):
        assert got == want, (case, got, want)
    print(f"T admission exact: {len(cases)} cases; FULL/SWA, host success/decline/defer/partial, chunk and capacity bounds")
    return 0

if __name__ == "__main__":
    sys.exit(main())
