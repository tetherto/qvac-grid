"""Replay SGLang's DSV4PoolConfigurator with paged V4 KV and FP32 state."""
import ast
import dataclasses
import hashlib
import itertools
import logging
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace, ModuleType
sys.path.append(str(Path(__file__).resolve().parents[2] / "tools"))
from sglang_commit import SGLANG_COMMIT  # noqa: E402

PIN = SGLANG_COMMIT


def main():
    root = os.environ.get("QVAC_GRID_TEST_UPSTREAM_SOURCE")
    if not root or not Path(root).is_dir():
        print("QVAC_GRID_TEST_SKIPPED: set QVAC_GRID_TEST_UPSTREAM_SOURCE")
        return 0
    def source(relative):
        return subprocess.check_output(["git", "-C", root, "show", f"{PIN}:{relative}"])
    relative = "python/sglang/srt/model_executor/pool_configurator.py"
    raw = source(relative)
    nodes = [n for n in ast.parse(raw).body if isinstance(n, (ast.ClassDef, ast.FunctionDef))
             and n.name in {"MemoryPoolConfig", "MemoryPoolConfigurator", "_DSV4PoolSizes",
                            "DSV4PoolConfigurator", "compute_swa_request_cap"}]
    # Physical layout is the actual KVLayout enum, including page padding.
    layout_ns = {}
    exec(source("python/sglang/kernels/ops/attention/dsv4/kv_layout.py"), layout_ns)
    layout = layout_ns["KVLayout"].V4
    module = ModuleType("sglang.srt.mem_cache.deepseek_v4_memory_pool")
    module.select_dsv4_kv_layout = lambda: (layout, None)
    module.resolve_compressed_kv_layout = lambda layout, ratio, option: layout
    module.DSV41_INDEX_PAGE_SIZE = 64
    module._num_dsv4_physical_kv_pages = lambda size, physical, logical: (size + logical + physical - 1) // physical
    sys.modules[module.__name__] = module
    schedule = SimpleNamespace(max_running_requests=1, swa_prefix_tails=None,
        chunked_prefill_size=1024, disable_overlap_schedule=False)
    spec = SimpleNamespace(speculative_algorithm=None, speculative_num_draft_tokens=1)
    memory = SimpleNamespace(disable_radix_cache=False)
    align = lambda value, alignment: (value + alignment - 1) // alignment * alignment
    ns = dict(dataclass=dataclasses.dataclass, Optional=object, logger=logging.getLogger("dsv4"),
        ceil_align=align, ceil_div=lambda a, b: (a + b - 1) // b,
        get_schedule=lambda: schedule, get_spec=lambda: spec, get_memory=lambda: memory,
        get_disagg=lambda: SimpleNamespace(disaggregation_mode="null"),
        get_exec=lambda: SimpleNamespace(kernel=SimpleNamespace(dsv4_attn_backend="flashmla")),
        get_alloc_len_per_decode=lambda: spec.speculative_num_draft_tokens,
        _get_dsv4_compress_state_dtype_sizes=lambda: (4, 4), _is_npu=False,
        envs=SimpleNamespace(SGLANG_SWA_EVICTION_INTERVAL=SimpleNamespace(get=lambda: 128),
            SGLANG_OPT_USE_ONLINE_COMPRESS=SimpleNamespace(get=lambda: False)))
    exec(compile(ast.fix_missing_locations(ast.Module(body=[
        ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0),
        *nodes], type_ignores=[])), relative, "exec"), ns)
    cls = ns["DSV4PoolConfigurator"]
    cases, expected = [], []
    for counts, reqs, chunk, radix, speculative, budget, ratio in itertools.product(
            [(8, 4), (1, 0), (0, 3)], [1, 8, 256], [-1, 1024, 8192],
            [False, True], [False, True], [1, 1 << 28, 1 << 30, 17 << 30],
            [None, .1, .5, 1.]):
        c4, c128 = counts
        schedule.max_running_requests = reqs
        schedule.chunked_prefill_size = chunk
        memory.disable_radix_cache = not radix
        spec.speculative_algorithm = "DSPARK" if speculative else None
        spec.speculative_num_draft_tokens = 6 if speculative else 1
        obj = cls.__new__(cls)
        obj.qk_nope_head_dim, obj.qk_rope_head_dim = 448, 64
        obj.indexer_head_dim, obj.attn_head_dim = 128, 512
        obj.kv_bytes, obj.indexer_bytes_per_token = 584, 132
        obj.context_len, obj.page_size, obj.sliding_window_size = 8192, 256, 128
        obj.stage_owner_layers = {4: list(range(c4)), 128: list(range(c128))}
        obj.num_layers_total = c4 + c128
        obj._unified = obj._unified_fp8 = obj.encoder_replay = False
        obj.c4_shrink_factor = obj.attn_dp_size = 1
        obj.ring_sizes = {4: 16 if speculative else 8, 128: 256 if speculative else 128}
        obj.requested_max_running_requests_per_worker = reqs
        obj.operator_swa_ratio = ratio
        obj.disaggregation_mode = "null"
        obj.swa_ratio = .1 if ratio is None else ratio
        obj.request_window_bytes = 0
        obj.swa_prefix_tails = obj._resolve_swa_prefix_tails()
        obj.swa_cap_tokens = obj._resolve_swa_cap_tokens()
        obj.bytes_per_swa_token = obj._get_bytes_per_swa_token()
        obj.bytes_per_full_token = obj._get_bytes_per_full_token()
        if speculative:
            inflation = (obj.num_layers_total + 1) / obj.num_layers_total
            obj.bytes_per_swa_token *= inflation
            obj.bytes_per_full_token *= inflation
        cases.append(f"{c4+c128} {c4} {c128} 128 {reqs} 8192 {chunk} {int(radix)} {int(speculative)} {budget}")
        if ratio is not None:
            cases[-1] += f" {ratio}"
        try:
            pool = obj.calculate_pool_sizes(budget, 256)
            expected.append([obj.bytes_per_full_token, obj.bytes_per_swa_token,
                obj.swa_cap_tokens if obj.swa_cap_tokens is not None else -1,
                pool.max_total_num_tokens, pool.swa_max_total_num_tokens,
                min(reqs, pool.max_total_num_tokens // 2)])
        except (ValueError, RuntimeError):
            expected.append(None)
    actual = subprocess.check_output([sys.argv[1], "--replay"], text=True,
        input="\n".join(cases) + "\n").splitlines()
    assert len(actual) == len(expected)
    for case, result, reference in zip(cases, actual, expected):
        if reference is None:
            assert result == "error", (case, result, reference)
        else:
            values = list(map(float, result.split()))
            assert all(abs(a - b) <= 1e-9 * max(abs(b), 1) for a, b in zip(values, reference)), (case, values, reference)
    print(f"DSV4 pinned differential: {len(cases)} cases pass; source_sha256={hashlib.sha256(raw).hexdigest()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
