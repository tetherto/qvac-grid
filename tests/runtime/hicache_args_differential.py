"""Execute SGLang's unchanged HiCache hooks against the native argument group.

The resolution publisher mutates a live bag, as resolving_view observes it.
External-linker construction is outside this feature: its branch is inactive.
No model, allocation, CLI activation or serving acceptance is implied.
"""
import ast
import hashlib
import itertools
import json
import logging
import os
from pathlib import Path
import random
import subprocess
import sys
from types import ModuleType, SimpleNamespace

FILES = {
    "hicache_hook.py": "8d86bd01a2ddd8af38287f185e5bbdebe2da45fc33495e7c19e15fc3c6e2cca3",
    "fields/memory.py": "2df65ad0e57ffb5a03b3060e3e7a99ed42dac49c4ff03d432e43d476b927c3f1",
}


def main():
    root = os.environ.get("QVAC_GRID_TEST_UPSTREAM_SOURCE")
    if not root or any(not (Path(root) / "python/sglang/srt/arg_groups" / f).is_file() for f in FILES):
        print("QVAC_GRID_TEST_SKIPPED: T argument sources required")
        return 77
    trees = {}
    for name, digest in FILES.items():
        source = (Path(root) / "python/sglang/srt/arg_groups" / name).read_bytes()
        assert hashlib.sha256(source).hexdigest() == digest, name
        trees[name] = ast.parse(source)
    defaults = {}
    for node in ast.walk(trees["fields/memory.py"]):
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            name = node.target.id
            if name.startswith("hicache_") or name == "enable_hierarchical_cache":
                defaults[name] = ast.literal_eval(node.value)

    def declare(a, _source, **updates):
        vars(a).update(updates)

    linker = ModuleType("sglang.srt.mem_cache.unified_cache.linker_config")
    linker.UnifiedCacheLinkerConfig = None
    linker.parse_linker_load_options = lambda _: (None, None, None)
    sys.modules[linker.__name__] = linker
    logger = logging.getLogger("hicache-args-test")
    logger.disabled = True
    ns = {"Any": object, "resolving_view": lambda a: a, "declare_resolution": declare,
          "use_mla_backend": lambda a: a.use_mla_backend, "logger": logger}
    functions = [n for n in trees["hicache_hook.py"].body if isinstance(n, ast.FunctionDef)]
    exec(compile(ast.Module(body=functions, type_ignores=[]), "T/hicache_hook.py", "exec"), ns)
    context = dict(disaggregation_mode="null", disaggregation_decode_enable_offload_kvcache=False,
                   disaggregation_decode_retraction_backup=None, disaggregation_decode_host_receive_threshold=1.0,
                   dcp_size=1, speculative_algorithm=None, enable_lmcache=False, enable_hisparse=False,
                   enable_unified_memory=False, use_mla_backend=False,
                   unified_cache_external_linker_config=None, unified_cache_external_linker_backend="dynamic",
                   enable_linker_mla_dedup=False, enable_unified_cache_external_linker=False)
    cases = [{"phase": "both", "fields": {}}]

    def add(**fields):
        cases.append({"phase": "both", "fields": fields})

    # Complete layout/IO/storage matrix, including disabled-path preservation
    # and unified-memory rewrites after storage chooses a page layout.
    for enabled, layout, io, storage, unified, scheme in itertools.product(
            [False, True], ["layer_first", "page_first", "page_first_direct", "page_first_kv_split",
                            "layer_first_kv_split", "page_head", "page_unified"],
            ["kernel", "direct", "kernel_ascend"],
            [None, "file", "mooncake", "npu_memcache"], [False, True], ["rank-suffix", "unified"]):
        add(enable_hierarchical_cache=enabled, hicache_mem_layout=layout, hicache_io_backend=io,
            hicache_storage_backend=storage, enable_unified_memory=unified, hicache_storage_key_scheme=scheme)
    for mode, ratio, size, fraction, disagg in itertools.product(
            ["cache", "buffer_only", "unknown"], [None, 0., 1.2, 2., -1.], [-1, 0, 1],
            [None, -.1, 0., .2, .8, 1., 1.1], ["null", "decode", "prefill"]):
        add(enable_hierarchical_cache=True, hicache_host_memory_mode=mode, hicache_ratio=ratio,
            hicache_size=size, hicache_host_memory_fraction=fraction, disaggregation_mode=disagg)
    for enabled, offload, disagg, backup, receive, storage, mode, policy, dcp, algorithm, mla in itertools.product(
            [False, True], [False, True], ["null", "decode"], [None, "host_pool", "none"], [.5, 1.],
            [None, "file", "mooncake"], ["cache", "buffer_only"], ["write_back", "write_through_selective"],
            [1, 2], [None, "EAGLE", "DSPARK", "DFLASH"], [False, True]):
        add(enable_hierarchical_cache=enabled, disaggregation_decode_enable_offload_kvcache=offload,
            disaggregation_mode=disagg, disaggregation_decode_retraction_backup=backup,
            disaggregation_decode_host_receive_threshold=receive, hicache_storage_backend=storage,
            hicache_host_memory_mode=mode, hicache_write_policy=policy, dcp_size=dcp,
            speculative_algorithm=algorithm, use_mla_backend=mla)
    rng = random.Random(999)
    for _ in range(1500):
        add(enable_hierarchical_cache=True, hicache_storage_backend=rng.choice([None, "file", "mooncake"]),
            hicache_storage_key_scheme=rng.choice(["rank-suffix", "unified"]),
            hicache_storage_head_partition=rng.choice([None, 0, -1, 1, 4]),
            hicache_storage_layer_partition=rng.choice([None, 0, -1, 1, 4]),
            enable_hisparse=rng.choice([False, True]), enable_lmcache=rng.choice([False, True]),
            dcp_size=rng.choice([1, 2, 4]), use_mla_backend=rng.choice([False, True]),
            speculative_algorithm=rng.choice([None, "EAGLE", "DSPARK", "DFLASH"]))
    # Invoking active normalization without the earlier ratio hook must reject
    # unsized non-decode pools; defaulting is not duplicated inside handle.
    cases += [{"phase": "active", "fields": {"enable_hierarchical_cache": enabled,
               "hicache_host_memory_mode": mode}} for enabled, mode in itertools.product(
                   [False, True], ["cache", "buffer_only", "unknown"])]
    # Rank transport must preserve null/empty strings, JSON text and int64
    # counters even when the feature is off and the hook leaves them alone.
    for extra, storage in itertools.product([None, "", '{"path":"a b/\\\"c\\\""}'], [None, ""]):
        add(hicache_storage_backend_extra_config=extra, hicache_storage_backend=storage,
            hicache_storage_prefetch_policy="best_effort",
            hicache_storage_prefetch_retry_poll_interval=9007199254740993,
            hicache_storage_prefetch_retry_max_attempts=17,
            hicache_storage_head_partition=9007199254740993,
            hicache_storage_layer_partition=None)
    expected = []
    for case in cases:
        a = SimpleNamespace(**(defaults | context | case["fields"]))
        error = message = ""
        try:
            if case["phase"] != "active":
                ns["handle_hicache_ratio_default"](a)
            if case["phase"] != "ratio":
                ns["handle_hicache"](a)
        except (ValueError, NotImplementedError) as e:
            error, message = type(e).__name__, str(e)
        expected.append(dict(fields={k: getattr(a, k) for k in defaults}, error=error, message=message))
    run = subprocess.run([sys.argv[1]], input="".join(json.dumps(c) + "\n" for c in cases),
                         text=True, capture_output=True, check=True)
    actual = [json.loads(line) for line in run.stdout.splitlines()]
    assert len(actual) == len(expected), (len(actual), len(expected), run.stderr)
    for i, (native, upstream) in enumerate(zip(actual, expected)):
        assert native == upstream, (i, cases[i], native, upstream)
    print(f"{len(cases)} exact T HiCache argument cases: defaults, rewrites, errors and partial resolution")
    return 0


if __name__ == "__main__":
    sys.exit(main())
