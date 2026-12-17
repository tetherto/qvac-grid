"""Compare production paged V4 descriptors with unchanged SGLang provider methods."""
from __future__ import annotations
import ast
from enum import Enum
import hashlib
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace as S

HASHES = {
    "deepseek_v4_memory_pool.py": "ccad551b22b591721a35ea32824c0d27cfc8892a9689eebca7689e0795cd388d",
    "deepseek_v4_compress_state.py": "859b506a7b235dfecc1f4dd22c5d94972b8924399021df6b023d24bb323fba00",
    "deepseek_v4_buffer_info.py": "571524f48bb791c8ec9d41f73474e1243fb7534b652d78cc774f6f5f10ef707c",
    "device_pool_info.py": "7996321dfcc93e1b17a37328bb620e96d926a1f7ffa2ffc89fd7195a77ff0f74",
    "hicache_storage.py": "ad8d92aa8bd6a8352293b77b4bce63b79d0d06889cb90024677c32e644b7a8ad",
}


def main():
    venv = os.environ.get("QVAC_GRID_TEST_UPSTREAM_VENV")
    python = str(Path(venv, "bin/python")) if venv else None
    if python and not Path(python).is_file():
        print("QVAC_GRID_TEST_SKIPPED: T Python runtime missing")
        return 77
    if venv and Path(sys.prefix).resolve() != Path(venv).resolve():
        os.execv(python, [python, *sys.argv])
    root = os.environ.get("QVAC_GRID_TEST_UPSTREAM_SOURCE")
    if not root or any(not (Path(root) / "python/sglang/srt/mem_cache" / p).is_file() for p in HASHES):
        print("QVAC_GRID_TEST_SKIPPED: T sources required")
        return 77
    try:
        import torch
        import msgspec
    except ImportError:
        print("QVAC_GRID_TEST_SKIPPED: T Torch/msgspec required")
        return 77
    torch.set_num_threads(1)
    trees = {}
    ns = dict(torch=torch, msgspec=msgspec, Enum=Enum)
    for name, sha in HASHES.items():
        raw = (Path(root) / "python/sglang/srt/mem_cache" / name).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == sha, name
        trees[name] = ast.parse(raw)
    future = ast.parse("from __future__ import annotations").body

    def execute(nodes):
        exec(compile(ast.Module(body=future + nodes, type_ignores=[]), "T-provider", "exec"), ns)

    def named(file, name):
        return next(n for n in trees[file].body if getattr(n, "name", None) == name)

    def methods(file, name, wanted):
        cls = named(file, name)
        # Retain method bodies/signatures unchanged; only allocation/runtime
        # context is supplied by the CPU fixture.
        cls.bases = []
        cls.body = [n for n in cls.body if getattr(n, "name", None) in wanted]
        execute([cls])

    execute([named("hicache_storage.py", "PoolName")])
    execute([n for n in trees["deepseek_v4_buffer_info.py"].body if isinstance(n, ast.ClassDef)])
    execute([named("device_pool_info.py", "DevicePoolInfo")])
    execute([named("deepseek_v4_memory_pool.py", "collect_sources_by_ratio")])
    execute([n for n in trees["deepseek_v4_memory_pool.py"].body if isinstance(n, ast.Assign)
             and any(isinstance(t, ast.Name) and t.id == "_DSV4_REGION_NAMES" for t in n.targets)])
    methods("deepseek_v4_memory_pool.py", "DeepSeekV4SingleKVPool", {"paged_buffer_info"})
    methods("deepseek_v4_memory_pool.py", "DeepSeekV4IndexerPool", {"indexer_buffer_info"})
    methods("deepseek_v4_compress_state.py", "CompressStatePool", {"checkpoint_buffer_info"})
    methods("deepseek_v4_memory_pool.py", "DeepSeekV4TokenToKVPool",
            {"_swa_buffer_info", "get_device_pool_infos", "_compressed_pool_infos", "compressed_buffer_info"})

    def kv(count, tokens, slots, global_page=256, head=512, rope=64):
        obj = object.__new__(ns["DeepSeekV4SingleKVPool"])
        obj.page_size = slots
        obj.kv_layout = S(value="v4")
        pages = (tokens + global_page + slots - 1) // slots
        width = (slots * (head + rope + 8) + 575) // 576 * 576
        obj.kv_buffer = [torch.empty((pages, width), dtype=torch.uint8) for _ in range(count)]
        return obj

    low_ratio = "--low-ratio" in sys.argv[2:]

    def reference(case):
        ratios = case["ratios"]
        layers = list(range(len(ratios)))
        obj = object.__new__(ns["DeepSeekV4TokenToKVPool"])
        obj._unified_kv = False
        obj.swa_layer_ids = lambda: layers
        obj.sources_by_ratio = ns["collect_sources_by_ratio"](ratios, case.get("sources", ()), range(len(ratios)))
        obj.index_pools = {}
        obj.compress_state_pools = {}
        obj.indexer_compress_state_pools = {}
        if low_ratio:
            page, index_page = case["page"], case["index_page"]
            obj.swa_kv_pool = kv(len(layers), case["swa"], page, page, case["head"], case["rope"])
            obj.kv_pools = {}
            for ratio, owners in obj.sources_by_ratio.items():
                obj.kv_pools[ratio] = kv(len(owners), case["full"] // ratio, page // ratio,
                                        page, case["head"], case["rope"])
                index = object.__new__(ns["DeepSeekV4IndexerPool"])
                index.index_page_size = index_page
                index_pages = ((case["full"] + page) // ratio + 2 * index_page - 1) // index_page
                # Recorded deviation: V4.1 low-ratio index rows hold FP8 keys and
                # one fp32 scale per token (the reference builds FP4 rows).
                width = index_page * (case["index"] + 4)
                index.index_k_with_scale_buffer = [torch.empty((index_pages, width), dtype=torch.uint8)
                                                   for _ in owners]
                obj.index_pools[ratio] = index
        else:
            obj.swa_kv_pool = kv(len(layers), case["swa"], 256)
            obj.c4_kv_pool = kv(ratios.count(4), case["c4"], 64)
            obj.c128_kv_pool = kv(ratios.count(128), case["c128"], 2)
        if 4 in ratios:
            index = object.__new__(ns["DeepSeekV4IndexerPool"])
            index.index_page_size = 64
            index.index_k_with_scale_buffer = [torch.empty(((case["c4"] + 319) // 64, 8448), dtype=torch.uint8)
                                               for _ in obj.sources_by_ratio[4]]
            obj.index_pools[4] = index
            ring = 16 if case["draft"] else 8
            rows = (case["rows"] + ring + 4) // 4 * 4
            for owner in obj.sources_by_ratio[4]:
                for pools, head in [(obj.compress_state_pools, 512), (obj.indexer_compress_state_pools, 128)]:
                    state = object.__new__(ns["CompressStatePool"])
                    state.request_scoped = False
                    state.ring_size = ring
                    state.kv_score_buffer = S(kv_score=torch.empty((rows, 4 * head)))
                    pools[owner] = state
        result = []
        for info in obj.get_device_pool_infos():
            entry = dict(name=info.pool_name.value, anchor=info.indices_from_pool.value, layers=list(info.layer_ids))
            region = info.buffer_info
            if isinstance(region, ns["DSV4PagedBufferInfo"]):
                entry.update(bytes=region.page_bytes, slots=region.page_slots, layout=region.layout,
                             views=[dict(shape=list(t.shape), stride=list(t.stride())) for t in region.buffers])
            else:
                entry["views"] = [dict(shape=list(s.pages.shape), stride=list(s.pages.stride()), ring=s.ring_size)
                                  for s in region.states]
            result.append(entry)
        return result

    def cases():
        if low_ratio:
            patterns = [([1], [0]), ([2], [0]), ([1, 1, 0, 1], [0, 3]),
                        ([2, 0, 2, 2], [0, 2]), ([2, 1, 2, 1, 0, 2, 1], [0, 1, 5, 6])]
            for (ratios, sources), page, draft, requests, scale, dims in itertools.product(
                    patterns, [128, 256], [0, 6], [1, 7], [1, 3], [(128, 0, 64), (512, 64, 128)]):
                yield dict(ratios=ratios, sources=sources, page=page, index_page=page // 4,
                           draft=draft, requests=requests, full=page * scale, swa=page * (scale + 1),
                           head=dims[0], rope=dims[1], index=dims[2])
        else:
            patterns = [[0], [4], [128], [128, 0, 4], [4, 128, 4, 0, 128], [0, 0, 0]]
            for ratios, draft, rows, size in itertools.product(patterns, [0, 6], [1, 8, 17, 33], [1, 257]):
                yield dict(ratios=ratios, draft=draft, rows=rows, swa=size, c4=size, c128=size)

    count = 0
    with subprocess.Popen(sys.argv[1:], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as proc:
        try:
            for case in cases():
                proc.stdin.write(json.dumps(case) + "\n")
                proc.stdin.flush()
                actual = json.loads(proc.stdout.readline())
                expected = reference(case)
                assert actual == expected, (case, actual, expected)
                count += 1
        finally:
            proc.stdin.close()
            if proc.wait(timeout=30) != 0:
                raise RuntimeError("native descriptor replay failed")
    label = "V4.1 low-ratio" if low_ratio else "V4"
    print(f"{label} production device provider: {count} exact T cases; aliases, retained lifetime and private state checked")
    return 0


if __name__ == "__main__":
    sys.exit(main())
