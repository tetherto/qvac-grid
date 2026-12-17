"""Execute upstream's unchanged typed host payload methods with CPU allocations.

Finished capacity/descriptors replace constructor sizing/registration only.
No CUDA kernel or transfer method is mocked or exercised.
"""
from __future__ import annotations

import abc
import ast
from collections import Counter
from enum import Enum
from functools import wraps
import hashlib
import json
import logging
import os
from pathlib import Path
import random
import subprocess
import sys
import threading
from types import SimpleNamespace

SOURCES = {
    "memory_pool_host.py": "f0e7aa5085a89b092d2c3c52102a75f2190284548552cf36df13efb5b3eede30",
    "pool_host/base.py": "16e107882176dc97d892e80a0048177993cb4ac260b396887c74d35fd4b94812",
    "pool_host/mha.py": "98317f28efefb5ae37456b1da85375bae12d802cf6fa137ca7351f75feb0762e",
    "pool_host/mamba.py": "6cb170e384286e15a6dbf7455ff620d725ab217ba75b13754ee5f92dda12aacb",
    "pool_host/mla.py": "d85e3d725f5380d1fb22b0271949249d4a92407e6bf491df52d434faaf3905c2",
    "pool_host/dsa.py": "3e268c5825d7b7b9e85f7c23e27619cfbad1cb88f166151a65fea3ff8360e2db",
    "pool_host/page_unified.py": "53c9ee2ade3c5aba0fede96397ac9bb4f7d961e18554591c01f7a4e529eed55c",
    "device_pool_info.py": "7996321dfcc93e1b17a37328bb620e96d926a1f7ffa2ffc89fd7195a77ff0f74",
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
    if not root or not all((Path(root) / "python/sglang/srt/mem_cache" / s).is_file() for s in SOURCES):
        print("QVAC_GRID_TEST_SKIPPED: T sources required")
        return 77
    try:
        import torch
        import numpy as np
        import msgspec
    except ImportError:
        print("QVAC_GRID_TEST_SKIPPED: T CPU Torch/numpy/msgspec required")
        return 77
    torch.set_num_threads(1)
    ns = dict(torch=torch, np=np, msgspec=msgspec, abc=abc, threading=threading,
              wraps=wraps, Enum=Enum, _is_xpu=False, _is_cuda=False, _is_hip=False, _is_npu=False,
              HiSparseHostPoolMixin=type("HiSparseHostPoolMixin", (), {}),
              get_allocator_from_storage=lambda _: None,
              make_kernel_ptr_table=lambda *args, **kwargs: None,
              host_memory_preflight=lambda lengths, *args: (sum(lengths), 1 << 60),
              logger=logging.getLogger(__name__),
              current_platform=SimpleNamespace(capabilities=SimpleNamespace(hicache_device_kernels=False)))
    selections = {
        "pool_host/base.py": {"HostKVCache", "synchronized"},
        "pool_host/page_unified.py": {"PageUnifiedLayout"},
        "device_pool_info.py": {"MambaStateBufferInfo", "IndexKeyBufferInfo", "IndexKeyLayout"},
        "pool_host/mha.py": {"MHATokenToKVPoolHost"},
        "pool_host/mamba.py": {"MambaPoolHost"},
        "pool_host/mla.py": {"MLATokenToKVPoolHost"},
        "pool_host/dsa.py": {"DSAIndexerPoolHost"},
        "memory_pool_host.py": {"DeepSeekV4PagedHostPool", "DeepSeekV4StateHostPool"},
    }
    for source, names in selections.items():
        raw = (Path(root) / "python/sglang/srt/mem_cache" / source).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == SOURCES[source], source
        nodes = [n for n in ast.parse(raw).body if getattr(n, "name", None) in names
                 or isinstance(n, ast.ImportFrom) and n.module == "__future__"]
        exec(compile(ast.Module(body=nodes, type_ignores=[]), source, "exec"), ns)

    def spec_tensor(spec):
        return torch.zeros(spec["shape"], dtype=getattr(torch, spec["dtype"]))

    def info(spec):
        result = ns["MambaStateBufferInfo"](
            temporal=spec_tensor(spec["temporal"]), conv=tuple(map(spec_tensor, spec["conv"])),
            extra_checkpoint_buffers=tuple(map(spec_tensor, spec["extra"])))
        result.validate()
        return result

    def encoded(t):
        return dict(shape=list(t.shape), bytes=t.contiguous().view(torch.uint8).reshape(-1).tolist())

    def reference(op):
        allocated, granularity = [], []

        def allocate(dims, *, dtype, device, pin_memory, allocator, registration_granularity_bytes=None):
            t = torch.empty(dims, dtype=dtype, device=device)
            b = t.view(torch.uint8).reshape(-1)
            b.copy_((torch.arange(b.numel()) * 17 + len(allocated) * 31).to(torch.uint8))
            allocated.append(t)
            granularity.append(-1 if registration_granularity_bytes is None else registration_granularity_bytes)
            return t

        ns["ALLOC_MEMORY_FUNCS"] = {"cpu": allocate}
        kind = op["kind"]
        cls = ns[dict(state="DeepSeekV4StateHostPool", paged="DeepSeekV4PagedHostPool", mamba="MambaPoolHost", mha="MHATokenToKVPoolHost",
                      mla="MLATokenToKVPoolHost", index="DSAIndexerPoolHost")[kind]]
        pool = cls.__new__(cls)
        pool.size, pool.layout = op["size"], op["layout"]
        pool.page_size = 1 if kind == "mamba" else op["page"]
        pool.page_num = pool.size // pool.page_size
        pool.device, pool.pin_memory, pool.allocator = "cpu", False, None
        pool.dcp_size, pool.dcp_rank = op.get("dcp", 1), 0
        initialized = False
        if kind in ("paged", "state"):
            mappings = []
            def preflight(lengths, **kwargs):
                mappings.extend(lengths)
                return sum(lengths), 1 << 60
            ns["host_memory_preflight"] = preflight
            if kind == "paged":
                g = op["geometry"]
                pool.__init__(pool_name="paged", device_buffers=[torch.empty((4, g["bytes"]), dtype=torch.uint8)
                              for _ in range(g["layers"])], item_bytes=g["bytes"], num_host_pages=pool.page_num,
                              slot_page_size=pool.page_size, layout=pool.layout, pin_memory=False)
            else:
                # The provider descriptors have their own hash-verified test;
                # this oracle executes the unchanged state-pool constructor.
                states = [SimpleNamespace(pages=spec_tensor(s["pages"]), ring_size=s["ring"],
                                          dtype=getattr(torch, s["dtype"])) for s in op["states"]]
                pool.__init__(pool_name="state", state_infos=states, num_host_pages=pool.page_num,
                              swa_page_size=pool.page_size, layout=pool.layout, pin_memory=False)
            initialized = True
        elif kind == "mamba":
            assert pool.layout in ["page_first", "page_first_direct"]
            target = info(op["info"])
            drafts = [info(d) for d in op["drafts"]]
            for d in drafts:
                assert d.temporal.shape[0] == 1 and len(d.conv) == len(target.conv)
                for a, b in zip((*target.conv, target.temporal), (*d.conv, d.temporal), strict=True):
                    assert a.shape[1:] == b.shape[1:] and a.dtype == b.dtype
            pool._buffer_device = target.temporal.device
            pool.num_mamba_layers = target.temporal.shape[0] + len(drafts)
            pool.temporal_state_shape = target.temporal.shape[2:]
            pool.conv_state_shapes = [c.shape[2:] for c in target.conv]
            pool.temporal_state_elem_size = int(np.prod(pool.temporal_state_shape))
            pool.conv_state_elem_sizes = [int(np.prod(s)) for s in pool.conv_state_shapes]
            pool.conv_dtype, pool.temporal_dtype = target.conv[0].dtype, target.temporal.dtype
            pool.slot_state_device_tensors = [s for b in (target, *drafts) for s in b.extra_checkpoint_buffers]
            pool.size_per_token = pool.get_size_per_token()
        elif kind == "mla":
            g = op["geometry"]
            pool.layer_num, pool.kv_cache_dim = g["layers"], g["dim"]
            pool.dtype = getattr(torch, g["dtype"])
            pool._size_per_token = pool.size_per_token = pool.layer_num * pool.kv_cache_dim * pool.dtype.itemsize
            pool._native_buffers, pool.page_unified_layout = None, None
            pool._transfer_device = torch.device("cpu")
        elif kind == "index":
            g = op["geometry"]
            descriptor = ns["IndexKeyBufferInfo"](
                page_size=g["page"], compress_ratio=g["ratio"], kernel_page_size=g["kernel_page"],
                key_layout=list(ns["IndexKeyLayout"])[g["layout"]],
                buffers=tuple(torch.empty(g["shape"], dtype=getattr(torch, g["dtype"])) for _ in range(g["layers"])))
            pool.__init__(descriptor, layer_mapping={i * 2: i for i in range(g["layers"])},
                          target_device_layer_num=g["layers"] * 2, num_host_pages=pool.page_num,
                          transfer_page_size=pool.page_size, layout=pool.layout,
                          buffer_device="cpu", dtype=torch.bfloat16,
                          pin_memory=False, dcp_size=op["dcp"])
            initialized = True
        else:
            g = op["geometry"]
            pool.layer_num, pool.head_num, pool.head_dim = g["layers"], g["heads"], g["dim"]
            pool.v_head_dim = pool.head_dim
            pool.dtype = getattr(torch, g["dtype"])
            pool.head_group_num, pool.page_unified_layout = g["groups"], None
            pool._transfer_device = torch.device("cpu")
        if not initialized:
            pool.kv_buffer = pool.init_kv_buffer()
        result = dict(size=pool.get_size_per_token(), ksize=pool.get_ksize_per_token(),
                      buffers=[encoded(t) for t in pool.get_hybrid_pool_buffer()],
                      dummy=encoded(pool.get_dummy_flat_data_page()), actions=[])
        if kind != "mha":
            # Paged construction preflights physical mappings explicitly; its
            # inherited base helper describes logical tokens instead.
            result["mapping_lengths"] = mappings if kind in ("paged", "state") else pool.get_mapping_lengths()
        for a in op["actions"]:
            try:
                if a["op"] == "get":
                    value = encoded(pool.get_data_page(a["i"], flat=a["flat"]))
                elif a["op"] == "set":
                    pool.set_from_flat_data_page(a["i"], torch.tensor(a["bytes"], dtype=torch.uint8).view(getattr(torch, a["dtype"])))
                    value = None
                elif a["op"] in ("meta", "split"):
                    indices = torch.tensor(a["indices"], dtype=torch.int64)
                    pointers, lengths = (pool.get_page_buffer_meta(indices) if a["op"] == "meta" else
                                         pool.get_split_heads_page_buffer_meta(indices, a["factor"]))
                    value = []
                    for p, n in zip(pointers, lengths, strict=True):
                        j, b = next((j, b) for j, b in enumerate(allocated) if b.data_ptr() <= p < b.data_ptr() + b.nbytes)
                        value.append([j, p - b.data_ptr(), n])
                elif a["op"] == "aligned":
                    value = pool.is_stride_page_aligned(a["n"])
                elif a["op"] == "clear":
                    value = pool.clear()
                elif a["op"] == "available":
                    value = pool.available_size()
                elif a["op"] == "alloc":
                    value = pool.alloc(a["n"])
                elif a["op"] == "free":
                    value = pool.free(torch.tensor(a["indices"], dtype=torch.int64))
                else:
                    raise AssertionError(a)
            except (ValueError, IndexError, RuntimeError, AssertionError, NotImplementedError, StopIteration):
                value = "error"
            result["actions"].append(value)
        result["final"] = [encoded(pool.get_data_page(i)) for i in range(0, pool.logical_size, pool.logical_page_size)]
        return dict(result=result, granularity=granularity)

    cases = []
    coverage = Counter()
    for seed in range(12):
        rng = random.Random(seed)
        for layout in ("layer_first", "page_first", "page_first_direct", "page_head", "page_unified"):
            for dtype in ("uint8", "float16", "bfloat16", "float32"):
                page, layers, heads = rng.choice([1, 2, 4]), rng.randint(1, 3), rng.choice([1, 2, 4])
                groups = rng.choice([d for d in (1, 2, 4) if heads % d == 0])
                g = dict(layers=layers, heads=heads, dim=16, dtype=dtype, groups=groups)
                size = page * 3
                nbytes = 2 * layers * page * heads * g["dim"] * getattr(torch, dtype).itemsize
                op = dict(kind="mha", size=size, page=page, layout=layout, geometry=g, actions=[])
                actions = op["actions"]
                for i in (0, page, size - page):
                    actions += [dict(op="get", i=i, flat=False), dict(op="get", i=i, flat=True)]
                actions += [dict(op="set", i=page, dtype=dtype, bytes=[rng.randrange(256) for _ in range(nbytes)])]
                actions += [dict(op="get", i=page, flat=True), dict(op="meta", indices=list(range(page, size)))]
                actions += [dict(op="split", indices=list(range(size)), factor=f) for f in (1, heads, heads + 1)]
                actions += [dict(op="aligned", n=n) for n in (1, 2, 4, 8)]
                cases.append(op)
        for layout in ("page_first", "page_first_direct"):
            for temporal_empty in (False, True):
                for extra in (False, True):
                    for draft_count in (0, 2):
                        layers, slots = rng.randint(1, 3), 5
                        conv_dtype = ("uint8", "bfloat16", "float16")[seed % 3]
                        def make_info(layer_count):
                            return dict(temporal=dict(shape=[layer_count, slots, 0 if temporal_empty else 3, 2], dtype="float32"),
                                        conv=[dict(shape=[layer_count, slots, 3], dtype=conv_dtype),
                                              dict(shape=[layer_count, slots, 2, 3], dtype=conv_dtype)],
                                        extra=[dict(shape=[slots, 1], dtype="uint8"), dict(shape=[slots, 2], dtype="int64")] if extra else [])
                        target, drafts = make_info(layers), [make_info(1) for _ in range(draft_count)]
                        nbytes = (layers + draft_count) * (9 * getattr(torch, conv_dtype).itemsize + (0 if temporal_empty else 24)) + (17 * (1 + draft_count) if extra else 0)
                        op = dict(kind="mamba", size=4, layout=layout, info=target, drafts=drafts, actions=[])
                        for i in (0, 3):
                            op["actions"] += [dict(op="get", i=i, flat=False), dict(op="get", i=i, flat=True)]
                        op["actions"] += [dict(op="set", i=1, dtype="uint8", bytes=[rng.randrange(256) for _ in range(nbytes)]),
                                          dict(op="get", i=1, flat=True), dict(op="meta", indices=[3, 0, 2])]
                        if extra:
                            op["actions"] += [dict(op="set", i=1, dtype="uint8", bytes=[0] * n) for n in (nbytes - 1, nbytes + 1)]
                        op["actions"] += [dict(op="aligned", n=n) for n in (1, 2, 4, 8)]
                        cases.append(op)
    # page_unified copy units that are not 16-byte aligned are rejected.
    cases.append(dict(kind="mha", size=4, page=2, layout="page_unified",
                      geometry=dict(layers=1, heads=1, groups=1, dim=3, dtype="uint8"), actions=[]))
    for kind in ("mla", "index"):
        layouts = ("layer_first", "page_first", "page_first_direct", "page_unified")
        for layout in layouts:
            for seed in range(18):
                rng = random.Random(seed)
                page, dcp, layers = [1, 2, 8][seed % 3], [1, 2, 4][seed // 6], 1 + seed % 2
                dtype = ["uint8", "bfloat16", "float32"][seed % 3]
                size, logical_page = 3 * page, page * dcp
                if kind == "mla":
                    g = dict(layers=layers, dim=16 + 16 * (seed % 2), dtype=dtype)
                    nbytes = page * layers * g["dim"] * getattr(torch, dtype).itemsize
                else:
                    index_layout, source_page, ratio = seed % 3, 8, 2
                    kernel_page = [None, 2][seed % 2] if index_layout != 2 else None
                    width = [132, 68, 16][index_layout]
                    shape = [3, source_page // ratio * width] if index_layout != 2 else [12, 2, 4]
                    g = dict(layers=layers, page=source_page, ratio=ratio, kernel_page=kernel_page,
                             layout=index_layout, shape=shape, dtype="uint8" if index_layout != 2 else "bfloat16")
                    kernel_bytes = (kernel_page or source_page // ratio) * width
                    nbytes = layers * (kernel_bytes // source_page) * page
                    dtype = "uint8"
                op = dict(kind=kind, size=size, page=page, dcp=dcp, layout=layout, geometry=g, actions=[])
                for i in (0, logical_page, 2 * logical_page):
                    op["actions"] += [dict(op="get", i=i, flat=False), dict(op="get", i=i, flat=True)]
                op["actions"] += [dict(op="set", i=logical_page, dtype=dtype,
                                       bytes=[rng.randrange(256) for _ in range(nbytes)]),
                                  dict(op="get", i=logical_page, flat=True),
                                  dict(op="meta", indices=list(range(logical_page, size * dcp))),
                                  dict(op="meta", indices=[])]
                op["actions"] += [dict(op="set", i=logical_page, dtype=dtype, bytes=[0] * (nbytes + 4))]
                op["actions"] += [dict(op="aligned", n=n) for n in (1, 2, 4, 8)]
                if dcp > 1:
                    op["actions"] += [dict(op="get", i=i, flat=True) for i in (-1, 1, size * dcp)]
                elif page > 1:
                    op["actions"] += [dict(op="get", i=1, flat=True)]
                cases.append(op)
    cases.append(dict(kind="mla", size=4, page=2, dcp=1, layout="page_unified",
                      geometry=dict(layers=1, dim=3, dtype="uint8"), actions=[]))
    for layout in ("layer_first", "page_first", "page_first_direct", "page_unified"):
        for page in (1, 4, 128):
            for layers in (1, 3):
                for item_bytes in (17, 64, 132):
                    nbytes = layers * item_bytes
                    op = dict(kind="paged", size=page * 3, page=page, layout=layout,
                              geometry=dict(layers=layers, bytes=item_bytes), actions=[])
                    for i in (0, page, page * 3 - 1):
                        op["actions"] += [dict(op="get", i=i, flat=flat) for flat in (True, False)]
                    op["actions"] += [dict(op="set", i=page, dtype="uint8", bytes=[i % 256 for i in range(nbytes)]),
                                      dict(op="get", i=page, flat=False),
                                      dict(op="meta", indices=list(range(page * 2, page * 3)) + list(range(page))),
                                      dict(op="meta", indices=[])]
                    if page > 1:
                        op["actions"].append(dict(op="meta", indices=[0]))
                    op["actions"] += [dict(op="set", i=page, dtype="uint8", bytes=[0] * (nbytes + 1))]
                    op["actions"] += [dict(op="aligned", n=n) for n in (1, 2, 4, 8)]
                    cases.append(op)
    paged_cases = [c for c in cases if c["kind"] == "paged"]
    for case in paged_cases:
        for ring in (1, 2, 4):
            # State descriptors need not agree in dtype or device row count;
            # only the ring and physical row bytes must match across layers.
            op = json.loads(json.dumps(case))
            op["kind"] = "state"
            g = op.pop("geometry")
            op["states"] = [dict(pages=dict(shape=[4 + layer, g["bytes"]], dtype="uint8"),
                                 ring=ring, dtype=("float32", "bfloat16", "float16")[layer % 3])
                            for layer in range(g["layers"])]
            op["actions"] += [dict(op="available"), dict(op="alloc", n=0),
                              dict(op="alloc", n=op["page"]), dict(op="free", indices=[]),
                              dict(op="free", indices=list(range(op["page"]))), dict(op="clear"),
                              dict(op="get", i=op["page"], flat=True)]
            cases.append(op)
    for layout in ("layer_first", "page_first", "page_first_direct"):
        for mismatch in ("ring", "bytes"):
            states = [dict(pages=dict(shape=[3, 32], dtype="uint8"), ring=2, dtype="float32"),
                      dict(pages=dict(shape=[5, 64 if mismatch == "bytes" else 32], dtype="uint8"),
                           ring=4 if mismatch == "ring" else 2, dtype="float16")]
            cases.append(dict(kind="state", size=12, page=4, layout=layout, states=states, actions=[]))
    expected = []
    for case in cases:
        try:
            expected.append(reference(case))
        except (ValueError, RuntimeError, AssertionError):
            expected.append("error")
        coverage[case["kind"] + ":" + case["layout"]] += 1
        coverage["actions"] += len(case["actions"])
    proc = subprocess.run([sys.argv[1]], input="".join(json.dumps(c) + "\n" for c in cases),
                          text=True, capture_output=True, check=True)
    got = [json.loads(line) for line in proc.stdout.splitlines()]
    assert len(got) == len(expected), (len(got), len(expected), proc.stderr)
    for i, (a, b) in enumerate(zip(got, expected, strict=True)):
        if a != b:
            print(json.dumps(dict(case=i, input=cases[i], native=a, target=b)))
            raise AssertionError(f"typed host payload mismatch at case {i}")
    print(json.dumps(dict(cases=len(cases), coverage=coverage, status="exact", sources=SOURCES), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
