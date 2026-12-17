"""Upstream stack allocation/layer binding oracle plus native real grouped DMA.

The oracle executes unchanged assembler functions with captured device/host
descriptors. It checks assembly, not Python DMA. Native independently checks
all copied payloads/side state, packed drafts, acknowledgement bytes and rollback.
"""
from __future__ import annotations

import ast
import hashlib
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
from types import SimpleNamespace as NS


def main():
    venv = os.environ.get("QVAC_GRID_TEST_UPSTREAM_VENV")
    python = str(Path(venv, "bin/python")) if venv else None
    root = os.environ.get("QVAC_GRID_TEST_UPSTREAM_SOURCE")
    library = os.environ.get("QVAC_GRID_TEST_HICACHE_C10_LIBRARY")
    if not python or not root or not library or not Path(python).is_file() or not Path(library).is_file():
        print("QVAC_GRID_TEST_SKIPPED: target runtime/source and AOT C10 library required")
        return 77
    if Path(sys.prefix).resolve() != Path(venv).resolve():
        os.execv(python, [python, *sys.argv])
    try:
        import torch
    except ImportError:
        return 77
    if not torch.cuda.is_available():
        return 77
    base = Path(root) / "python/sglang/srt/mem_cache"
    sources = {
        "hybrid_cache/hybrid_pool_assembler.py": "3d10be7d86197e678224f7a28dcd0232b332218e839d78261ac8abf5baab62c7",
        "pool_host/base.py": "16e107882176dc97d892e80a0048177993cb4ac260b396887c74d35fd4b94812",
        "pool_host/mha.py": "98317f28efefb5ae37456b1da85375bae12d802cf6fa137ca7351f75feb0762e",
        "pool_host/mamba.py": "6cb170e384286e15a6dbf7455ff620d725ab217ba75b13754ee5f92dda12aacb",
        "pool_host/dsa.py": "3e268c5825d7b7b9e85f7c23e27619cfbad1cb88f166151a65fea3ff8360e2db",
    }
    names = {"_make_layer_mapper", "build_pool_entry", "build_hybrid_swa_group",
             "_swa_allocation_callbacks", "_split_hicache_size", "_mamba_layer_mapping",
             "_mamba_entry", "_state_host_layout", "_build_pool_entries", "_build_sidecar_host_pool"}
    ns = dict(torch=torch, threading=threading, PoolEntry=lambda **kw: NS(**kw),
              HostPoolGroup=lambda entries: NS(entries=entries),
              PoolName=NS(KV="kv", SWA="swa", MAMBA="mamba"),
              get_allocator_from_storage=lambda _: None,
              sync_fixed_hicache_size=lambda n, _: n, _is_xpu=False,
              dsa_shards_index_k=lambda: False, IndexKeyLayout=NS(KEY_ROWS="rows"),
              _get_allocator_type=lambda: "default", logger=NS(info=lambda *a: None))

    def execute(source, selected, methods=None):
        path = base / source
        if not path.is_file():
            return False
        raw = path.read_bytes()
        assert hashlib.sha256(raw).hexdigest() == sources[source], source
        nodes = []
        for node in ast.parse(raw).body:
            if getattr(node, "name", None) not in selected:
                continue
            if methods:
                node.bases = []
                node.body = [m for m in node.body if getattr(m, "name", None) in methods]
            nodes.append(node)
        module = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), *nodes], type_ignores=[])
        exec(compile(ast.fix_missing_locations(module), source, "exec"), ns)
        return True

    if not execute("hybrid_cache/hybrid_pool_assembler.py", names):
        return 77
    for source, cls, methods in [
        ("pool_host/base.py", "HostKVCache", {"__init__"}),
        ("pool_host/mha.py", "MHATokenToKVPoolHost", {"get_size_per_token"}),
        ("pool_host/mamba.py", "MambaPoolHost", {"get_size_per_token"}),
        ("pool_host/dsa.py", "DSAIndexerPoolHost", {"__init__", "_initialize_host_buffers", "get_size_per_token"}),
    ]:
        if not execute(source, {cls}, methods):
            return 77
    config = base / "hybrid_cache/host_pool_config.py"
    # This function's source hash is checked independently of the assembler.
    if not config.is_file():
        return 77
    assert hashlib.sha256(config.read_bytes()).hexdigest() == CONFIG_SHA
    node = next(n for n in ast.parse(config.read_bytes()).body if getattr(n, "name", None) == "with_packed_draft_layer_mapping")
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(config), "exec"), ns)

    index_cls = ns["DSAIndexerPoolHost"]
    index_cls.clear = lambda self: None
    ns["DSAIndexerPoolHost"] = lambda *args, **kw: index_cls(*args, **kw, is_dummy=True)

    def reference_mla(c):
        layers, drafts, page = c["layers"], c["drafts"], c["page"]
        row = (layers + drafts) * 16 * 4
        root_host = NS(clear=lambda: None)
        ns["HostKVCache"].__init__(root_host, dtype=torch.float32,
            device_capacity_tokens=11, size_per_token=row, start_layer=0, end_layer=layers,
            host_to_device_ratio=2, host_size=.0001 if c["fixed"] else 0,
            page_size=page, layout=c["layout"], pin_memory=False, device="cpu", is_dummy=True)
        root = NS(layer_num=layers, device="cuda:0", store_dtype=torch.float32,
                  layer_shard_enabled=False, start_layer=0, end_layer=layers)
        mapping = ns["with_packed_draft_layer_mapping"]({i: i for i in range(layers)},
            transfer_layer_start=layers, target_device_layer_num=layers, draft_layer_num=drafts)
        sidecars = []
        if c["kind"] == "mla_index":
            index_layers = [i for i in range(layers + drafts) if i >= layers or i % 2 == 0]
            info = NS(buffers=[NS()] * len(index_layers), validate=lambda: None,
                      key_layout="paged", kernel_page_bytes=page * 132, page_size=page)
            sidecars.append(NS(pool_name="indexer", buffer_info=info,
                device_to_host_layer={l: i for i, l in enumerate(index_layers)},
                layer_mapping={i: i for i in index_layers}))
        config = NS(root=root, layer_mapping=mapping, transfer_layer_id_max=layers + drafts,
                    packed_draft_device_pools=(NS(),) * drafts, sidecars=sidecars)
        entries = ns["_build_pool_entries"](config=config, root_host_pool=root_host)
        return dict(bound=layers, state=False, pools=[
            dict(name=e.name, size=e.host_pool.size, bytes=e.host_pool.size_per_token,
                 mapping=[e.layer_mapper(l) for l in range(-1, layers + drafts + 1)]) for e in entries])

    def reference(c):
        if c["kind"] in ("mla", "mla_index"):
            return reference_mla(c)
        layers, drafts = c["layers"], c["drafts"]
        is_state = c["kind"] in ("mamba", "mla_mamba")
        mla = c["kind"] == "mla_mamba"
        bound = layers if c["kind"] == "kv" else 2 * layers
        memory = NS(hicache_mem_layout=c["layout"])
        ns["get_memory"] = lambda: memory
        kv = NS(layer_num=layers, host_capacity_bytes=12 * layers * (16 if mla else 32) * 4)
        state = NS(host_capacity_bytes=12 * (layers * 13 * 4 + 3 * 8))
        packed = (NS(),) * drafts
        full_mapping = {i if c["kind"] == "kv" else i * 2: i for i in range(layers)}
        side_mapping = {i * 2 + 1: i for i in range(layers)}
        gb = .0001 if c["fixed"] else 0
        sizes = ns["_split_hicache_size"](gb, (kv, state if is_state else kv))

        def host(is_state, size):
            if is_state:
                shape = NS(conv_state_elem_sizes=[5], conv_dtype=torch.float32,
                           temporal_state_elem_size=8, temporal_dtype=torch.float32,
                           num_mamba_layers=layers + drafts,
                           slot_state_device_tensors=[torch.empty((12, 3), dtype=torch.int64)] * (drafts + 1))
                row = ns["MambaPoolHost"].get_size_per_token(shape)
            elif mla:
                row = (layers + drafts) * 16 * 4
            else:
                row = ns["MHATokenToKVPoolHost"].get_size_per_token(NS(
                    head_dim=8, v_head_dim=8, head_num=2, layer_num=layers + drafts, dtype=torch.float32))
            h = NS(clear=lambda: None)
            ns["HostKVCache"].__init__(h, dtype=torch.float32, device_capacity_tokens=11,
                size_per_token=row, start_layer=0, end_layer=layers, host_to_device_ratio=2,
                host_size=size, page_size=1 if is_state else c["page"], layout=c["layout"],
                pin_memory=False, device="cpu", is_dummy=True)
            return h

        ns["build_kv_host_pool"] = lambda **kw: host(False, kw["host_size"])
        ns["build_mamba_host_pool"] = lambda *a, **kw: host(True, kw["host_size"])
        if c["kind"] == "swa":
            group = ns["build_hybrid_swa_group"](page_size=c["page"], full_kv_pool=kv,
                swa_kv_pool=kv, full_layer_mapping=full_mapping, swa_layer_mapping=side_mapping,
                kv_host_size=sizes[0], swa_host_size=sizes[1], mtp_full_device_pools=packed,
                mtp_swa_device_pools=packed)
            entries = group.entries
        else:
            mapping = ns["with_packed_draft_layer_mapping"](full_mapping, transfer_layer_start=bound,
                target_device_layer_num=layers, draft_layer_num=drafts)
            entries = [ns["build_pool_entry"](name="kv", host_pool=host(False, gb if c["kind"] == "kv" else sizes[0]),
                device_pool=kv, layer_mapping=mapping, transfer_layer_id_max=bound + drafts, is_anchor=True)]
            if is_state:
                info = NS(layer_ids=tuple(c["start"] + i * 2 + 1 for i in range(layers)))
                mapping = ns["_mamba_layer_mapping"](info, c["start"])
                params = NS(mtp_draft_mamba_pools=packed,
                            token_to_kv_pool_allocator=NS(state_slots=NS(alloc=None, free=None)))
                entries.append(ns["_mamba_entry"](params=params, mamba_pool=state, info=info,
                    layer_mapping=mapping, transfer_layer_id_max=bound, host_size=sizes[1],
                    host_evict_fn=None, device_evict_fn=None))
        return dict(bound=bound, state=is_state, pools=[
            dict(name=e.name, size=e.host_pool.size, bytes=e.host_pool.size_per_token,
                 mapping=[e.layer_mapper(l) for l in range(-1, bound + drafts + 1)]) for e in entries])

    cases = []
    for kind, layers, drafts, fixed, page in itertools.product(
            ("kv", "swa", "mamba", "mla_mamba"), (1, 3), (0, 1, 2), (False, True), (1, 2)):
        for layout in (("page_first_direct",) if kind in ("mamba", "mla_mamba") else ("page_first_direct", "layer_first")):
            cases.append(dict(kind=kind, layers=layers, drafts=drafts, fixed=fixed,
                              page=page, layout=layout, start=17))
    for kind, layers, drafts, fixed, page, layout in itertools.product(
            ("mla", "mla_index"), (1, 3), (0, 1, 2), (False, True), (1, 2),
            ("page_first_direct", "layer_first")):
        cases.append(dict(kind=kind, layers=layers, drafts=drafts, fixed=fixed,
                          page=page, layout=layout, start=0))
    proc = subprocess.run([sys.argv[1]], input="".join(json.dumps(c) + "\n" for c in cases),
                          text=True, capture_output=True)
    if proc.returncode == 77:
        return 77
    assert proc.returncode == 0, (proc.returncode, proc.stderr, len(proc.stdout.splitlines()))
    actual = [json.loads(line) for line in proc.stdout.splitlines()]
    assert len(actual) == len(cases)
    for c, a in zip(cases, actual):
        expected = reference(c)
        assert a == expected, (c, a, expected)
    print(json.dumps(dict(cases=len(cases), grouped_roundtrips="pass", assembly_vs_T="exact")))
    return 0


CONFIG_SHA = "ed4510a648be582e639a4c7949f8fbfb93cc5732048f2095014ff13a9eccc20a"

if __name__ == "__main__":
    sys.exit(main())
