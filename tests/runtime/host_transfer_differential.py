"""Upstream typed pool transfer methods and real sgl-kernel operators, without mocks.

Reference pool geometry is injected. Native uses capacity/preflight factories
and mmap registration; automatic sizing/platform discovery is not tested.
Raw host bytes, restored device views and surrounding storage must all match.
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

SOURCES = {
    "base.py": "16e107882176dc97d892e80a0048177993cb4ac260b396887c74d35fd4b94812",
    "mha.py": "98317f28efefb5ae37456b1da85375bae12d802cf6fa137ca7351f75feb0762e",
    "mamba.py": "6cb170e384286e15a6dbf7455ff620d725ab217ba75b13754ee5f92dda12aacb",
    "mla.py": "d85e3d725f5380d1fb22b0271949249d4a92407e6bf491df52d434faaf3905c2",
    "dsa.py": "3e268c5825d7b7b9e85f7c23e27619cfbad1cb88f166151a65fea3ff8360e2db",
}


def main():
    single_unified = "--mla-page-unified" in sys.argv
    single_resolved = "--mla-index-resolved-kernel" in sys.argv or single_unified
    single_kernel = "--mla-index-c10-kernel" in sys.argv or single_resolved
    single = "--mla-index-direct" in sys.argv or single_kernel
    mamba_kernel = "--mamba-kernel" in sys.argv
    mha_kernel = "--mha-c10-kernel" in sys.argv
    unified = "--mha-page-unified" in sys.argv
    resolved = "--mha-resolved-kernel" in sys.argv or unified
    kernel = mamba_kernel or mha_kernel or resolved or single_kernel
    if (resolved or single_resolved) and not Path(os.environ.get("QVAC_GRID_TEST_MHA_KERNEL_PACKAGE", "") + "/manifest.json").is_file():
        print("QVAC_GRID_TEST_SKIPPED: MHA transfer kernel package required")
        return 77
    if mamba_kernel and not Path(os.environ.get("QVAC_GRID_TEST_MAMBA_KERNEL_PACKAGE", "") + "/manifest.json").is_file():
        print("QVAC_GRID_TEST_SKIPPED: Mamba transfer kernel package required")
        return 77
    venv = os.environ.get("QVAC_GRID_TEST_UPSTREAM_VENV")
    python = str(Path(venv, "bin/python")) if venv else None
    root = os.environ.get("QVAC_GRID_TEST_UPSTREAM_SOURCE")
    library = os.environ.get("QVAC_GRID_TEST_HICACHE_C10_LIBRARY")
    if not library or not Path(library).is_file():
        print("QVAC_GRID_TEST_SKIPPED: native AOT C10 library required")
        return 77
    if python and not Path(python).is_file():
        print("QVAC_GRID_TEST_SKIPPED: upstream venv missing")
        return 77
    if venv and Path(sys.prefix).resolve() != Path(venv).resolve():
        os.execv(python, [python, *sys.argv])
    if not root or not all((Path(root) / "python/sglang/srt/mem_cache/pool_host" / p).is_file() for p in SOURCES):
        print("QVAC_GRID_TEST_SKIPPED: upstream source missing")
        return 77
    try:
        import torch
    except ImportError:
        return 77
    if not torch.cuda.is_available():
        print("QVAC_GRID_TEST_SKIPPED: CUDA missing")
        return 77
    try:
        import sgl_kernel
        from sgl_kernel import kvcacheio
    except ImportError:
        print("QVAC_GRID_TEST_SKIPPED: target sgl-kernel missing")
        return 77

    torch.set_num_threads(1)
    ns = dict(torch=torch, _use_xpu_mamba_ops=False, transfer_mamba_state=None,
              **{name: getattr(kvcacheio, name) for name in (
                  "transfer_kv_direct", "transfer_kv_per_layer_direct_pf_lf",
                  "transfer_kv_all_layer_direct_lf_pf", "transfer_kv_per_layer",
                  "transfer_kv_all_layer", "transfer_kv_per_layer_pf_lf",
                  "transfer_kv_all_layer_lf_pf", "transfer_kv_per_layer_ph_lf",
                  "transfer_kv_all_layer_lf_ph", "transfer_kv_per_layer_mla",
                  "transfer_kv_per_layer_mla_pf_lf", "transfer_kv_all_layer_mla",
                  "transfer_kv_all_layer_mla_lf_pf")})
    if mamba_kernel:
        from sglang.kernels.ops.mamba.transfer_mamba import transfer_kv_mamba_pf_lf, transfer_kv_mamba_lf_pf
        ns.update(transfer_kv_mamba_pf_lf=transfer_kv_mamba_pf_lf,
                  transfer_kv_mamba_lf_pf=transfer_kv_mamba_lf_pf)
    if resolved or single_resolved:
        from sglang.kernels.ops.kvcache import hicache
        for name in ("transfer_hicache_one_layer", "transfer_hicache_all_layer",
                     "transfer_hicache_all_layer_staged_lf_pf",
                     "transfer_hicache_one_layer_page_unified_lf",
                     "transfer_hicache_all_layer_staged_lf_page_unified",
                     "transfer_hicache_one_layer_mla", "transfer_hicache_all_layer_mla",
                     "transfer_hicache_all_layer_mla_staged_lf_pf",
                     "transfer_hicache_one_layer_mla_page_unified_lf",
                     "transfer_hicache_all_layer_mla_staged_lf_page_unified"):
            ns["jit_" + name] = getattr(hicache, name)
    selections = {
        "base.py": ("HostKVCache", {"_require_packed_device_rows", "_page_ids"}),
        "mha.py": ("MHATokenToKVPoolHost", {"k_buffer", "v_buffer", "load_to_device_per_layer",
                                           "backup_from_device_all_layer", "_require_packed_device_rows"}),
        "mamba.py": ("MambaPoolHost", {"_item_size_per_index", "_slots_are_strided", "_copy_tensor_pf_lf",
                                      "_copy_tensor_all_layers_lf_pf", "load_to_device_per_layer",
                                      "backup_from_device_all_layer", "_transfer_slot_states"}),
        "mla.py": ("MLATokenToKVPoolHost", {"load_to_device_per_layer",
                    "backup_from_device_all_layer", "_backup_from_device_per_layer"}),
        "dsa.py": ("DSAIndexerPoolHost", {"load_to_device_per_layer",
                    "backup_from_device_all_layer", "_backup_from_device_per_layer",
                    "_get_indexer_page_indices", "_is_device_layer_owned", "_host_layer_index",
                    "_draft_host_layer", "_owned_device_layer_ids", "_is_device_layer_sharded"}),
    }
    for source, (name, methods) in selections.items():
        raw = (Path(root) / "python/sglang/srt/mem_cache/pool_host" / source).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == SOURCES[source], source
        cls = next(n for n in ast.parse(raw).body if isinstance(n, ast.ClassDef) and n.name == name)
        cls.bases = [] if name == "HostKVCache" else [ast.Name(id="HostKVCache", ctx=ast.Load())]
        cls.body = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in methods]
        module = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), cls], type_ignores=[])
        exec(compile(ast.fix_missing_locations(module), source, "exec"), ns)
    if single:
        raw = (Path(root) / "python/sglang/srt/layers/dcp/layout.py").read_bytes()
        assert hashlib.sha256(raw).hexdigest() == "7d1836d383e7a3776593e3ab75c0f662be1de06d234ae7d3dd35c9ea85507bbf"
        fn = next(n for n in ast.parse(raw).body if isinstance(n, ast.FunctionDef)
                  and n.name == "maybe_dcp_kernel_indices")
        exec(compile(ast.fix_missing_locations(ast.Module(body=[fn], type_ignores=[])),
                     "layout.py", "exec"), ns)

    def reference(c):
        l, p, drafts = c["layers"], c["page"], c["drafts"]
        dtype = getattr(torch, c["dtype"])
        width, slots = c.get("width", 8), c.get("slots", 12)
        groups = c.get("groups", 1)
        device, bases = [], []

        def data(shape, dtype, offset):
            n = 1
            for s in shape:
                n *= s
            return (torch.arange(n) % 97 + offset).reshape(shape).to(device="cuda", dtype=dtype)

        def host(shape, dtype):
            return torch.full(shape, -1, dtype=dtype, pin_memory=True)

        if "payload" in c:
            index = c["payload"] == "index"
            owned = c["owned"] + list(range(l, l + drafts))
            total = len(owned)
            obj = ns["DSAIndexerPoolHost" if index else "MLATokenToKVPoolHost"]()
            obj._is_dummy = False
            obj.layout, obj.page_size = c["layout"], p
            obj.dcp_size, obj.dcp_rank = c["dcp"], c["rank"]
            obj.logical_page_size = p * c["dcp"]
            obj.layer_num = total
            obj._device_layer_num, obj._draft_layer_num = l, drafts
            obj._target_layer_indices = c["owned"]
            obj._buffer_index_by_layer = obj._host_layer_by_controller = dict(zip(owned, range(total)))
            obj._device_to_host_layer = dict(zip(owned, range(total)))
            obj._live_target_layers, obj._draft_device_layer_ids = c["owned"], list(range(l, l + drafts))
            obj._layer_shard_enabled = obj._layer_sharded = c["sharded"]
            obj.device_rows_packed = not c["strided"]
            obj.can_use_jit = obj.can_use_write_back_jit = False
            dtype = torch.uint8 if index else dtype
            obj.dtype = dtype
            obj.kv_cache_dim = width
            obj.token_stride_size = width * dtype.itemsize
            obj.device_row_stride_bytes = obj.token_stride_size * (2 if c["strided"] else 1)
            obj.layout_dim = obj.indexer_layout_dim = obj.token_stride_size * total
            ptrs = lambda tensors: torch.tensor(
                [kvcacheio.get_device_accessible_ptr(t, 0) for t in tensors],
                dtype=torch.uint64, device="cuda")
            for slot in range(total):
                rows = slots // p if index else slots
                shape = ((rows * (2 if c["strided"] else 1), width) if index else
                         (rows * (2 if c["strided"] else 1), 1, width))
                base = data(shape, dtype, slot * 7)
                device.append(base[::2] if c["strided"] else base)
                bases.append(base)
            if index:
                rows = slots // p + 1 + (p == 1)
                shape = ((total, rows, width) if c["layout"] == "layer_first"
                         else (rows, total, 1, width))
                obj.index_k_with_scale_buffer = host(shape, dtype)
                obj.packed_device_index_buffers = device
                obj.index_k_device_ptrs = ptrs(device) if kernel else None
                obj.indexer_page_stride_size = width
                obj.index_k_data_refs = list(obj.index_k_with_scale_buffer) if c["layout"] == "layer_first" else []
                obj.index_k_data_ptrs = ptrs(obj.index_k_data_refs) if kernel and obj.index_k_data_refs else None
                host_buffers = [obj.index_k_with_scale_buffer]
            else:
                shape = ((total, slots, 1, width) if c["layout"] == "layer_first"
                         else (slots, total, 1, width) if c["layout"] == "page_first"
                         else (slots // p, total, p, width) if c["layout"] == "page_unified"
                         else (slots // p, total, p, 1, width))
                obj.kv_buffer = host(shape, dtype)
                obj.device_kv_buffers = device
                obj.device_data_ptrs = ptrs(device) if kernel else None
                obj.data_refs = (list(obj.kv_buffer) if c["layout"] == "layer_first" else
                                 [obj.kv_buffer[:, slot] for slot in range(total)]
                                 if c["layout"] == "page_first" else [])
                obj.data_ptrs = ptrs(obj.data_refs) if kernel and obj.data_refs else None
                host_buffers = [obj.kv_buffer]
            if single_resolved:
                obj.can_use_jit = not index and hicache.can_use_hicache_jit_kernel(
                    element_size=obj.token_stride_size, page_size=p)
                obj.can_use_write_back_jit = (c["layout"] == "page_first" and
                    (index or (not c["sharded"] and not c["strided"])) and
                    hicache.can_use_write_back_jit_kernel(element_size=obj.token_stride_size))
                if obj.can_use_write_back_jit:
                    physical_page = 1 if index else p
                    capacity = min(host_buffers[0].size(0) // physical_page, 64) * physical_page
                    obj.staging_buffer = torch.empty((capacity, total, 1, width), dtype=dtype, device="cuda")
                if c["layout"] == "page_unified":
                    obj._require_packed_device_rows("page_unified staged write-back")
                    obj.can_use_write_back_jit = True
                    obj.staging_buffer = torch.empty(
                        (min(slots // p, 64), total, p, width), dtype=dtype, device="cuda")
        elif not c["mamba"]:
            obj = ns["MHATokenToKVPoolHost"]()
            obj.dtype = dtype
            obj.layout, obj.page_size = c["layout"], p
            obj.layer_num, obj.target_layer_num = l + drafts, l
            obj.device_rows_packed = not c["strided"]
            obj.device_k_buffers, obj.device_v_buffers = [], []
            for kv in range(2):
                for layer in range(l + drafts):
                    base = data((slots * (2 if c["strided"] else 1), 2, width), dtype, kv * 100 + layer * 7)
                    t = base[::2] if c["strided"] else base
                    (obj.device_v_buffers if kv else obj.device_k_buffers).append(t)
                    bases.append(base)
                    device.append(t)
            shape = {
                "layer_first": (2, l + drafts, slots, 2, width),
                "page_first_direct": (2, slots // p, l + drafts, p, 2, width),
                "page_first": (2, slots, l + drafts, 2, width),
                "page_head": (2, slots // p, 2, p, l + drafts, width),
                "page_unified": (slots // p, groups, l + drafts, 2, p, 2 // groups, width),
            }[c["layout"]]
            obj.kv_buffer = host(shape, dtype)
            obj.device_k_data_ptrs = obj.device_v_data_ptrs = None
            if c["layout"] == "layer_first":
                obj.host_kv_data_refs = [*obj.k_buffer, *obj.v_buffer]
            if kernel:
                ptrs = lambda tensors: torch.tensor(
                    [kvcacheio.get_device_accessible_ptr(t, 0) for t in tensors],
                    dtype=torch.uint64, device="cuda")
                obj.device_k_data_ptrs = ptrs(obj.device_k_buffers)
                obj.device_v_data_ptrs = ptrs(obj.device_v_buffers)
                obj.token_stride_size = 2 * width * dtype.itemsize
                obj.layout_dim = obj.token_stride_size * (l + drafts)
                obj.head_num = 2
                # The reference non-JIT branch, tested independently of backend
                # resolution.
                obj.can_use_jit = obj.can_use_write_back_jit = False
                if c["layout"] == "layer_first":
                    obj.k_data_ptrs, obj.v_data_ptrs = ptrs(obj.k_buffer), ptrs(obj.v_buffer)
                if resolved and c["layout"] == "page_unified":
                    obj.can_use_write_back_jit = True
                    obj.staging_buffer = torch.empty(
                        (min(slots // p, 64), *shape[1:]), dtype=dtype, device="cuda")
                elif resolved:
                    obj.element_dim = 2 * width
                    obj.device_row_stride_bytes = obj.device_k_buffers[0].stride(0) * dtype.itemsize
                    obj.can_use_jit = hicache.can_use_hicache_jit_kernel(element_size=obj.token_stride_size, page_size=p)
                    obj.can_use_write_back_jit = (c["layout"] == "page_first" and not c["strided"] and
                        hicache.can_use_write_back_jit_kernel(element_size=obj.token_stride_size))
                    obj.k_data_refs = list(obj.k_buffer if c["layout"] == "layer_first" else obj.k_buffer.transpose(0, 1))
                    obj.v_data_refs = list(obj.v_buffer if c["layout"] == "layer_first" else obj.v_buffer.transpose(0, 1))
                    obj.k_data_ptrs, obj.v_data_ptrs = ptrs(obj.k_data_refs), ptrs(obj.v_data_refs)
                    if obj.can_use_write_back_jit:
                        shape = (min(slots // p, 64) * p, l + drafts, 2, width)
                        obj.staging_k_buffer = torch.empty(shape, dtype=dtype, device="cuda")
                        obj.staging_v_buffer = torch.empty_like(obj.staging_k_buffer)
            host_buffers = [obj.kv_buffer]
        else:
            from types import SimpleNamespace
            obj = ns["MambaPoolHost"]()
            obj.num_mamba_layers = l + drafts
            obj.temporal_state_elem_size = 0 if c["empty"] else 8
            obj.conv_state_shapes = [(8 if kernel else 7,)]
            obj.slot_state_device_tensors, obj.slot_state_buffers = [], []
            infos = []
            for i in range(1 + drafts):
                count, offset = (l, 0) if i == 0 else (1, 300 + (i - 1) * 10)
                components = []
                for comp in range(2):
                    width = (8 if kernel else 7) if comp else obj.temporal_state_elem_size
                    base = data((count, 12 * (2 if c["strided"] else 1), width), dtype if comp else torch.float32,
                                offset + comp * 100)
                    t = base[:, ::2] if c["strided"] else base
                    components.append(t)
                    bases.append(base)
                    device.append(t)
                side = data((12, 3), torch.int64, offset + 200)
                bases.append(side)
                device.append(side)
                obj.slot_state_device_tensors.append(side)
                obj.slot_state_buffers.append(host((12, 3), torch.int64))
                infos.append(SimpleNamespace(temporal=components[0], conv=[components[1]]))
            obj.buffer_info, obj.mtp_draft_buffer_infos = infos[0], infos[1:]
            obj.temporal_device_layers = [t for info in infos for t in info.temporal]
            obj.conv_device_layers = [[t for info in infos for t in info.conv[0]]]
            obj.temporal_buffer = host((12, l + drafts, 1, obj.temporal_state_elem_size), torch.float32)
            obj.conv_buffer = [host((12, l + drafts, 1, (8 if kernel else 7)), dtype)]
            obj.temporal_staging_buffer = obj.temporal_device_ptrs = None
            obj.conv_staging_buffers, obj.conv_device_ptrs = [None], [None]
            if kernel:
                obj.temporal_device_ptrs = torch.tensor([t.data_ptr() for t in obj.temporal_device_layers], dtype=torch.uint64, device="cuda")
                obj.conv_device_ptrs = [torch.tensor([t.data_ptr() for t in obj.conv_device_layers[0]], dtype=torch.uint64, device="cuda")]
            obj._temporal_can_use_jit, obj._conv_can_use_jit = False, [False]
            host_buffers = [obj.temporal_buffer, *obj.conv_buffer, *obj.slot_state_buffers]

        pages = list(range(65)) if c.get("many_pages") else (2, 0, 4)
        last = 66 if c.get("many_pages") else 4
        p *= c.get("dcp", 1)
        hi = torch.tensor([i * p + j for i in pages for j in range(p)] if not c["zero"] else [], dtype=torch.int64)
        di = torch.tensor([(last - i) * p + j for i in pages for j in range(p)] if not c["zero"] else [], dtype=torch.int64)
        ri = torch.tensor([(last + 1 - i) * p + j for i in pages for j in range(p)] if not c["zero"] else [], dtype=torch.int64)
        if kernel:
            hi, di, ri = hi.cuda(), di.cuda(), ri.cuda()
        # These methods run on the L2 engine's dedicated copy streams.
        # cudaMemcpyBatchAsync does not accept the legacy default stream.
        copy_stream = torch.cuda.Stream()
        copy_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(copy_stream):
            backup_hi = hi.cpu() if (resolved or single_resolved) and obj.can_use_write_back_jit else hi
            obj.backup_from_device_all_layer(None, backup_hi, di, ("kernel" if kernel else "direct"))
        copy_stream.synchronize()
        for b in bases:
            b.fill_(-2)
        copy_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(copy_stream):
            for layer in range(l):
                obj.load_to_device_per_layer(None, hi, ri, layer, ("kernel" if kernel else "direct"))
            for i in range(drafts):
                obj.load_to_device_per_layer(None, hi, ri, l + i, ("kernel" if kernel else "direct"), is_draft=True)
        copy_stream.synchronize()
        encoded = lambda tensors: [t.cpu().contiguous().view(torch.uint8).reshape(-1).tolist() for t in tensors]
        return dict(host=encoded(host_buffers), device=encoded(device), bases=encoded(bases))

    cases = []
    for mamba, layers, dtype, drafts in itertools.product((False, True), (1, 3), ("float32", "float16", "bfloat16"), (0, 1)):
        layouts = ("page_first", "page_first_direct") if mamba else ("layer_first", "page_first_direct")
        for layout, zero in itertools.product(layouts, (False, True)):
            cases.append(dict(mamba=mamba, layers=layers, dtype=dtype, drafts=drafts, layout=layout,
                              page=1 if mamba else 2, zero=zero, strided=False, empty=False))
    # The reference stages strided Mamba tensor slots; packed-draft lists have
    # a separate shape contract, so that unsupported combination is not
    # inferred.
    for mamba, empty in ((False, False), (True, False), (True, True)):
        cases.append(dict(mamba=mamba, layers=3, dtype="bfloat16", drafts=0,
                          layout="page_first_direct" if mamba else "layer_first",
                          page=1, zero=False, strided=True, empty=empty))
    if mamba_kernel:
        cases = [dict(c, backend="kernel") for c in cases if c["mamba"]]
    if mha_kernel:
        # The cache controller filters empty transfers. The low-level C10
        # launcher requires positive num_items (grid division).
        cases = [dict(mamba=False, layers=l, dtype=dtype, drafts=draft, layout=layout,
                      page=page, zero=zero, strided=False, empty=False, backend="kernel")
                 for l, dtype, draft, layout, page, zero in itertools.product(
                     (1, 3), ("float32", "float16", "bfloat16"), (0, 1),
                     ("layer_first", "page_first", "page_head"), (1, 2), (False,))]
    if resolved:
        # Small pages use register copies; page128/64B rows selects TMA on
        # eligible devices. Page-first packed rows exercise staged write-back;
        # strided rows exercise the non-staged all-layer path and padding.
        cases = [dict(mamba=False, layers=3, dtype=dtype, drafts=1, layout=layout,
                      page=page, width=width, slots=6*page, zero=False, strided=strided,
                      empty=False, backend="kernel", resolved=True)
                 for dtype, layout, strided, (page, width) in itertools.product(
                     ("float32", "float16", "bfloat16"), ("layer_first", "page_first"),
                     (False, True), ((1, 32), (128, 16)))]
        # Geometry-selected C10 load with staged backup (row32/64 bytes).
        cases += [dict(cases[0], dtype="bfloat16", layout="page_first", page=2, width=8, slots=12)]
        cases += [dict(cases[0], layout="page_first", page=2, slots=136, many_pages=True)]
    if unified:
        cases = [dict(mamba=False, layers=l, dtype=dtype, drafts=draft,
                      layout="page_unified", page=page, groups=groups, width=8,
                      slots=6*page, zero=False, strided=False, empty=False,
                      backend="kernel", resolved=True)
                 for l, dtype, draft, groups, page in itertools.product(
                     (1, 3), ("float32", "float16", "bfloat16"), (0, 1), (1, 2), (1, 2))]
        # Reuse staging across its 64-page boundary and exercise the register
        # branch naturally (a head-group row larger than a TMA stage).
        cases += [dict(cases[0], page=2, slots=136, many_pages=True),
                  dict(cases[0], width=8192)]
    if single:
        cases = []
        for payload, layout, page, dcp, drafts, zero in itertools.product(
                ("mla", "index"), ("layer_first", "page_first" if single_kernel else "page_first_direct"),
                (1, 2), (1, 2), (0, 1), (False,) if single_kernel else (False, True)):
            # The cache controller removes empty transfers before dispatch.
            # The MLA C10 operators require nonempty indices; invoking them
            # directly with zero rows bypasses that contract.
            for owned, sharded, strided in (([0, 1, 2], False, False),
                                             ([2, 0], False, False),
                                             ([2, 0], True, False),
                                             ([2, 0], True, True)):
                if (single_kernel and strided) or (not single_kernel and layout != "layer_first" and (sharded or strided)):
                    continue
                for dtype in (("uint8",) if payload == "index" else ("float32", "float16", "bfloat16")):
                    cases.append(dict(payload=payload, mamba=False, layers=3, owned=owned,
                        dtype=dtype, page=page, dcp=dcp, rank=dcp-1, drafts=drafts,
                        width=8, slots=12, zero=zero, layout=layout, sharded=sharded,
                        strided=strided, empty=False,
                        backend="kernel" if single_kernel else "direct",
                        reject=single_kernel and sharded and layout == "page_first"))
        if single_kernel:
            # The reference rejects unaligned index bytes, and MLA C10 cannot
            # copy strided rows.
            index_case = next(c for c in cases if c["payload"] == "index" and not c["zero"])
            mla_case = next(c for c in cases if c["payload"] == "mla" and not c["zero"])
            cases.extend([dict(index_case, width=7, reject=True),
                          dict(mla_case, strided=True, reject=True)])
    if single_resolved:
        cases = [dict(payload="mla", mamba=False, layers=3, owned=owned, dtype=dtype,
                      page=page, dcp=dcp, rank=dcp-1, drafts=1, width=width, slots=6*page,
                      zero=False, layout=layout, sharded=sharded, strided=strided,
                      empty=False, backend="kernel", resolved=True)
                 for dtype, layout, dcp, (page, width), (owned, sharded, strided) in itertools.product(
                     ("float32", "float16", "bfloat16"), ("layer_first", "page_first"),
                     (1, 2), ((1, 64), (128, 16)),
                     (([0, 1, 2], False, False), ([2, 0], False, True), ([2, 0], True, False),
                      ([2, 0], True, True)))]
        # Index loads stay C10; page-first backup stages at >=16-byte alignment.
        cases += [dict(cases[0], payload="index", dtype="uint8", layout=layout,
                       page=2, slots=12, dcp=dcp, rank=dcp-1, width=width,
                       owned=[2, 0], sharded=sharded, reject=sharded and layout == "page_first")
                  for layout, dcp, width, sharded in itertools.product(
                      ("layer_first", "page_first"), (1, 2), (8, 32, 128), (False, True))]
        # Exercise the bounded staging chunk boundary and geometry-selected C10.
        for payload in ("mla", "index"):
            cases.append(dict(cases[0], payload=payload, layout="page_first", page=2,
                              slots=136, width=32, many_pages=True))
        cases.append(dict(cases[0], dtype="bfloat16", layout="page_first", page=2, slots=12, width=8))
    if single_unified:
        cases = [dict(payload="mla", mamba=False, layers=3, owned=owned, dtype=dtype,
                      page=page, dcp=dcp, rank=dcp-1, drafts=drafts, width=8, slots=6*page,
                      zero=False, layout="page_unified", sharded=False, strided=False,
                      empty=False, backend="kernel", resolved=True)
                 for dtype, page, dcp, drafts, owned in itertools.product(
                     ("float32", "float16", "bfloat16"), (1, 2), (1, 2), (0, 1),
                     ([0, 1, 2], [2, 0]))]
        # Cross the 64-page staging boundary after DCP localization, and force
        # register load-back using rows larger than a TMA stage.
        cases += [dict(cases[0], page=2, dcp=2, rank=1, slots=136, many_pages=True),
                  dict(cases[0], layers=1, owned=[0], width=16384),
                  dict(cases[0], sharded=True, reject=True),
                  dict(cases[0], strided=True, reject=True)]
    result = subprocess.run([sys.argv[1]], input="".join(json.dumps(c) + "\n" for c in cases),
                            text=True, capture_output=True, timeout=480)
    if result.returncode == 77:
        return 77
    assert result.returncode == 0, (result.returncode, len(result.stdout.splitlines()),
                                    cases[len(result.stdout.splitlines())] if len(result.stdout.splitlines()) < len(cases) else None,
                                    result.stderr)
    actual = [json.loads(line) for line in result.stdout.splitlines()]
    assert len(actual) == len(cases), (len(actual), len(cases))
    if "--native-only" in sys.argv:
        print(json.dumps(dict(cases=len(cases), native_roundtrip=True,
                              library_sha256=hashlib.sha256(Path(library).read_bytes()).hexdigest())))
        return 0
    expected = []
    for c in cases:
        try:
            value = reference(c)
            assert not c.get("reject"), ("T unexpectedly accepted", c)
            expected.append(value)
        except (ValueError, NotImplementedError):
            if not c.get("reject"):
                raise
            expected.append(dict(rejected=True))
        except Exception as exc:
            raise RuntimeError(f"T reference failed for {c}") from exc
    for c, native, upstream in zip(cases, actual, expected):
        assert native == upstream, c
    print(json.dumps(dict(cases=len(cases), exact=True, real_upstream_ops=True, sources=SOURCES,
                          reference="target-runtime",
                          library_sha256=hashlib.sha256(Path(library).read_bytes()).hexdigest())))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
