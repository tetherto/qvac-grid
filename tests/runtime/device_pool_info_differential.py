"""Execute SGLang's unchanged device descriptor methods on CPU tensor views."""
from __future__ import annotations

import ast
from collections.abc import Callable
from enum import Enum
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

SOURCE = "python/sglang/srt/mem_cache/device_pool_info.py"
SHA = "7996321dfcc93e1b17a37328bb620e96d926a1f7ffa2ffc89fd7195a77ff0f74"
PAGED_SOURCE = "python/sglang/srt/mem_cache/deepseek_v4_buffer_info.py"
PAGED_SHA = "571524f48bb791c8ec9d41f73474e1243fb7534b652d78cc774f6f5f10ef707c"


def main():
    venv = os.environ.get("QVAC_GRID_TEST_UPSTREAM_VENV")
    python = str(Path(venv, "bin/python")) if venv else None
    if python and not Path(python).is_file():
        print("QVAC_GRID_TEST_SKIPPED: T Python runtime missing")
        return 77
    if venv and Path(sys.prefix).resolve() != Path(venv).resolve():
        os.execv(python, [python, *sys.argv])
    root = os.environ.get("QVAC_GRID_TEST_UPSTREAM_SOURCE")
    if not root or any(not (Path(root) / path).is_file() for path in [SOURCE, PAGED_SOURCE]):
        print("QVAC_GRID_TEST_SKIPPED: T sources required")
        return 77
    try:
        import torch
        import msgspec
    except ImportError:
        print("QVAC_GRID_TEST_SKIPPED: T Torch/msgspec required")
        return 77
    torch.set_num_threads(1)
    raw = (Path(root) / SOURCE).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == SHA
    tree = ast.parse(raw)
    names = {"IndexKeyLayout", "IndexKeyBufferInfo", "MLASplitBuffers", "MLABufferInfo"}
    nodes = [n for n in tree.body if getattr(n, "name", None) in names
             or isinstance(n, ast.ImportFrom) and n.module == "__future__"]
    pool = next(n for n in tree.body if getattr(n, "name", None) == "DevicePoolInfo")
    nodes.append(next(n for n in pool.body if getattr(n, "name", None) == "__post_init__"))
    ns = dict(torch=torch, msgspec=msgspec, Enum=Enum, Callable=Callable)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), SOURCE, "exec"), ns)
    raw = (Path(root) / PAGED_SOURCE).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == PAGED_SHA
    # This metadata-only module imports no serving code; execute it unchanged.
    exec(compile(raw, PAGED_SOURCE, "exec"), ns)

    def tensor(spec):
        shape = spec["shape"].copy()
        if spec["strided"]:
            shape[-1] *= 2
        t = torch.empty(shape, dtype=getattr(torch, spec["dtype"]))
        return t[..., ::2] if spec["strided"] else t

    def reference(op):
        try:
            ids = None if op["layers"] is None else tuple(op["layers"])
            if op["kind"] == "pool":
                ns["__post_init__"](SimpleNamespace(pool_name="indexer", layer_ids=ids))
            elif op["kind"] == "index":
                layouts = list(ns["IndexKeyLayout"])
                info = ns["IndexKeyBufferInfo"](
                    page_size=op["page"], compress_ratio=op["ratio"],
                    buffers=tuple(tensor(x) for x in op["buffers"]),
                    key_layout=layouts[op["layout"]] if 0 <= op["layout"] < len(layouts) else "invalid",
                    kernel_page_size=op["kernel_page"])
                info.validate(layer_ids=ids)
                return dict(valid=True, page_bytes=info.page_bytes,
                            kernel_bytes=info.kernel_page_bytes,
                            views=[dict(shape=list(view.shape), bytes=view.nbytes,
                                        alias=view.data_ptr() == original.data_ptr())
                                   for view, original in zip(info.page_views(), info.buffers)])
            elif op["kind"] == "paged":
                buffers = [tensor(x) for x in op["buffers"]]
                info = ns["DSV4PagedBufferInfo"].from_buffers(
                    buffers, page_slots=op["slots"], layout=op["layout"])
                views = [dict(shape=list(view.shape), stride=list(view.stride()),
                              alias=view is original)
                         for view, original in zip(info.buffers, buffers)]
                buffers.clear()
                for buffer in info.buffers:
                    buffer.fill_(1)
                return dict(valid=True, page_bytes=info.page_bytes, slots=info.page_slots,
                            layout=info.layout, views=views,
                            retained=info.buffers[0][0].float().sum().item() == info.buffers[0][0].numel())
            elif op["kind"] == "checkpoint":
                states = tuple(ns["DSV4StateBufferInfo"](
                    pages=tensor(x), ring_size=op["ring"], dtype=getattr(torch, op["dtype"]))
                    for x in op["buffers"])
                info = ns["DSV4CheckpointBufferInfo"](states=states)
                ns["__post_init__"](SimpleNamespace(pool_name="state", layer_ids=ids))
                return dict(valid=True, states=[dict(shape=list(s.pages.shape), ring=s.ring_size,
                                                    alias=s.pages is original.pages,
                                                    dtype_matches=s.dtype == getattr(torch, op["dtype"]))
                                               for s, original in zip(info.states, states)])
            else:
                buffers = tuple(tensor(x) for x in op["buffers"])
                if op["split"]:
                    buffers = ns["MLASplitBuffers"](
                        k=None, v=None, index_k=None if op["index_buffer"] is None else tensor(op["index_buffer"]),
                        index_scales=None, index_layer_indices=tuple(op["index_slots"]),
                        k_width=32, v_width=0, index_width=128)
                info = ns["MLABufferInfo"](
                    buffers=buffers, data_ptrs=None, layer_indices=tuple(op["slots"]),
                    device_layer_num=op["device_layers"], page_size=64,
                    kv_lora_rank=32, qk_rope_head_dim=0, kv_cache_dim=32,
                    dtype=getattr(torch, op["dtype"]), device=torch.device("cpu"))
                info.validate(layer_ids=ids)
            return dict(valid=True)
        except (ValueError, TypeError, IndexError, RuntimeError, ZeroDivisionError):
            return dict(valid=False)

    def spec(shape, dtype="uint8", strided=False):
        return dict(shape=shape, dtype=dtype, strided=strided)

    cases = []
    for layout, width in [(0, 132), (1, 68), (2, 16)]:
        for page in [1, 8, 64, 256]:
            for ratio in [1, 2, 4, 8]:
                if page % ratio:
                    continue
                rows = page // ratio
                shape = [3, rows * width] if layout != 2 else [3 * rows, 2, 4]
                dtype = "uint8" if layout != 2 else "bfloat16"
                op = dict(kind="index", layers=[3, 7], layout=layout, page=page, ratio=ratio,
                          kernel_page=None, buffers=[spec(shape, dtype), spec(shape, dtype)])
                cases.append(op)
                for updates in [dict(layers=None), dict(layers=[]), dict(layers=[3]),
                                dict(page=0), dict(page=-1), dict(ratio=0), dict(ratio=page + 1),
                                dict(layout=7), dict(buffers=[]),
                                *[dict(kernel_page=k) for k in [0, 1, rows, rows + 1]]]:
                    cases.append(dict(op, **updates))
                for changed in [spec(shape, dtype, True), spec([0, *shape[1:]], dtype),
                                spec([*shape[:-1], shape[-1] + 1], dtype),
                                spec(shape, "float32")]:
                    cases.append(dict(op, buffers=[op["buffers"][0], changed]))
    # KEY_ROWS compares bytes, not dtype/head geometry. Keep that contract.
    cases.append(dict(kind="index", layers=[0, 1], layout=2, page=8, ratio=2,
                      kernel_page=None, buffers=[spec([12, 2, 4], "bfloat16"), spec([8, 1, 4], "float32")]))
    for dtype in ["bfloat16", "float32", "float8_e4m3fn", "uint8"]:
        for slots, count in [([], 0), ([0], 1), ([1, 3], 4), ([3, 1], 4)]:
            op = dict(kind="mla", layers=list(range(10, 10 + len(slots))), slots=slots,
                      device_layers=count, dtype=dtype, split=False, index_slots=[], index_buffer=None,
                      buffers=[spec([8, 1, 32], dtype) for _ in slots])
            cases.extend([op, dict(op, layers=None), dict(op, layers=[99] * (len(slots) + 1)),
                          dict(op, device_layers=-1)])
            if slots:
                for mutation in [dict(slots=[-1, *slots[1:]]), dict(slots=[count, *slots[1:]]),
                                 dict(slots=[0, 0]), dict(buffers=[])]:
                    cases.append(dict(op, **mutation))
                for changed in [spec([8, 2, 32], dtype), spec([8, 32], dtype),
                                spec([8, 1, 64], dtype), spec([0, 1, 32], dtype),
                                spec([8, 1, 32], dtype, True), spec([8, 1, 32], "uint8")]:
                    cases.append(dict(op, buffers=[changed, *op["buffers"][1:]]))
            for index_slots in [[], [0], [0, 2]]:
                for size in [None, 0, 1, 2]:
                    cases.append(dict(op, split=True, index_slots=index_slots,
                                      index_buffer=None if size is None else spec([size, 3, 8])))
    for layers in [[], [0], [1, 5], [5, 1], [0, 0], [-1], [0, -1]]:
        cases.append(dict(kind="pool", layers=layers))
    for layout in ["v4", "v41", "v41_fp4", "v41_new", "v41_fp4_new", "uniform_fp8",
                   "unified", "index_fused", "index_fp4", "pa_nd", "consumer_validated"]:
        for dtype in ["uint8", "bfloat16", "float32", "float8_e4m3fn"]:
            for shape in [[2, 16], [3, 2, 8], [1], [2, 0], [0, 16], []]:
                op = dict(kind="paged", layers=None, layout=layout, slots=4,
                          buffers=[spec(shape, dtype)])
                cases.append(op)
                if shape:
                    cases.append(dict(op, buffers=[spec(shape, dtype, True)]))
            cases.append(dict(kind="paged", layers=None, layout=layout, slots=0, buffers=[]))
        cases.append(dict(kind="paged", layers=None, layout=layout, slots=-1,
                          buffers=[spec([2, 8]), spec([3, 4], "float32", True)]))
    for layers in [[], [0], [5, 1], [-1], [1, 1]]:
        for dtype in ["bfloat16", "float32"]:
            for ring in [0, 1, 8, -1]:
                cases.append(dict(kind="checkpoint", layers=layers, dtype=dtype, ring=ring,
                                  buffers=[spec([3, 32]) for _ in layers]))

    expected = [reference(op) for op in cases]
    result = subprocess.run([sys.argv[1]], input="".join(json.dumps(op) + "\n" for op in cases),
                            capture_output=True, text=True, check=True)
    actual = [json.loads(line) for line in result.stdout.splitlines()]
    assert len(actual) == len(expected), (len(actual), len(expected), result.stderr)
    for i, (want, got) in enumerate(zip(expected, actual)):
        assert want == got, (i, cases[i], want, got)
    print(f"T device descriptors: {len(cases)} exact cases ({sum(x['valid'] for x in expected)} valid)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
