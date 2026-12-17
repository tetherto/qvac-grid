"""Source-hashed upstream router/location protocol: CPU only, no serving imports."""
from __future__ import annotations
import ast
import dataclasses
import hashlib
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
import types
from typing import Optional, Dict


def main():
    source = os.environ.get("QVAC_GRID_TEST_UPSTREAM_SOURCE")
    venv = os.environ.get("QVAC_GRID_TEST_UPSTREAM_VENV")
    python = str(Path(venv, "bin/python")) if venv else None
    if not source or not python or not Path(source).is_dir() or not Path(python).is_file():
        print("QVAC_GRID_TEST_SKIPPED: T source/interpreter required")
        return 77
    if Path(sys.prefix).resolve() != Path(venv).resolve():
        return subprocess.run([python, __file__, *sys.argv[1:]]).returncode
    import torch
    import msgspec
    torch.set_num_threads(1)
    root = Path(source) / "python/sglang/srt/mem_cache"
    hashes = {"kv/router.py": "cb87d056b2e4e43fcf6446de8354b42ace799eaa97f7cf18b824c708f1c01826",
              "memory_pool.py": "0c4461ec6ff14a02fa7b54da5e3c93fbd3b1b08f27ba2c26ac9e34c2f6c3a66a"}
    for name, digest in hashes.items():
        if not (root / name).is_file():
            print("QVAC_GRID_TEST_SKIPPED: T router/pool sources required")
            return 77
        assert hashlib.sha256((root / name).read_bytes()).hexdigest() == digest
    # Dynamic imports inside the unchanged reference router resolve to the
    # extracted location definitions and a nominal MLA type. No oracle body is
    # rewritten.
    poolmod = types.ModuleType("sglang.srt.mem_cache.memory_pool")
    poolmod.__dict__.update(torch=torch, Optional=Optional, Dict=Dict,
                            dataclass=dataclasses.dataclass, KW_ONLY=dataclasses.KW_ONLY)
    sys.modules[poolmod.__name__] = poolmod
    names = {"KVWriteLoc", "_check_dense_loc", "unwrap_write_loc", "write_loc_is_physical", "layer_window_locs"}
    nodes = [n for n in ast.parse((root / "memory_pool.py").read_text()).body
             if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name in names]
    assert {n.name for n in nodes} == names
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(root / "memory_pool.py"), "exec"), poolmod.__dict__)
    decl = types.ModuleType("sglang.srt.mem_cache.kv.decl"); decl.KV_PART = "kv"
    viewsmod = types.ModuleType("sglang.srt.mem_cache.kv.memory.views"); viewsmod.MLAKVView = type("MLAKVView", (), {})
    sys.modules[decl.__name__] = decl; sys.modules[viewsmod.__name__] = viewsmod
    module = types.ModuleType("t_router"); sys.modules[module.__name__] = module
    exec(compile((root / "kv/router.py").read_text(), str(root / "kv/router.py"), "exec"), module.__dict__)
    # Use the reference's ordinary MHA conversion and physical CPU store as
    # the oracle for the real native pool adapter, including input
    # mutation/cast bytes.
    tree = ast.parse((root / "memory_pool.py").read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "MHATokenToKVPool")
    methods = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in {"set_kv_buffer", "_store_kv_layer"}]
    impl = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_set_kv_buffer_impl")
    scope = dict(poolmod.__dict__, _is_cuda=False, _is_hip=False, _is_xpu=False,
                 _is_cpu=True, _cpu_has_amx_support=False, maybe_detect_oob=lambda *a: None)
    exec(compile(ast.Module(body=[impl, *methods], type_ignores=[]), str(root / "memory_pool.py"), "exec"), scope)
    runner = types.ModuleType("sglang.srt.model_executor.runner"); runner.get_is_capture_mode = lambda: False
    sys.modules[runner.__name__] = runner
    Loc = poolmod.KVWriteLoc
    def tensor(v): return None if v is None else torch.tensor(v, dtype=torch.int64)
    def vals(v): return None if v is None else v.flatten().tolist()
    def bundle(b): return [vals(b.loc), vals(b.full_loc), b.physical, None if b.window_locs is None else {n: vals(v) for n, v in b.window_locs.items()}]
    def route(k): return [k.route.sub_pool, k.route.part, k.route.index, k.route.window, k.view_layer_id, k.owner, k.plain]
    def sub(s): return None if s is None else [s.name, list(s.layer_ids), s.window]
    class View:
        def __init__(self, name): self.name = name; self._sub_pool_name = name + "_backing"
        def set_kv_buffer(self, layer, loc, k, v, **kw): self.last = [self.name, layer.layer_id, kw.get("layer_id_override"), *bundle(loc)]
    def oracle(c):
        pool = View("pool"); pool.start_layer = c["start"]; pool.layer_num = c["count"]
        pool.requires_physical_write_loc = c["physical"]
        waits = []
        pool.layer_transfer_counter = types.SimpleNamespace(wait_until=waits.append) if c["counter"] else None
        views = {"pool": pool}
        def view(n):
            if n not in views: views[n] = View(n)
            return views[n]
        router = module.PlainPoolRouter(pool, "full") if c["plain"] else module.KVLayerRouter.from_layer_maps(
            pool, [(m["name"], view(m["view"]), dict(m["indices"])) for m in c["maps"]], owner=c["owner"], roles=c["roles"], windows=c["windows"])
        out = []
        for op in c["ops"]:
            try:
                result = None; name = op["op"]
                if name == "mha":
                    dtypes = [torch.float32, torch.bfloat16, torch.float8_e4m3fn]
                    n = op["n"]; dtype = dtypes[op["output"]]
                    k = (torch.arange(n*8, dtype=torch.float32)*79-500).reshape(n, 1, 8).to(dtypes[op["input"]]); v = -k.clone()
                    storage_dtype = torch.uint8 if dtype == torch.float8_e4m3fn else dtype
                    p = types.SimpleNamespace(is_quantized_kv_cache=False, kv_cache_layout="nhd", use_hnd=False,
                        dtype=dtype, store_dtype=storage_dtype, start_layer=0, size=16, page_size=1, row_dim=8, v_row_dim=8,
                        device_module=None, alt_stream=None, _check_physical_write_loc=lambda *a: None,
                        k_buffer=[torch.zeros((17, 1, 8), dtype=storage_dtype)], v_buffer=[torch.zeros((17, 1, 8), dtype=storage_dtype)])
                    p._store_kv_layer = types.MethodType(scope["_store_kv_layer"], p)
                    scales = (None, None) if op["scale"] == 0 else (2., 3.) if op["scale"] == 1 else (torch.tensor(2.), torch.tensor(3.))
                    scope["set_kv_buffer"](p, types.SimpleNamespace(layer_id=0), Loc(torch.arange(n)+2, physical=True), k, v, *scales)
                    result = [vals(t.contiguous().view(torch.uint8)) for t in [p.k_buffer[0], p.v_buffer[0], k, v]]
                elif name == "snapshot": result = [[sub(s) for s in router.sub_pools()], list(router.layer_ids()), None if router.wrapped_view() is None else router.wrapped_view().name]
                elif name == "enable": router.load_parts_layer_wise()
                elif name == "wait": router.wait_for_part(op["part"])
                elif name == "bind": router.bind_part(sub_pool=op["sub"], part=op["part"], view=view("state"), indices=dict(op["indices"]), view_layer_ids=None if op["view_ids"] is None else dict(op["view_ids"]))
                elif name == "part": result = [{str(k): v for k, v in router.part_indices(op["part"]).items()}, None if router.part_view(op["part"]) is None else router.part_view(op["part"]).name]
                elif name == "sub": result = [sub(router.sub_pool(op["name"])), router.routes_to(op["name"]), router.storage_name(op["name"])]
                elif name in ("route", "read"): result = route(getattr(router, "layer" if name == "route" else "read")(op["id"], op["part"]))
                elif name == "plays": result = router.plays(op["id"], op["role"])
                elif name in ("write", "loc"):
                    loc = tensor(op["loc"])
                    if op["strided"]: loc = torch.stack((loc, loc), -1).select(-1, 0)
                    b = Loc(loc, full_loc=tensor(op["full"]), physical=op["physical"], window_locs=None if op["windows"] is None else {n: tensor(v) for n, v in op["windows"].items()})
                    if name == "loc": result = bundle(b)
                    else:
                        k = router.layer(op["id"]); k.store(types.SimpleNamespace(layer_id=op["id"]), b, None, None); result = k.view.last
                elif name == "batch":
                    b = types.SimpleNamespace(out_cache_loc=tensor(op["loc"]), encoder_out_cache_loc=tensor(op["encoder"]), out_cache_loc_is_physical=op["physical"])
                    loc = Loc.for_layer(b, types.SimpleNamespace(is_cross_attention=op["cross"]))
                    result = [vals(loc.loc), loc.physical]
                else: raise ValueError(name)
                out.append(result)
            except (AssertionError, KeyError, ValueError): out.append("error")
        return [out, waits]
    cases = []
    for plain, start, counter, physical, owner, mapping in itertools.product(
            (False, True), (0, 17), (False, True), (False, True), (None, "window"), range(4)):
        maps = [dict(name="full", view="pool", indices=[[start + 2, 0], [start, 1]]),
                dict(name="window", view="window_view", indices=[[start + 1, 1], [start + 3, 0]])]
        if mapping == 1: maps = maps[1:]
        if mapping == 2: maps[0]["view"] = "wrapped"
        if mapping == 3: maps = []
        ops = [dict(op="snapshot")]
        for name in ("full", "window", "swa", "absent"):
            ops.append(dict(op="sub", name=name))
            ops.append(dict(op="plays", id=start + 1, role=name))
        for i in (-1, 0, 1, 2, 3, 8):
            for op in ("route", "read"): ops.append(dict(op=op, id=start+i, part="kv"))
        for n, full, windows, mark, strided in itertools.product((0, 1, 3), (None, [9, 8, 7, 6]), (None, {}, {"window": [6, 5, 4, 3]}), (False, True), (False, True)):
            for i in (start, start+1):
                ops.append(dict(op="write", id=i, loc=list(range(n)), full=full, windows=windows, physical=mark, strided=strided))
            ops.append(dict(op="loc", loc=list(range(n)), full=full, windows=windows, physical=mark, strided=strided))
        for cross, mark in itertools.product((False, True), repeat=2): ops.append(dict(op="batch", loc=[1, 2], encoder=[7], physical=mark, cross=cross))
        ops += [dict(op="part", part="missing"), dict(op="wait", part="missing"),
                dict(op="bind", sub="state_pool", part="state", indices=[[start+3, 0], [start+1, 1]], view_ids=[[start+3, 44], [start+1, 55]]),
                dict(op="bind", sub="state_pool", part="empty", indices=[], view_ids=None), dict(op="part", part="state"),
                dict(op="read", id=start+3, part="state"), dict(op="wait", part="state"), dict(op="enable"),
                dict(op="read", id=start+1, part="state"), dict(op="wait", part="state"), dict(op="wait", part="empty"),
                dict(op="bind", sub="state_pool", part="state", indices=[], view_ids=None), dict(op="snapshot")]
        cases.append(dict(plain=plain, start=start, count=4, counter=counter, physical=physical, owner=owner,
                          maps=maps, roles={"swa": "window"}, windows={"window": 127}, ops=ops))
    cases.append(dict(cases[0], ops=[dict(op="mha", n=n, input=i, output=o, scale=s)
        for n, i, o, s in itertools.product((0, 1, 3), (0, 1), (0, 1, 2), (0, 1, 2))]))
    expected = [oracle(c) for c in cases]
    run = subprocess.run([sys.argv[1]], input="".join(json.dumps(c)+"\n" for c in cases), capture_output=True, text=True, timeout=120)
    assert run.returncode == 0, run.stderr
    actual = [json.loads(line) for line in run.stdout.splitlines()]
    assert len(actual) == len(expected)
    for i, (a, e) in enumerate(zip(actual, expected)):
        if a != e:
            for j, (x, y) in enumerate(zip(a[0], e[0])):
                assert x == y, (i, cases[i]["ops"][j], x, y)
            assert a[1] == e[1], (i, "wait ordering", a[1], e[1])
    print(f"PASS: {len(cases)} router scenarios, {sum(len(c['ops']) for c in cases)} operations exact")
    return 0

if __name__ == "__main__": sys.exit(main())
