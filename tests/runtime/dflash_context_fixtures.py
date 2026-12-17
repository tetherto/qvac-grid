"""Upstream worker context flow; called inside the source-hashed model fixture builder."""
import ast
import contextlib
import hashlib
import logging
import math
from types import SimpleNamespace, MethodType
from typing import Optional


def make_worker(root, model, torch):
    import triton
    from sglang.kernels.ops.speculative.fused_kv_materialize import FusedKVMaterializeHelper
    from sglang.kernels.ops.kvcache.kvcache import store_cache
    from sglang.kernels.ops.kvcache.cache_move import set_kv_buffer_prefix_valid_tiled
    path = root / "srt/speculative/dflash_worker_v2.py"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == "287f8ad21272e22d219b75e51472c98a571bb79029a663ee8a47e3680e02dc10"
    helper = root / "kernels/ops/speculative/fused_kv_materialize.py"
    assert hashlib.sha256(helper.read_bytes()).hexdigest() == "b8dd985b7764d3212e9e3045b2daa5be0c481215346ab28f2513f8201e9cbfeb"
    pool_path = root / "srt/mem_cache/memory_pool.py"
    assert hashlib.sha256(pool_path.read_bytes()).hexdigest() == "0c4461ec6ff14a02fa7b54da5e3c93fbd3b1b08f27ba2c26ac9e34c2f6c3a66a"
    scope = dict(torch=torch, triton=triton, math=math, Optional=Optional,
        logger=logging.getLogger("dflash-context-oracle"),
        _get_fused_kv_materialize_helper=lambda: FusedKVMaterializeHelper,
        get_parallel=lambda: SimpleNamespace(tp_rank=0),
        # The TP1 fixture uses dense torch.nn.Linear in place of distributed
        # linears; test its equivalent unquantized/no-bias eligibility here.
        can_dflash_use_fused_qkv_proj=lambda p: (p.bias is None, "bias"),
        draft_tp_context=lambda *a: contextlib.nullcontext(), _is_npu=False,
        DFlashMLAAttention=type("UnusedMLA", (), {}), _unit_scale_on_hip=lambda x: x,
        KVWriteLoc=lambda loc, **kw: SimpleNamespace(loc=loc, **kw),
        layer_window_locs=lambda *a: None,
        set_kv_buffer_prefix_valid_tiled=set_kv_buffer_prefix_valid_tiled)
    tree = ast.parse(path.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "DFlashWorkerV2")
    names = {"_init_fused_kv_helper", "_append_target_hidden_to_draft_kv_by_loc",
             "_append_target_hidden_sequential", "_append_target_hidden_fused"}
    methods = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert {n.name for n in methods} == names
    future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[future, *methods], type_ignores=[])), str(path), "exec"), scope)
    write = next(n for n in ast.parse(pool_path.read_text()).body
                 if isinstance(n, ast.FunctionDef) and n.name == "_set_kv_buffer_prefix_valid_impl")
    exec(compile(ast.Module(body=[write], type_ignores=[]), str(pool_path), "exec"), scope)

    class Layer:
        def __init__(self, attn):
            attn.attn.k_scale = attn.attn.v_scale = None
            shape = (129, attn.num_kv_heads, attn.head_dim)
            self.k = torch.full(shape, .5)
            self.v = torch.full(shape, -.5)
        def store(self, attn, loc, k, v, *scales):
            assert loc.physical
            store_cache(k.flatten(1), v.flatten(1), self.k.flatten(1), self.v.flatten(1), loc.loc)
        def store_prefix(self, attn, loc, commit, k, v, *scales):
            assert loc.physical
            scope["_set_kv_buffer_prefix_valid_impl"](k, v, self.k, self.v,
                loc.loc, commit, self.k.shape[1] * self.k.shape[2], self.k.dtype)

    caches = [Layer(layer.self_attn) for layer in model.layers]
    worker = SimpleNamespace(draft_model=model, device=torch.device("cuda:0"),
        model_runner=SimpleNamespace(device=torch.device("cuda:0")),
        draft_model_runner=SimpleNamespace(token_to_kv_pool=SimpleNamespace(
            layer_router=SimpleNamespace(layer=lambda i: caches[i]))),
        target_worker=SimpleNamespace(model_runner=SimpleNamespace(model_config=SimpleNamespace(context_len=8192))),
        block_size=8, lilicorr=None, draft_parallel_layout=None,
        _use_fused_kv_materialize=True, _fused_kv_helper=None)
    for name in names: setattr(worker, name, MethodType(scope[name], worker))
    worker._init_fused_kv_helper()
    assert worker._use_fused_kv_materialize == (model.layers[0].self_attn.qkv_proj.bias is None)
    return worker, caches


def write_context_fixture(root, model, target, positions, values, version, torch):
    worker, caches = make_worker(root, model, torch)
    rows = target.shape[0]
    # Shape stays constant across versions so changed-input graph replay is real.
    padded = torch.cat((target, torch.randn(3, target.shape[1])), dim=0) if rows else target
    locations = torch.randperm(128)[:rows] + 1
    if rows: locations[0] = 0  # Ordinary writer skips this; prefix writer doesn't.
    bs = 8 if rows == 64 else 1
    block = rows // bs
    commit = (torch.arange(bs) + version * 3) % (block + 1)
    commit[-1] = block if version else 0
    prefix_locations = locations.reshape(bs, block).clone()
    prefix_locations = torch.where(torch.arange(block)[None] < commit[:, None], prefix_locations, -1000000)
    values.update(ctx_target=padded, ctx_loc=locations, ctx_positions=positions,
        ctx_loc_2d=prefix_locations, ctx_commit=commit,
        ctx_fused=torch.tensor([int(worker._use_fused_kv_materialize)], dtype=torch.int64))
    for mode in ("ordinary", "prefix"):
        for cache in caches: cache.k.fill_(.5); cache.v.fill_(-.5)
        kwargs = dict(target_hidden=padded, positions=positions, cache_loc=locations)
        if mode == "prefix": kwargs.update(cache_loc_2d=prefix_locations, commit_lens=commit)
        worker._append_target_hidden_to_draft_kv_by_loc(**kwargs)
        for i, cache in enumerate(caches):
            values[f"ctx_{mode}_k.{i}"] = cache.k.clone()
            values[f"ctx_{mode}_v.{i}"] = cache.v.clone()
    assert worker._use_fused_kv_materialize == bool(values["ctx_fused"].item())
    base = dict(target_hidden=padded, cache_loc=locations, positions=positions)
    invalid = [dict(target_hidden=None), dict(target_hidden=padded.flatten()),
        dict(cache_loc=locations.unsqueeze(0)), dict(positions=positions.unsqueeze(0)),
        dict(target_hidden=padded[:1], cache_loc=torch.cat((locations, torch.ones(4, dtype=torch.int64)))),
        dict(positions=torch.cat((positions, torch.ones(1, dtype=torch.int64)))),
        dict(cache_loc_2d=prefix_locations.unsqueeze(0), commit_lens=commit),
        dict(cache_loc_2d=torch.zeros((1, rows + 1), dtype=torch.int64), commit_lens=commit),
        dict(cache_loc_2d=prefix_locations),
        dict(cache_loc_2d=prefix_locations, commit_lens=torch.zeros(bs + 1, dtype=torch.int64)),
        dict(swa_cache_loc=torch.zeros(rows + 1, dtype=torch.int64)),
        dict(target_hidden=torch.empty(0, 2, 3), cache_loc=locations.unsqueeze(0))]
    results = []
    for change in invalid:
        try:
            worker._append_target_hidden_to_draft_kv_by_loc(**(base | change))
            results.append(0)
        except ValueError: results.append(1)
        except RuntimeError: results.append(2)
    values["ctx_reject"] = torch.tensor(results, dtype=torch.int64)
