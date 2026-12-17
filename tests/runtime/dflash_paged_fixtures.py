"""SGLang's real FA3 extend after its unchanged context-injection worker.

Allocation and distributed setup are explicit fixture boundaries. The model,
context kernels, backend forward and FA3 operator execute the reference
checkout's code unchanged.
"""
import ast
import hashlib
from types import MethodType, SimpleNamespace as NS


def prepare_paged_fixture(root, model, bs, block, version, torch, window=None, verify=False):
    from dflash_context_fixtures import make_worker
    from sglang.srt.layers.radix_attention import AttentionType
    from sglang.srt.model_executor.forward_mode import ForwardMode
    from sglang.kernels.ops.attention.flash_attention_v3 import flash_attn_with_kvcache

    path = root / "srt/layers/attention/flashattention_backend.py"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == "8b389ce8288d8ee18896c59309b9d5ec1bcbc51dca1e3eed788cc3bfc41c33f6"
    cls = next(n for n in ast.parse(path.read_text()).body
               if isinstance(n, ast.ClassDef) and n.name == "FlashAttentionBackend")
    names = {"forward_extend", "prepare_paged_mha_query", "_mxfp8_sf_kwargs"}
    nodes = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert {n.name for n in nodes} == names
    scope = dict(torch=torch, AttentionType=AttentionType, is_cp_active=lambda b: False,
                 window_write_locs=lambda *a: None,
                 KVWriteLoc=NS(for_layer=lambda b, l, **kw: NS(loc=b.out_cache_loc, physical=True)))
    future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[future, *nodes], type_ignores=[])),
                 str(path), "exec"), scope)
    worker, caches = make_worker(root, model, torch)
    # A fragmented shared physical address space. Inactive rows/padding remain
    # sentinel-filled and are compared along with all live KV rows.
    table = (torch.randperm(128) + 1).reshape(8, 16)
    reqs = torch.randperm(8)[:bs]
    prefix = (torch.arange(bs) + version * 3) % 8
    lens = prefix + block
    ctx_loc = table[reqs, :7].reshape(-1)
    ctx_pos = torch.arange(7).expand(bs, -1).reshape(-1).contiguous()
    target = torch.randn(bs * 7, model.config.hidden_size * model.num_context_features) * .1
    worker._append_target_hidden_to_draft_kv_by_loc(
        target_hidden=target, cache_loc=ctx_loc, positions=ctx_pos)
    positions = prefix[:, None] + torch.arange(block)[None, :]
    out_loc = table[reqs[:, None], positions].reshape(-1)
    draft_table = table
    if window is not None:
        path = root / "kernels/ops/speculative/cache_locs.py"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == "d1afb001bbf89cf5e218af7941fce7248f06883a9ea986c8b35f6948588d3d78"
        from sglang.kernels.ops.speculative.cache_locs import rebuild_compact_draft_req_to_token_func
        draft_table = table.clone()
        draft_prefix = prefix.clamp_max(window).int()
        rebuild_compact_draft_req_to_token_func(draft_req_to_token=draft_table,
            target_req_to_token=table, req_pool_indices=reqs,
            suffix_start=prefix - draft_prefix.long(), draft_prefix_lens=draft_prefix,
            verify_out_cache_loc_2d=out_loc.view(bs, block), batch_size=bs, block_size=block)
        lens = draft_prefix.long() + block
    qo = torch.arange(bs + 1, dtype=torch.int32) * block
    kv = torch.cat((torch.zeros(1, dtype=torch.int32), lens.cumsum(0).int()))
    metadata = NS(image_token_ranges=None, swa_out_cache_loc=None, swa_spec_metadata=None,
                  page_table=draft_table[reqs].int(), cu_seqlens_q=qo, cu_seqlens_k=kv,
                  cache_seqlens_int32=lens.int(), max_seq_len_q=block)
    backend = NS(forward_metadata=metadata, _ver_for=lambda *a, **kw: 3,
        use_mla=False, fa_skip_kv_cache=False, kv_cache_is_mxfp8=False,
        kv_cache_dtype_str="auto", local_attn_builder=None, topk=1,
        use_sliding_window_kv_pool=False, num_splits=0, runner_ids=None,
        kv_layers=NS(layer=lambda i: caches[i]),
        get_paged_mha_kv_cache=lambda l: (
            caches[l.layer_id].k.unsqueeze(1), caches[l.layer_id].v.unsqueeze(1)),
        flash_attn_with_kvcache=lambda **kw: flash_attn_with_kvcache(
            **{k: v for k, v in kw.items() if k != "ver"}))
    for name in names:
        setattr(backend, name, MethodType(scope[name], backend))
    forward = NS(batch_size=bs, forward_mode=ForwardMode.TARGET_VERIFY if verify else ForwardMode.DRAFT_EXTEND_V2,
                 out_cache_loc=out_loc)
    values = dict(paged_table=table, paged_reqs=reqs, paged_lens=lens,
                  paged_prefix=prefix, paged_draft_table=draft_table,
                  paged_ctx_loc=ctx_loc, paged_ctx_pos=ctx_pos, paged_target=target,
                  paged_out_loc=out_loc, paged_fused=torch.tensor([int(worker._use_fused_kv_materialize)]))
    return dict(qkv={}, paged=backend, forward=forward), positions.reshape(-1), values, caches
