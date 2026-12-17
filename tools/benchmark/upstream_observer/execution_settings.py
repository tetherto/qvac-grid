"""Read resolved runtime objects; never substitute requested flags for capacities."""


def snapshot(runner):
    args=runner.server_args
    pool=runner.req_to_token_pool
    backend=runner.attn_backend
    while hasattr(backend,'full_attn_backend'):backend=backend.full_attn_backend
    dtype=lambda value:str(value).removeprefix('torch.').replace('float8_e4m3fn','fp8_e4m3')
    return dict(context_length=int(runner.model_config.context_len),
        max_total_tokens=int(runner.max_total_num_tokens),
        max_running_requests=int(pool.size),
        max_mamba_cache_size=int(pool.mamba_pool.size),
        chunked_prefill_size=args.chunked_prefill_size,
        max_prefill_tokens=args.max_prefill_tokens,tp_size=args.tp_size,
        disable_radix_cache=args.disable_radix_cache,
        disable_custom_all_reduce=args.disable_custom_all_reduce,
        page_size=getattr(backend,'page_size',getattr(runner.token_to_kv_pool,'page_size',None)),attention_backend=args.attention_backend,
        kv_cache_dtype=dtype(runner.kv_cache_dtype),
        mamba_ssm_dtype=dtype(pool.mamba_pool.mamba_cache.temporal.dtype),
        decode_graph_buckets=list(getattr(runner.decode_cuda_graph_runner,'capture_bs',[])),
        prefill_graph_buckets=list(getattr(runner.prefill_cuda_graph_runner,'capture_num_tokens',[])))
