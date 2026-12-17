"""AOT specialization closure of MoeFinalizeKernel (one route per warp)."""
def modules(config):
    result = []
    if not config:
        return result
    for top_k in range(1, config['max_top_k'] + 1):
        wrappers = []
        for dtype in ('fp32_t', 'bf16_t'):
            for vec in (8, 4, 2):
                for shared in ('false', 'true'):
                    for pdl in ('false', 'true'):
                        name = f'{dtype}_{vec}_{shared}_{pdl}'
                        wrappers.append([name, f'MoeFinalizeKernel<{dtype}, {top_k}, {vec}, {shared}, {pdl}>::run'])
        name = f'moe_finalize_k{top_k}'
        result.append(dict(id=name, output='libqvac_grid_jit_' + name,
            targets=config['targets'], packages=config['packages'],
            cuda_files=['moe/moe_finalize_fuse_shared.cuh'], wrappers=wrappers,
            extra_cuda_cflags=[], legacy_files=[], tp_independent=True,
            selectors=dict(operation_family='moe_finalize', top_k=str(top_k))))
    return result
