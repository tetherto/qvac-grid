"""Shape-declared AOT exports of the default CUDA warp router."""
def modules(shapes):
    result = []
    for shape in shapes:
        experts, k, scoring = shape['experts'], shape['routed_top_k'], shape['scoring']
        wrappers = []
        for dtype in ('fp32_t', 'bf16_t'):
            for bias in ('none', 'fp32_t', 'bf16_t'):
                if bias == 'none' and scoring != 'softmax':
                    continue
                for token_bias in ([False, True] if shape.get('token_bias') else [False]):
                    args = f'{experts}, {k}, 1, 1, moe::route_warp::Scoring::{scoring.upper()}, {dtype}, {"fp32_t" if bias == "none" else bias}, {str(bias != "none").lower()}, true, false, {str(token_bias).lower()}'
                    wrappers.append([dtype + '_' + bias + ('_token_bias' if token_bias else ''), f'moe::route_warp::RouteWarpKernel<{args}>::run'])
        name = f'route_warp_{experts}_{k}_{scoring}'
        result.append(dict(id=name, output='libqvac_grid_jit_' + name,
            targets=shape['targets'], packages=shape['packages'],
            cuda_files=['moe/route_warp.cuh'], wrappers=wrappers,
            extra_cuda_cflags=[], legacy_files=[], tp_independent=True,
            selectors=dict(operation_family='moe_route_warp', experts=str(experts),
                routed_top_k=str(k), scoring=scoring)))
    return result
