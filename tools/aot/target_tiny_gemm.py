"""AOT closure of tiny_gemm's runtime schedule choices.

Shapes and tuned exceptions are profile data. Every legal schedule is built;
the serving resolver must choose with the device's actual SM/cluster
occupancy. No build-machine hardware enters these packages.
"""
import json


def modules(shapes):
    result = []
    if shapes:
        result.append(dict(id='tiny_gemm_schedule_probe', output='libqvac_grid_jit_tiny_gemm_schedule_probe',
            targets=sorted({t for s in shapes for t in s['targets']}),
            packages=sorted({p for s in shapes for p in s['packages']}),
            cuda_files=['occupancy/cluster_probe.cuh'],
            wrappers=[['get_max_active_clusters', 'get_max_active_clusters']],
            extra_cuda_cflags=[], legacy_files=[], tp_independent=True))
    for shape in shapes:
        n, k = shape['n'], shape['k']
        out = shape['out_dtype']
        lanes = k // 16
        if k % 16 or not lanes or lanes > 1024:
            raise ValueError(f'unsupported tiny GEMM SIMT shape {n}x{k}')
        if 'simt_schedule' in shape:
            simt = [shape['simt_schedule']]
        elif lanes <= 32:
            simt = [[d, 16, 1] for d in range(1, min(n, 1024 // lanes) + 1)
                    if n % d == 0 and d * lanes % 32 == 0]
        elif lanes % 32 == 0:
            simt = [[d, 16, d] for d in range(1, min(n, lanes // 16) + 1) if n % d == 0]
        else:
            simt = []
        mma = []
        if n % 16 == 0 and k % 64 == 0 and shape.get('mma_min_m') != 1 << 30:
            chunks = k // 64
            for cluster in range(1, min(8, chunks) + 1):
                # Within a cluster and occupancy class, all other score terms
                # are equal on every device. Retain its best warp count.
                by_occupancy = {}
                for warps in range(1, (16 if cluster <= 2 else 8) + 1):
                    splits = warps * cluster
                    if splits > chunks:
                        continue
                    max_chunks = (chunks + splits - 1) // splits
                    occupancy = 2 if 16 * k // cluster * 2 <= 32768 and warps <= 8 else 1
                    score = (-abs(max_chunks - 2), chunks % splits == 0, -warps)
                    if occupancy not in by_occupancy or score > by_occupancy[occupancy][0]:
                        by_occupancy[occupancy] = (score, [warps, cluster, 8 if max_chunks * 64 <= 128 else 4])
                mma.extend(value[1] for value in by_occupancy.values())
        if not simt and not mma:
            raise ValueError(f'no tiny GEMM schedule for {n}x{k}')
        wrappers = []
        for schedule in simt:
            args = ', '.join(map(str, schedule))
            wrappers.append(['simt_' + '_'.join(map(str, schedule)),
                f'TinySIMTKernel<{n}, {k}, bf16_t, {out}, {args}, true>::run'])
        for schedule in mma:
            args = ', '.join(map(str, schedule))
            wrappers.append(['mma_' + '_'.join(map(str, schedule)),
                f'TinyMMAKernel<{n}, {k}, {out}, {args}, true>::run'])
        # "variant" names a second entry of a shape, for targets that differ.
        name = f'tiny_gemm_{n}_{k}_{out}' + (f"_{shape['variant']}" if 'variant' in shape else '')
        selectors = dict(operation_family='tiny_gemm', n=str(n), k=str(k),
            weight_dtype='BFloat16', out_dtype='Float' if out == 'fp32_t' else 'BFloat16',
            simt_schedules=json.dumps(simt), mma_schedules=json.dumps(mma))
        if 'consumer_max_m' in shape:
            selectors['consumer_max_m'] = str(shape['consumer_max_m'])
        if 'mma_min_m' in shape:
            selectors['mma_min_m'] = str(shape['mma_min_m'])
        result.append(dict(id=name, output='libqvac_grid_jit_' + name,
            targets=shape['targets'], packages=shape['packages'],
            cuda_files=['gemm/tiny_gemm/simt.cuh'] + (['gemm/tiny_gemm/mma.cuh'] if mma else []),
            wrappers=wrappers, extra_cuda_cflags=['-O3'], legacy_files=[],
            tp_independent=True, selectors=selectors))
    return result
