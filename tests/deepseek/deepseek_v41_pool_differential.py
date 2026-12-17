#!/usr/bin/env python3
"""CPU differential: execute SGLang's DSV4 sizing methods, stub runtime context only."""
import ast
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import types
from deepseek_v41_cpu_differential import source, execute


def main():
    root = os.environ.get('QVAC_GRID_TEST_UPSTREAM_SOURCE')
    if not root or not Path(root).is_dir():
        print('QVAC_GRID_TEST_SKIPPED: QVAC_GRID_TEST_UPSTREAM_SOURCE is missing')
        return 77
    dspark_only = '--dspark-only' in sys.argv[2:]
    text = source(root, 'srt/model_executor/pool_configurator.py')
    tree = ast.parse(text)
    methods = {'num_layers', '_resolve_swa_prefix_tails', '_resolve_swa_cap_tokens',
               '_get_paged_kv_bytes_per_token', '_get_bytes_per_swa_token',
               '_compressed_bytes_per_full_token', '_get_low_ratio_kv_padding_bytes', 'num_swa_layers',
               '_get_bytes_per_full_token', '_get_swa_fixed_bytes', '_get_swa_tokens',
               '_compute_dsv4_sizes', '_get_num_req_slots', '_get_c128_state_fixed_bytes',
               '_get_c2_state_fixed_bytes', '_resolve_max_running_requests_per_worker',
               '_fixed_swa_bytes', '_fixed_c4_state_bytes', 'calculate_pool_sizes',
               'calculate_pool_sizes_from_max_tokens'}
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'DSV4PoolConfigurator')
    cls.body = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in methods]
    base = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'MemoryPoolConfigurator')
    base.bases = []
    base.body = [n for n in base.body if isinstance(n, ast.FunctionDef) and n.name == 'validate_swa_pool_size']
    S = types.SimpleNamespace
    context = {}
    ceil_div = lambda x,y: (x+y-1)//y
    ceil_align = lambda x,y: ceil_div(x,y)*y
    ns = dict(Optional=object, ceil_div=ceil_div, ceil_align=ceil_align,
              get_spec=lambda: context['spec'], get_alloc_len_per_decode=lambda:context['spec'].speculative_num_draft_tokens,
              get_schedule=lambda: context['schedule'], get_memory=lambda: context['memory'],
              get_disagg=lambda: context['disagg'], get_exec=lambda: S(kernel=S(dsv4_attn_backend='flashmla')),
              envs=S(SGLANG_SWA_EVICTION_INTERVAL=S(get=lambda:context['eviction'])),
              _is_npu=False, _DSV4PoolSizes=lambda **kw:S(**kw), torch=S(float32=S(itemsize=4)),
              logger=S(info=lambda *a:None), _get_dsv4_compress_state_dtype_sizes=lambda:(4,4))
    execute([next(n for n in tree.body if getattr(n,'name',None)=='spec_decode_alloc_len_per_request')], ns)
    ring_source = ast.parse(source(root, 'srt/mem_cache/deepseek_v4_memory_pool.py'))
    execute([next(n for n in ring_source.body if getattr(n,'name',None)=='get_compress_state_ring_size')], ns)
    execute([base, cls, next(n for n in tree.body if getattr(n,'name',None)=='compute_swa_request_cap')], ns)
    module = types.ModuleType('sglang.srt.mem_cache.deepseek_v4_memory_pool')
    module._num_dsv4_physical_kv_pages = lambda size,page,logical:ceil_div(size+logical,page)
    layout = S(page_bytes=lambda page:ceil_align(context['kv_bytes']*page,576))
    module.select_dsv4_kv_layout = lambda:(layout,None)
    module.resolve_compressed_kv_layout = lambda layout,ratio,option:layout
    sys.modules[module.__name__] = module
    proc = subprocess.Popen([sys.argv[1]], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    def native(case):
        proc.stdin.write(json.dumps(case)+'\n'); proc.stdin.flush()
        return json.loads(proc.stdout.readline())
    rng = random.Random(41)
    cases = errors = 0
    for i in range(48 if dspark_only else 481):
        layers = rng.choice([4,12,40])
        sources = sorted(rng.sample(range(layers), min(layers, rng.choice([2,4]))))
        ratios = [rng.choice([0,1,2]) for _ in range(layers)]
        for s in sources: ratios[s] = rng.choice([1,2])
        c = dict(ratios=ratios,sources=sources,page=rng.choice([128,256,512]),index_page=rng.choice([64,128]),
                 head=rng.choice([256,512]),rope=64,index=rng.choice([64,128]),context=131072,
                 window=rng.choice([128,256,512]),eviction=rng.choice([0,1,32,128,256]),dp=rng.choice([1,2,4]),requests=rng.choice([None,1,8,64,256]),
                 chunk=rng.choice([None,-1,1024,8192]),tails=rng.choice([None,0,8,32]),
                 ratio=rng.choice([None,None,None,0.05,0.1,0.5]),no_radix=bool(i%2),no_overlap=bool(i%3),
                 decode=bool(i%5==0),extra=rng.choice([0,4]),available=rng.choice([1<<20,1<<30,20<<30,40<<30]),
                 limit=rng.choice([None,None,8192,16384]))
        if i == 480:
            # Checkpoint includes three draft entries; the target stage is 40.
            # First TP8 smoke: target-only checkpoint geometry, fraction 0.75
            # on a synthetic 80 GiB pre-load / 40 GiB post-load profile.
            layers = 40
            sources = [2, 8, 14, 20]
            ratios = [0]*2 + [2]*18 + [1]*20
            c.update(ratios=ratios+[0,0,0], target_layers=layers, sources=sources, page=256, index_page=64,
                     head=512, rope=64, index=128, context=4096, window=128,
                     eviction=128, dp=1, requests=16, chunk=2048, tails=None,
                     ratio=None, no_radix=True, no_overlap=False, decode=False,
                     extra=0, available=int((40<<30)-(80<<30)*(1-0.75)), limit=16384)
        c['draft'] = [2,6,10][i%3] if dspark_only else 0
        ring = ns['get_compress_state_ring_size'](2,c['draft'])
        context['spec']=S(speculative_num_draft_tokens=c['draft'] or None, speculative_algorithm='DSPARK' if dspark_only else None, speculative_num_steps=1, speculative_eagle_topk=1)
        context.update(eviction=c['eviction'],schedule=S(max_running_requests=c['requests'], chunked_prefill_size=c['chunk'],
                                  swa_prefix_tails=c['tails'], disable_overlap_schedule=c['no_overlap']),
                       memory=S(disable_radix_cache=c['no_radix']),
                       disagg=S(disaggregation_mode='decode' if c['decode'] else 'null',disaggregation_decode_extra_slots=c['extra']),
                       kv_bytes=c['head']+c['rope']+8)
        module.DSV41_INDEX_PAGE_SIZE = c['index_page']
        obj = object.__new__(ns['DSV4PoolConfigurator'])
        # Recorded deviation: __init__ prices the low-ratio index K pools as FP4
        # (index/2 + index/32); native keeps its FP8 index cache, FP8 keys and
        # one fp32 scale per token (index + 4).
        obj.__dict__.update(_unified=False, _unified_fp8=False, _dspark_draft_on_bf16=False, encoder_replay=False, request_window_bytes=0, paged_draft_layers=0,
            operator_swa_ratio=c['ratio'], swa_ratio=c['ratio'] if c['ratio'] is not None else 0.1,
            requested_max_running_requests_per_worker=max(1,c['requests']//c['dp']) if c['requests'] is not None else None,
            attn_dp_size=c['dp'], sliding_window_size=c['window'], page_size=c['page'],
            disaggregation_mode=context['disagg'].disaggregation_mode, disaggregation_decode_extra_slots=c['extra'],
            stage_owner_layers={r:[s for s in sources if ratios[s]==r] for r in (1,2)},
            num_layers_total=layers, attn_head_dim=c['head'], indexer_head_dim=c['index'],
            ring_sizes={2:ring}, low_ratio_index_bytes=c['index']+4, context_len=c['context'], c4_shrink_factor=1)
        obj._to_config = lambda sizes:sizes
        obj.swa_prefix_tails = obj._resolve_swa_prefix_tails()
        obj.swa_cap_tokens = obj._resolve_swa_cap_tokens()
        obj.bytes_per_swa_token = obj._get_bytes_per_swa_token()
        obj.bytes_per_full_token = obj._get_bytes_per_full_token()
        if dspark_only:
            # __init__'s draft-worker reservation, (target + 1) / target.
            inflation = (layers + 1) / layers
            obj.bytes_per_full_token *= inflation
            obj.bytes_per_swa_token *= inflation
        actual = native(c)
        try:
            expected = obj.calculate_pool_sizes(c['available'], c['page'])
            assert expected.full_max_total_num_tokens > 0
            if c['limit'] is not None:
                expected = obj.calculate_pool_sizes_from_max_tokens(min(c['limit'],expected.full_max_total_num_tokens),c['page'])
        except (ValueError,RuntimeError,AssertionError):
            assert 'error' in actual, (c,actual)
            errors += 1
            continue
        requests = obj._resolve_max_running_requests_per_worker(c['available'])
        rows = ceil_align((requests+1+(c['extra'] if c['decode'] else 0))*ring+ring+1,2) if obj.num_layers(2) else 0
        wanted = dict(full=expected.full_max_total_num_tokens,swa=expected.swa_max_total_num_tokens,
                      requests=requests,rows=rows,cap=obj.swa_cap_tokens is not None,
                      full_bytes=obj.bytes_per_full_token,swa_bytes=obj.bytes_per_swa_token,
                      fixed=obj._get_c2_state_fixed_bytes(requests)+obj._get_swa_fixed_bytes(),
                      padding=obj._get_low_ratio_kv_padding_bytes(expected.full_max_total_num_tokens))
        assert actual == wanted, (c,actual,wanted)
        cases += 1
    proc.stdin.close(); assert proc.wait()==0
    print(json.dumps(dict(matching_sizes=cases,matching_rejections=errors,total=cases+errors)))
    return 0

if __name__=='__main__':
    sys.exit(main())
