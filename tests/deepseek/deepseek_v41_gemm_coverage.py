#!/usr/bin/env python3
"""CPU package coverage for config-derived target GEMMs; no CUDA imports.

Fixture is the original 1bae0e10 config. Optional checkpoint/package overrides
also check deployment inputs. Arithmetic parity remains a GPU smoke gate.
"""
import ast
import copy
import hashlib
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def shapes(raw, tp):
    c = {**raw.get('text_config', {}), **{k: v for k, v in raw.items() if k != 'text_config'}}
    h, d, q = c['hidden_size'], c['head_dim'], c['q_lora_rank']
    heads, groups, o = c['num_attention_heads'], c['o_groups'], c['o_lora_rank']
    inter, hc = c['moe_intermediate_size'], c['hc_mult']
    shared = inter * c['n_shared_experts']
    assert heads % tp == groups % tp == inter % tp == 0
    return {
        'wqkv_a': ('fp8', q+d, h),
        'wq_b': ('fp8', heads*d//tp, q),
        'wo_a_per_group': ('aten', o, heads*d//groups),
        'wo_b': ('fp8', h, groups*o//tp),
        'indexer.wq_b': ('fp8', c['index_n_heads']*c['index_head_dim'], q),
        'indexer.wk': ('small_gemm_bf16', c['index_head_dim'], d),
        'indexer.weights_proj': ('small_gemm_bf16', c['index_n_heads'], h),
        'compressor.wkv/wgate': ('aten', d, h),
        'router': ('tiny_router_gemm', c['n_routed_experts'], h),
        'shared.gate_up': ('fp8', 2*shared//tp, h),
        'shared.down': ('fp8', h, shared//tp),
        'experts.gate_up': ('marlin', 2*inter//tp, h),
        'experts.down': ('marlin', h, inter//tp),
        'engram.wkv': ('fp8', h*(hc+1), (c['engram_max_ngram_size']-1)*c['engram_n_heads']*c['engram_head_dim']),
        'hc_fn': ('triton', (hc+2)*hc, hc*h),
        'lm_head': ('aten', ((c['vocab_size']+63)//64*64+tp-1)//tp, h),
    }


def matching_records(manifest, family, n, k):
    return [r for r in manifest['kernels'] if
            r.get('selectors', {}).get('n') == str(n) and
            r.get('selectors', {}).get('k') == str(k) and
            (r.get('selectors', {}).get('operation_family') == family or
             r.get('selectors', {}).get('operation_family') == 'tiny_gemm' and
             r.get('selectors', {}).get('out_dtype') ==
             ('BFloat16' if family == 'small_gemm_bf16' else 'Float'))]


def coverage(manifest, inventory, specs):
    operations = {r['semantic_operation'] for r in manifest['kernels']}
    for name, (family, n, k) in inventory.items():
        assert n > 0 and k > 0, name
        if family in ('small_gemm_bf16', 'tiny_router_gemm'):
            matching = matching_records(manifest, family, n, k)
            assert len(matching) == 1, f'{name}: missing/ambiguous {family} N={n} K={k}'
            record = matching[0]
            spec = next(s for s in specs if s['id'] == record['semantic_operation'])
            assert 'deepseek_v41_tp8' in spec['packages'], name
            assert all(record['selectors'][key] == value for key, value in spec['selectors'].items()), name
            selectors = record['selectors']
            if selectors['operation_family'] == 'tiny_gemm':
                if family == 'small_gemm_bf16':
                    assert int(selectors['consumer_max_m']) == 32
                assert json.loads(selectors['simt_schedules']) or json.loads(selectors['mma_schedules'])
            else:
                assert int(selectors['max_m']) == (32 if family == 'small_gemm_bf16' else 16)
        elif family == 'fp8':
            # Fp8LinearMethod block-32 eligibility: no fixed-N/K binary;
            # DeepGEMM derives its runtime instantiation from each call.
            assert n % 8 == k % 32 == 0, name
            assert manifest['triton_runtime_compile'] is True
            assert 'sgl_kernel_jit_per_token_group_quant_8bit_v2_bf16_t_fp8_e4m3_t_true' in operations
        elif family == 'marlin':
            assert n % 64 == k % 16 == 0, name
            assert 'sgl_kernel_jit_moe_wna16_marlin_bf16_t_false_false_true_false_true' in operations
            assert 'sgl_kernel_jit_moe_wna16_marlin_bf16_t_false_false_true_true_true' in operations
        elif family == 'triton':
            assert manifest['triton_runtime_compile'] is True
        else:
            assert family == 'aten'  # General ATen GEMM; no package shape.


def main():
    checkpoint = os.environ.get('QVAC_GRID_TEST_DEEPSEEK_V41_CHECKPOINT')
    config = Path(checkpoint)/'config.json' if checkpoint else Path(__file__).parent/'fixtures/deepseek_v41_flash_config.json'
    package = Path(os.environ.get('QVAC_GRID_TEST_DEEPSEEK_V41_PACKAGE', ROOT/'kernels/packages/sm90/deepseek_v41_tp8'))
    if not config.is_file() or not (package/'manifest.json').is_file():
        print('QVAC_GRID_TEST_SKIPPED: config or package unavailable')
        return 77
    inventory = shapes(json.loads(config.read_text()), 8)
    manifest = json.loads((package/'manifest.json').read_text())
    spec_dir = Path(os.environ.get('QVAC_GRID_KERNEL_SPECS_DIR', ROOT/'kernels/specs'))
    specs = json.loads((spec_dir/'tvm_ffi_modules.json').read_text())['modules']
    coverage(manifest, inventory, specs)
    upstream = os.environ.get('QVAC_GRID_TEST_UPSTREAM_SOURCE')
    if upstream:
        # Execute the pinned predicates without importing torch or initializing CUDA.
        family, n, k = inventory['indexer.wk']
        target = matching_records(manifest, family, n, k)[0]['selectors']['operation_family'] == 'tiny_gemm'
        relative = ('python/sglang/srt/layers/attention/dsv4/dsv41_sparse.py' if target else
                    'python/sglang/kernels/ops/gemm/small_gemm_bf16.py')
        source = Path(upstream, relative).read_text() if target else subprocess.check_output([
            'git', '-C', upstream, '-c', 'gc.auto=0', 'show',
            manifest['upstream_sglang_commit'] + ':' + relative], text=True)
        print('projection policy source SHA256', hashlib.sha256(source.encode()).hexdigest())
        if target:
            # Execute SGLang's CPU-safe policy source with explicit device
            # facts.
            from types import SimpleNamespace
            nodes = [node for node in ast.parse(source).body if
                     isinstance(node, ast.FunctionDef) and node.name == '_tiny_gemm_max_m' or
                     isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and
                     t.id == '_TINY_GEMM_SHAPES' for t in node.targets)]
            cuda = SimpleNamespace(is_available=lambda: True, get_device_capability=lambda: (9, 0))
            namespace = {'torch': SimpleNamespace(cuda=cuda, version=SimpleNamespace(hip=None))}
            exec(compile(ast.Module(body=nodes, type_ignores=[]), 'upstream-policy', 'exec'), namespace)
            for projection in ('indexer.wk', 'indexer.weights_proj'):
                _, n, k = inventory[projection]
                record = matching_records(manifest, 'small_gemm_bf16', n, k)[0]
                assert namespace['_tiny_gemm_max_m'](n, k) == int(record['selectors']['consumer_max_m'])
            assert namespace['_tiny_gemm_max_m'](17, 512) == -1
            namespace['torch'].version.hip = 'unsupported'
            assert namespace['_tiny_gemm_max_m'](128, 512) == -1
        else:
            check_legacy_policy(source, manifest, inventory)
    # Reject every omission of a shape/dtype policy, on both pin profiles.
    for family, n, k in inventory.values():
        if family not in ('small_gemm_bf16', 'tiny_router_gemm'):
            continue
        broken = copy.deepcopy(manifest)
        omitted = {r['semantic_operation'] for r in matching_records(manifest, family, n, k)}
        broken['kernels'] = [r for r in broken['kernels'] if r['semantic_operation'] not in omitted]
        try:
            coverage(broken, inventory, specs)
        except AssertionError:
            pass
        else:
            raise AssertionError(f'omitted {family} {n}x{k} was accepted')
    print(json.dumps({'tp': 8, 'gemms_N_K': inventory, 'coverage': 'passed', 'omission_rejections': 3}, indent=2))
    return 0


def check_legacy_policy(source, manifest, inventory):
    names = {'can_use_n128k512_gemm', 'can_use_n32k5120_gemm'}
    nodes = [node for node in ast.parse(source).body if
             isinstance(node, ast.FunctionDef) and node.name in names or
             isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name)
             and node.target.id == 'MAX_M']
    namespace = {'_arch_supported': lambda: True}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), 'upstream-policy', 'exec'), namespace)
    for projection, predicate in [('indexer.wk', 'can_use_n128k512_gemm'),
                                  ('indexer.weights_proj', 'can_use_n32k5120_gemm')]:
        _, n, k = inventory[projection]
        record = next(r for r in manifest['kernels'] if
                      r.get('selectors', {}).get('operation_family') == 'small_gemm_bf16'
                      and r['selectors']['n'] == str(n) and r['selectors']['k'] == str(k))
        for rows in (0, 1, 16, 31, 32, 33, 120, 1024):
            assert namespace[predicate](n, k, rows) == (1 <= rows <= int(record['selectors']['max_m']))


if __name__ == '__main__':
    raise SystemExit(main())
