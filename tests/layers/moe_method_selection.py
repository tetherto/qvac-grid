#!/usr/bin/env python3
"""Execute pinned quant factories/resolvers unchanged, without importing CUDA."""
import ast
from enum import Enum
import json
import logging
import os
from pathlib import Path
import re
import subprocess
import sys
from types import MappingProxyType, ModuleType, SimpleNamespace as NS
sys.path.append(str(Path(__file__).resolve().parents[2] / "tools"))
from sglang_commit import SGLANG_COMMIT  # noqa: E402

PIN = SGLANG_COMMIT


def main():
    source = os.environ.get('QVAC_GRID_TEST_UPSTREAM_SOURCE')
    if not source or not Path(source).is_dir():
        print('QVAC_GRID_TEST_SKIPPED: set QVAC_GRID_TEST_UPSTREAM_SOURCE')
        return
    def text(path):
        return subprocess.check_output(['git', '-C', source, 'show', f'{PIN}:python/sglang/{path}'], text=True)
    def extract(path, name, scope, cls=None):
        tree = ast.parse(text(path))
        nodes = tree.body if cls is None else next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls).body
        node = next(n for n in nodes if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name == name)
        node.decorator_list = []
        module = ast.Module(body=[ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0), node], type_ignores=[])
        exec(compile(ast.fix_missing_locations(module), path, 'exec'), scope)
        return scope[name]
    def constants(path, scope, *names):
        # Module-level constants an extracted function reads, from the same pinned file.
        nodes = [n for n in ast.parse(text(path)).body if isinstance(n, ast.Assign)
                 and any(isinstance(t, ast.Name) and t.id in names for t in n.targets)]
        assert {t.id for n in nodes for t in n.targets} == set(names), names
        exec(compile(ast.Module(body=nodes, type_ignores=[]), path, 'exec'), scope)
    def stub(module, **attrs):
        parts = module.split('.')
        for i in range(1, len(parts)+1):
            key = '.'.join(parts[:i])
            if key not in sys.modules:
                sys.modules[key] = ModuleType(key)
        sys.modules[module].__dict__.update(attrs)
    class Layer:
        use_triton_kernels = True
        use_flashinfer_trtllm_moe = False
    class Linear: pass
    class Radix: pass
    class Runner:
        def __init__(self, name): self.name = name
        def __getattr__(self, attr):
            if attr.startswith('is_'): return lambda: self.name == attr[3:]
            raise AttributeError(attr)
    def method(name): return type(name, (), {'__init__': lambda self, *a, **k: None})
    stub('sglang.srt.layers.linear', LinearBase=Linear)
    stub('sglang.srt.layers.moe.fused_moe_triton', FusedMoE=Layer)
    stub('sglang.srt.layers.radix_attention', RadixAttention=Radix)
    stub('sglang.srt.layers.vocab_parallel_embedding', ParallelLMHead=Linear)
    names = ['Fp8MoEMethod', 'UnquantizedFusedMoEMethod', 'UnquantizedLinearMethod',
             'ModelOptFp4LinearMethod', 'ModelOptNvFp4A16LinearMethod']
    scope = {n: method(n) for n in names}
    for module, name in [('mxfp4_marlin_moe','Mxfp4MarlinMoEMethod'),
                          ('mxfp4_humming_moe','Mxfp4HummingMoEMethod'),
                          ('mxfp4_flashinfer_cutlass_moe','Mxfp4FlashinferCutlassMoEMethod'),
                          ('mxfp4_flashinfer_trtllm_moe','Mxfp4FlashinferTrtllmMoEMethod')]:
        stub('sglang.srt.layers.quantization.'+module, **{name: method(name)})
    scope.update(is_npu=lambda: False, is_npu_arch35=lambda: False, is_cuda=lambda: True,
        is_layer_skipped=lambda p, ignored, **k: p in ignored,
        logger=logging.getLogger('reference'), resolving_view=lambda v: v,
        model_config_of=lambda v: v.model_config,
        envs=NS(SGLANG_DSV4_FP4_DEQUANT=NS(get=lambda: False)), Enum=Enum)
    fp8 = extract('srt/layers/quantization/fp8.py', 'get_quant_method', scope, 'Fp8Config')
    base = extract('srt/layers/quantization/modelopt_quant.py', '_get_quant_method', scope, 'ModelOptQuantConfig')
    fp4 = extract('srt/layers/quantization/modelopt_quant.py', 'get_quant_method', scope, 'ModelOptFp4Config')
    init = extract('srt/layers/quantization/modelopt_quant.py', '__init__', scope, 'ModelOptNvFp4FusedMoEMethod')
    scope['ModelOptNvFp4FusedMoEMethod'] = type('ModelOptNvFp4FusedMoEMethod', (), {'__init__': init})
    constants('srt/arg_groups/model_overrides/deepseek_v4.py', scope,
              'DSV4_PAGE_SIZE', 'DSV4_DEFAULT_SWA_FULL_TOKENS_RATIO')
    override = extract('srt/arg_groups/model_overrides/deepseek_v4.py', '_deepseek_v4_overrides', scope)
    extract('srt/layers/quantization/fp4_utils.py', 'Fp4GemmRunnerBackend', scope)
    linear = extract('srt/layers/quantization/fp4_utils.py', 'initialize_fp4_gemm_config', scope)
    scope.update(re=re, MappingProxyType=MappingProxyType,
                 _FALLBACK_FUSED_SHARDS={'qkv_proj': ['q_proj', 'k_proj', 'v_proj'],
                                         'gate_up_proj': ['gate_proj', 'up_proj']})
    extract('srt/layers/quantization/utils.py', '_module_path_match', scope)
    extract('srt/layers/quantization/utils.py', 'is_layer_skipped', scope)
    if 'def _compile_exclusion_pattern(' in text('srt/layers/quantization/modelopt_quant.py'):
        extract('srt/layers/quantization/modelopt_quant.py', '_compile_exclusion_pattern', scope)
    excluded_method = extract('srt/layers/quantization/modelopt_quant.py', 'is_layer_excluded', scope, 'ModelOptQuantConfig')
    rows, wanted = [], []
    for cap in (80, 90, 100, 103, 120, 121):
        scope['get_device_capability'] = lambda: (cap//10, cap%10)
        scope['get_platform'] = lambda: NS(is_sm90=cap//10==9, is_sm100=cap//10==10,
            is_sm120=cap//10==12, is_blackwell=cap>=100, is_hip=False)
        for backend in ('auto','triton','marlin','flashinfer_mxfp4','flashinfer_cutlass','flashinfer_trtllm','humming'):
            for quant, fp4_experts, excluded in [('fp8',False,False), ('fp8',True,False),
                    ('fp8',True,True), ('modelopt_fp4',False,False), ('modelopt_fp4',False,True)]:
                prefix = 'model.layers.0.mlp.experts'
                config = dict(quant_method='fp8', activation_scheme='dynamic', weight_block_size=[128,128], ignored_layers=[prefix] if excluded else []) if quant=='fp8' else dict(quant_algo='NVFP4',group_size=16,exclude_modules=[prefix] if excluded else [])
                cfg = NS(device='cuda', moe_runner_backend=backend, moe_a2a_backend='none', swa_full_tokens_ratio=None,
                    fp8_gemm_runner_backend='auto', model_config=NS(nvfp4_moe_meta=None, is_fp4_experts=fp4_experts))
                resolved = override(cfg, NS(architectures=['DeepseekV4ForCausalLM'])).get('moe_runner_backend',backend) if fp4_experts else backend
                scope['get_moe_runner_backend'] = lambda: Runner(resolved)
                scope['get_moe_a2a_backend'] = lambda: Runner('none')
                q = NS(ignored_layers=[prefix] if excluded else [], packed_modules_mapping={},use_mxfp8=False,
                    is_fp4_experts=fp4_experts,dequant_fp4_to_fp8=False,is_checkpoint_fp8_serialized=True,
                    is_checkpoint_nvfp4_serialized=True,is_w4a16=False,kv_cache_quant_algo=None,
                    is_layer_excluded=lambda p: excluded)
                q._get_quant_method = lambda *a, **k: base(q,*a,**k)
                try:
                    result = (fp8 if quant=='fp8' else fp4)(q,Layer(),prefix)
                    want = type(result).__name__ if result is not None else 'UnquantizedFusedMoEMethod'
                except (ValueError, AssertionError):
                    want = 'error'
                # Grid's own NVFP4 W4A16 experts: the reference has no Humming NVFP4 path.
                if quant == 'modelopt_fp4' and backend == 'humming' and not excluded:
                    want = 'Mxfp4HummingMoEMethod'
                rows.append(dict(kind='moe',capability=cap,backend=backend,quantization=quant,config=config,fp4_experts=fp4_experts,prefix=prefix))
                wanted.append(want)
        for backend in ('auto','marlin','flashinfer_cutlass','flashinfer_cutedsl','flashinfer_cudnn','flashinfer_trtllm'):
            scope['get_exec'] = lambda: NS(kernel=NS(fp4_gemm_runner_backend=backend))
            linear()
            rows.append(dict(kind='linear',backend=backend,capability=cap))
            wanted.append(scope['FP4_GEMM_RUNNER_BACKEND'].value)
    # Optional served-checkpoint matrix, using their actual exclusion metadata.
    # CPU-only; no checkpoint tensor or GPU module is opened.
    checkpoint_rows = 0
    for checkpoint in json.loads(os.environ.get('QVAC_GRID_TEST_MOE_CHECKPOINTS', '[]')):
        hf = json.loads((Path(checkpoint)/'config.json').read_text())
        text_config = hf.get('text_config', hf)
        config = hf.get('quantization_config', text_config.get('quantization_config'))
        if not config:  # Dense unquantized checkpoints have no MoE factory.
            continue
        quant = 'fp8' if config['quant_method'] == 'fp8' else 'modelopt_fp4'
        fp4_experts = text_config.get('expert_dtype', hf.get('expert_dtype')) == 'fp4'
        prefixes = ['model.decoder.mlp.experts'] + [
            f'{root}.layers.{i}.mlp.experts'
            for root in ('model', 'model.language_model')
            for i in range(text_config['num_hidden_layers'] + 1)]
        for backend in ('auto','triton','marlin','flashinfer_mxfp4','flashinfer_cutlass','flashinfer_trtllm','humming'):
            cap = 90
            scope['get_device_capability'] = lambda: (9, 0)
            scope['get_platform'] = lambda: NS(is_sm90=True, is_sm100=False,
                is_sm120=False, is_blackwell=False, is_hip=False)
            cfg = NS(device='cuda', moe_runner_backend=backend, moe_a2a_backend='none',
                swa_full_tokens_ratio=None, fp8_gemm_runner_backend='auto',
                model_config=NS(nvfp4_moe_meta=None, is_fp4_experts=fp4_experts))
            resolved = override(cfg, NS(architectures=['DeepseekV4ForCausalLM'])).get('moe_runner_backend', backend) if fp4_experts else backend
            scope['get_moe_runner_backend'] = lambda: Runner(resolved)
            for prefix in prefixes:
                ignored = config.get('ignored_layers', config.get('modules_to_not_convert', []))
                ignored = [v for name in ignored for v in (name.removeprefix('model.'), 'model.' + name.removeprefix('model.'))]
                q = NS(ignored_layers=ignored, packed_modules_mapping={}, use_mxfp8=False,
                    is_fp4_experts=fp4_experts, dequant_fp4_to_fp8=False,
                    is_checkpoint_fp8_serialized=True, is_checkpoint_nvfp4_serialized=True,
                    is_w4a16=False, kv_cache_quant_algo=None,
                    exclude_modules=config.get('ignore', config.get('modules_to_not_convert', config.get('exclude_modules', []))))
                q.is_layer_excluded = lambda p: excluded_method(q, p)
                q._get_quant_method = lambda *a, **k: base(q, *a, **k)
                try:
                    result = (fp8 if quant == 'fp8' else fp4)(q, Layer(), prefix)
                    want = type(result).__name__ if result is not None else 'UnquantizedFusedMoEMethod'
                except (ValueError, AssertionError):
                    want = 'error'
                if quant == 'modelopt_fp4' and backend == 'humming' and want != 'UnquantizedFusedMoEMethod':
                    want = 'Mxfp4HummingMoEMethod'
                rows.append(dict(kind='moe', capability=cap, backend=backend,
                    quantization=quant, config=config, fp4_experts=fp4_experts,
                    prefix=prefix, checkpoint=checkpoint))
                wanted.append(want)
                checkpoint_rows += 1
    actual = subprocess.check_output([sys.argv[1]],input=''.join(json.dumps(r)+'\n' for r in rows),text=True).splitlines()
    assert len(actual)==len(rows)
    for row, got, want in zip(rows, actual, wanted):
        assert (got.startswith('error:') if want=='error' else got==want or got.startswith('error:'+want+' is not ported')), ({k:v for k,v in row.items() if k != 'config'},got,want)
    root=Path(__file__).resolve().parents[2]
    policy=json.loads((root/'kernels/packages/sm120/qwen3_5/fp4_gemm_policy.json').read_text())
    supported={}
    assignment=next(n for n in ast.parse(text('kernels/kda_kernels/qwen3x_nvfp4_gemm.py')).body if isinstance(n,ast.Assign))
    exec(compile(ast.Module(body=[assignment],type_ignores=[]),'pinned shapes','exec'),supported)
    assert {(r['m'],r['k'],r['n']) for r in policy['entries']}==supported['_SUPPORTED_SHAPES']
    print(f'{len(rows)} pinned quantization selections ({checkpoint_rows} checkpoint rows); {len(policy["entries"])} package GEMM specializations pass')

if __name__ == '__main__':
    main()
