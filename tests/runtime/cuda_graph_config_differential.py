"""Resolved CUDA graph configuration vs SGLang, CPU only.

Runs parse_cuda_graph_config, the graph section of
memory_hook.handle_gpu_memory_settings, reserve_for_graph_mb and
get_batch_sizes_to_capture unchanged (extracted from the reference sources;
device-memory capacity is an input) and compares the decode max_bs/bs, the
prefill bs, the graph memory reserve and the captured decode sizes per
request pool with the native rank resolution, for every served gate profile
(explicit and default graph flags), V4.1 TP8 and the graph flags, on six
GPU-memory tiers.
"""
import __future__
import ast
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

from server_args_differential import reference_parser

GPU_MIB = (16 * 1024, 24 * 1024, 40 * 1024, 81559, 143771, 183359)
POOLS = (1, 3, 8, 48, 256, 600)
# Served models: (MLA attention, default prefill graph).
# DSV4/V4.1 prefill graphs are off by the breakable-compatibility rule.
TRAITS = {'qwen3_5': (False, True), 'qwen4_exp': (False, True),
          'deepseek_v4': (True, False), 'deepseek_v41': (True, False),
          'glm5_next': (True, True)}
GRAPH_FLAGS = {'--cuda-graph-bs-decode', '--cuda-graph-max-bs-decode'}


def functions(path, names):
    tree = ast.parse(path.read_text())
    return [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]


def without_graph_flags(argv):
    out, skip = [], False
    for arg in argv:
        if arg.startswith('--'):
            skip = arg in GRAPH_FLAGS
        if not skip:
            out.append(arg)
    return out


def main():
    parser, revision = reference_parser()
    if parser is None:
        return 0
    root = Path(os.environ['QVAC_GRID_TEST_UPSTREAM_SOURCE']) / 'python/sglang/srt'
    from sglang.srt.model_executor.cuda_graph_config import (
        Backend, CudaGraphConfig, Phase, default_cuda_graph_config, with_phase)
    from sglang.srt.configs.model_config import is_deepseek_dsa
    from sglang.srt.runtime_context import attn_tp_size_of
    # Served platform: default_prefill_backend() is breakable on CUDA; this
    # CPU-only test has no device, so declare the CUDA platform.
    import sglang.srt.utils
    sglang.srt.utils.is_cuda = lambda: True
    assert default_cuda_graph_config().prefill.backend == Backend.BREAKABLE

    def declare(args, owner, **values):
        vars(args).update(values)
    ns = dict(Any=object, copy=copy, logger=SimpleNamespace(info=print, warning=print),
              resolving_view=lambda a: a, resolved_view=lambda a: a,
              declare_resolution=declare, Backend=Backend, Phase=Phase,
              CudaGraphConfig=CudaGraphConfig,
              default_cuda_graph_config=default_cuda_graph_config,
              attn_dp_enabled_of=lambda a: False, _DEFAULT_PP_PREFILL_CUDA_GRAPH_MAX_TOKENS=8192,
              is_deepseek_dsa=is_deepseek_dsa)
    hook_path = root / 'arg_groups/cuda_graph_hook.py'
    memory_path = root / 'arg_groups/memory_hook.py'
    runner_path = root / 'model_executor/runner/base_cuda_graph_runner.py'
    body = functions(hook_path, {'parse_cuda_graph_config', 'generate_decode_cuda_graph_batch_sizes',
                                 'generate_prefill_cuda_graph_batch_sizes',
                                 'generate_cpu_graph_batch_sizes'})
    body += functions(memory_path, {'reserve_for_graph_mb'})
    body += functions(runner_path, {'get_batch_sizes_to_capture'})
    # The capture filter asks whether CP decode may keep TP rows; run the
    # reference predicate on each case's parsed parallel flags.
    body += functions(root / 'layers/cp/cp_decode_attn_tp.py', {'can_defer_cp_decode_attn_tp'})
    # The reference modules postpone annotation evaluation.
    lazy = __future__.annotations.compiler_flag
    exec(compile(ast.Module(body=body, type_ignores=[]), 'pinned', 'exec', lazy), ns)
    # handle_gpu_memory_settings from the config copy through the graph
    # materialization; the only skipped statements are the Qwen3-VL
    # large-Hopper expansion (model_type qwen3_vl/qwen3_vl_moe only; no served
    # model) and its import.
    hook = functions(memory_path, {'handle_gpu_memory_settings'})[0]
    start = next(i for i, n in enumerate(hook.body)
                 if ast.unparse(n).startswith('cuda_graph_config = copy.deepcopy'))
    stop = next(i for i, n in enumerate(hook.body)
                if ast.unparse(n).startswith('if cuda_graph_config != cfg.cuda_graph_config'))
    statements, skipped = [], []
    for node in hook.body[start:stop + 1]:
        text = ast.unparse(node)
        if 'expand_multimodal_decode_graph_to_running_limit' in text:
            skipped.append(text.split('\n')[0])
            continue
        statements.append(node)
    assert len(skipped) == 2, skipped
    memory = compile(ast.Module(body=statements, type_ignores=[]), str(memory_path), 'exec', lazy)

    def upstream(argv, gpu_mem, mla, prefill_graphs):
        cfg = parser.parse_args(['--model-path', 'dummy', *argv])
        ns['parse_cuda_graph_config'](cfg)
        if not prefill_graphs:
            cfg.cuda_graph_config = with_phase(cfg.cuda_graph_config, Phase.PREFILL,
                                               backend=Backend.DISABLED)
        ns.update(cfg=cfg, server_args=cfg, gpu_mem=gpu_mem,
                  use_mla_backend=lambda a: mla)
        exec(memory, ns)
        graph = cfg.cuda_graph_config
        prefill_on = graph.prefill.backend != Backend.DISABLED
        total = ns['reserve_for_graph_mb'](cfg)
        decode_cfg = copy.deepcopy(cfg)
        decode_cfg.cuda_graph_config = with_phase(graph, Phase.PREFILL, backend=Backend.DISABLED)
        decode_reserve = ns['reserve_for_graph_mb'](decode_cfg)
        capture = {}
        for pool in POOLS:
            runner = SimpleNamespace(req_to_token_pool=SimpleNamespace(size=pool), server_args=cfg)
            ns.update(get_exec=lambda: SimpleNamespace(
                          graph=SimpleNamespace(cuda_graph_config=graph, torch_compile_max_bs=0),
                          overlap=SimpleNamespace(enable_two_batch_overlap=False),
                          comm=SimpleNamespace(enable_quant_communications=cfg.enable_quant_communications)),
                      get_parallel=lambda: SimpleNamespace(
                          enable_cp_decode_attn_tp=cfg.enable_cp_decode_attn_tp,
                          enable_prefill_cp=cfg.enable_prefill_cp, attn_cp_size=cfg.attn_cp_size,
                          tp_size=cfg.tp_size, attn_tp_size=attn_tp_size_of(cfg),
                          attn_dp_size=cfg.attn_dp_size, enable_layernorm_sp=cfg.enable_layernorm_sp),
                      get_device=lambda: SimpleNamespace(device='cuda'),
                      get_lora=lambda: SimpleNamespace(enable_lora=bool(cfg.enable_lora)),
                      get_flags=lambda: SimpleNamespace(capture=SimpleNamespace(enable_torch_compile=False)),
                      DllmConfig=SimpleNamespace(from_server_args=lambda a: None),
                      get_cuda_graph_batch_size_alignment=lambda **k: 1,
                      ceil_align=lambda x, m: (x + m - 1) // m * m)
            capture[str(pool)] = ns['get_batch_sizes_to_capture'](runner)[0]
        return dict(max_bs=graph.decode.max_bs, bs=list(graph.decode.bs),
                    chunked_prefill_size=cfg.chunked_prefill_size,
                    prefill_bs=list(graph.prefill.bs) if prefill_on else [],
                    decode_reserve_mb=decode_reserve,
                    prefill_reserve_mb=total - decode_reserve, capture=capture)

    probe = sys.argv[1]

    def native(argv, gpu_mem, mla):
        out = subprocess.check_output(
            [probe, '--graph-resolution', str(gpu_mem), '1' if mla else '0',
             ','.join(map(str, POOLS)), '--model-path', 'dummy', '--artifacts', 'dummy', *argv],
            text=True)
        return json.loads(out)

    profiles = json.loads((Path(__file__).parents[2] / 'tools/refactor_gate/profiles.json').read_text())
    cases = []
    for name, profile in profiles.items():
        for tp in profile['tp']:
            for variant, strip in (('profile', False), ('default', True)):
                up = ['--tp-size', str(tp), *profile['common'], *profile['upstream']]
                nat = ['--tp-size', str(tp), *profile['common'], *profile['native']]
                if strip:
                    up, nat = without_graph_flags(up), without_graph_flags(nat)
                # Speculative profiles share their checkpoint's model traits.
                cases.append((f'{name}-tp{tp}-{variant}', profile['checkpoint'], up, nat))
    for extra in ([], ['--speculative-algorithm', 'DSPARK']):
        argv = ['--tp-size', '8', *extra]
        cases.append(('deepseek_v41-tp8' + ''.join(extra[1:2]).lower(), 'deepseek_v41', argv, argv))
    flag_cases = [
        ['--disable-cuda-graph'], ['--disable-decode-cuda-graph'], ['--disable-prefill-cuda-graph'],
        ['--disable-cuda-graph-padding'], ['--disable-cuda-graph-padding', '--cuda-graph-max-bs-decode', '20'],
        ['--cuda-graph-max-bs-decode', '600'], ['--cuda-graph-max-bs-prefill', '1000'],
        ['--cuda-graph-max-bs-prefill', '9000'], ['--max-running-requests', '3'],
        ['--max-running-requests', '1000'], ['--speculative-algorithm', 'EAGLE'],
        ['--speculative-algorithm', 'DSPARK', '--max-running-requests', '20'],
        ['--max-total-tokens', '2000'], ['--chunked-prefill-size', '-1'],
        ['--chunked-prefill-size', '16384'], ['--cuda-graph-bs-decode', '3', '9', '17'],
        ['--cuda-graph-bs-prefill', '16', '128', '2048'],
        ['--cuda-graph-max-bs-prefill', '128', '--cuda-graph-bs-prefill', '32', '512'],
        ['--cuda-graph-bs-prefill', '8', '16', '--cuda-graph-bs-prefill', '32', '64'],
    ]
    for model, tp in (('qwen3_5', 1), ('glm5_next', 4)):
        for flags in flag_cases:
            argv = ['--tp-size', str(tp), *flags]
            cases.append((f'{model}-tp{tp}' + ' '.join(flags), model, argv, argv))
    compared = 0
    for label, model, up_argv, native_argv in cases:
        mla, prefill_graphs = TRAITS[model]
        for gpu_mem in GPU_MIB:
            want = upstream(up_argv, gpu_mem, mla, prefill_graphs)
            got = native(native_argv, gpu_mem, mla)
            if not prefill_graphs:
                got['prefill_bs'], got['prefill_reserve_mb'] = [], 0.0
            for key in want:
                if want[key] != got[key]:
                    raise AssertionError((label, gpu_mem, key, got[key], want[key]))
            compared += 1
    print(json.dumps(dict(status='pass', cases=len(cases), tiers=len(GPU_MIB),
                          resolutions=compared, pools=list(POOLS), skipped_statements=skipped,
                          upstream=revision)))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
