"""SGLang's unmodified graph startup with runner/platform services substituted."""
import ast
from contextlib import nullcontext, contextmanager
import hashlib
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace as NS
from typing import Any


class TestPlatform:
    def __init__(self, out_of_tree, capture):
        self.out_of_tree = out_of_tree
        self.capabilities = NS(graph_capture=capture)

    def is_out_of_tree(self):
        return self.out_of_tree


def main():
    source = os.environ.get('QVAC_GRID_TEST_UPSTREAM_SOURCE')
    path = Path(source or '') / 'python/sglang/srt/speculative/dflash_worker_v2.py'
    if not source or not path.is_file():
        print('QVAC_GRID_TEST_SKIPPED: QVAC_GRID_TEST_UPSTREAM_SOURCE required')
        return 77
    raw = path.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == '287f8ad21272e22d219b75e51472c98a571bb79029a663ee8a47e3680e02dc10'
    cls = next(n for n in ast.parse(raw).body if isinstance(n, ast.ClassDef) and n.name == 'DFlashWorkerV2')
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'init_cuda_graphs')
    cases, expected = [], []
    for flags in itertools.product([False, True], repeat=5):
        for rank, memory in itertools.product([0, 1], [0., .125, .995, 1.-2**-30, 1., 1.+2**-30, 8.]):
            capture, out_of_tree, graph_capture, dp, cuda = flags
            case = dict(capture=capture, out_of_tree=out_of_tree, graph_capture=graph_capture,
                        dp=dp, cuda=cuda, rank=rank, memory=memory)
            result = dict(probes=0, warnings=[])
            def available(*args, **kwargs):
                result['probes'] += 1
                return memory
            def init(**kwargs):
                result['capture'] = kwargs['capture_decode_cuda_graph']
            scope = dict(draft_pp_context=nullcontext, draft_tp_context=lambda _: nullcontext(),
                         get_parallel=lambda: NS(attn_dp_enabled=dp, tp_group=object()),
                         get_exec=lambda: NS(graph=NS(cuda_graph_config=NS(decode=NS(backend=int(capture))))),
                         Backend=NS(DISABLED=0), current_platform=TestPlatform(out_of_tree, graph_capture),
                         is_cuda=lambda: cuda, _is_npu=False, SpecTpSyncSite=NS(DFLASH_MEM=12),
                         logger=NS(warning=lambda fmt, *args: result['warnings'].append(fmt % args)))
            exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), 'exec'), scope)
            worker = NS(draft_parallel_layout=None, _target_tp_rank=rank, device='cuda', gpu_id=0,
                        _tp_sync=NS(available_memory_gb=available),
                        _draft_worker=NS(init_cuda_graphs=init), _maybe_build_draft_sampler=lambda: None,
                        selector=None)
            scope['init_cuda_graphs'](worker)
            cases.append(case)
            expected.append(result)
            if cuda and not dp:
                cases.append(dict(case, dp=True, single_rank_draft=True))
                expected.append(result)
    # Execute the unmodified selector admission method and EnvBool classes.
    # Sampler allocation is a borrowed service here; GPU tests exercise it.
    env_path = Path(source) / 'python/sglang/srt/environ.py'
    env_raw = env_path.read_bytes()
    assert hashlib.sha256(env_raw).hexdigest() == '336d5a48b956e546c88cc59ae58572e722aa4cf0eefb01ffbc1b33058bceb042'
    env_classes = [n for n in ast.parse(env_raw).body
                   if isinstance(n, ast.ClassDef) and n.name in ('EnvField', 'EnvBool')]
    sampler_method = next(n for n in cls.body if isinstance(n, ast.FunctionDef)
                          and n.name == '_maybe_build_draft_sampler')
    settings = [None, 'true', 'TRUE', '1', 'yes', 'Y', 'false', 'FALSE', '0', 'no', 'n',
                '', ' true ', '2', 'invalid']
    for setting, block, head_present, dense, quant in itertools.product(
            settings, [-1, 0, 1, 2, 8], [False, True], [False, True], [False, True]):
        result = dict(reason='', warnings=[])
        env_scope = dict(Any=Any, contextmanager=contextmanager,
                         os=NS(getenv=lambda _: setting),
                         warnings=NS(warn=lambda text: result['warnings'].append(text)))
        exec(compile(ast.Module(body=env_classes, type_ignores=[]), str(env_path), 'exec'), env_scope)
        field = env_scope['EnvBool'](False)
        field.name = 'SGLANG_DFLASH_EAGER_DRAFT_SAMPLER'
        head = NS(weight=object(), quant_method=object()) if head_present else None
        built = []
        def log(fmt, *args):
            if 'reason=' in fmt:
                result['reason'] = args[0]
        def make_sampler(**kwargs):
            built.append(kwargs)
            return object()
        scope = dict(envs=NS(SGLANG_DFLASH_EAGER_DRAFT_SAMPLER=field),
                     unwrap_lora_layer=lambda x: x, is_dense_head_weight=lambda _: dense,
                     should_apply_lm_head_quant_method=lambda *args: quant,
                     logger=NS(info=log), _SelectorDraftSampler=make_sampler,
                     get_exec=lambda: NS(graph=NS(cuda_graph_config=NS(decode=NS(bs=[1, 8, 4])))))
        exec(compile(ast.Module(body=[sampler_method], type_ignores=[]), str(path), 'exec'), scope)
        worker = NS(_target_tp_rank=0, block_size=block,
                    _target_worker=NS(model_runner=NS(model=NS(lm_head=head))),
                    selector=object(), draft_model=NS(), device='cuda', _selector_sampling_enabled=True)
        sampler = scope['_maybe_build_draft_sampler'](worker)
        assert bool(built) == (sampler is not None) == (result['reason'] == '')
        if built:
            assert built[0]['max_bs'] == 8 and worker.draft_model.lm_head is head
        cases.append(dict(sampler=True, setting=setting, block=block,
                          head=head_present, supported=dense or quant))
        expected.append(result)
    proc = subprocess.run([sys.argv[1]], input=''.join(json.dumps(c)+'\n' for c in cases),
                          text=True, capture_output=True, check=True, timeout=60)
    actual = [json.loads(line) for line in proc.stdout.splitlines()]
    assert len(actual) == len(expected), proc
    for case, got, want in zip(cases, actual, expected):
        assert got == want, (case, got, want)
    print(f'{len(cases)} exact T graph and selector admission/warning cases')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
