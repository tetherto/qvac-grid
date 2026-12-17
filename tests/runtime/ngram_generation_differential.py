"""Unchanged upstream NGRAM forward lifecycle with recording target/pool hooks."""
import ast
import copy
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace as NS
from unittest.mock import patch


def main():
    keys = ('QVAC_GRID_TEST_UPSTREAM_SOURCE', 'QVAC_GRID_TEST_UPSTREAM_VENV',
            'QVAC_GRID_TEST_NGRAM_PACKAGE', 'TMPDIR')
    if any(not os.environ.get(key) for key in keys):
        print('SKIP: upstream source/venv, NGRAM package and workspace TMPDIR required')
        return 77
    if (not (Path(os.environ[keys[0]]) / 'python/sglang/srt/speculative/ngram_worker.py').is_file()
            or not (Path(os.environ[keys[2]]) / 'manifest.json').is_file()
            or not Path(os.environ['TMPDIR']).is_dir()
            or not shutil.which(str(Path(os.environ[keys[1]], 'bin/python')))):
        print('SKIP: one or more target oracle/package inputs are missing')
        return 77
    if Path(sys.prefix).resolve() != Path(os.environ[keys[1]]).resolve():
        return subprocess.call([str(Path(os.environ[keys[1]], 'bin/python')), __file__, *sys.argv[1:]])
    import numpy as np
    import torch
    from safetensors.torch import save_file
    from sglang.srt.speculative import eagle_utils as eu
    from sglang.srt.speculative.cpp_ngram.ngram_corpus import NgramCorpus
    from sglang.srt.speculative.ngram_info import NgramVerifyInput
    from sglang.srt.model_executor.forward_mode import ForwardMode
    from sglang.kernels.ops.speculative.cache_locs import assign_extend_cache_locs_func
    from sglang.kernels.ops.speculative.reconstruct_tree import reconstruct_indices_from_tree_mask_func
    if not torch.cuda.is_available():
        return 77
    source = Path(os.environ[keys[0]])
    path = source / 'python/sglang/srt/speculative/ngram_worker.py'
    module = ast.parse(path.read_text())
    cls = next(n for n in module.body if isinstance(n, ast.ClassDef) and n.name == 'NGRAMWorker')
    names = {'_efficient_concat_last_n', '_prepare_draft_tokens', '_update_ngram_corpus',
             '_prepare_for_speculative_decoding', '_init_preallocated_tensors', 'forward_batch_generation'}
    minimal = ast.ClassDef(name='Worker', bases=[], keywords=[], decorator_list=[],
        body=[copy.deepcopy(n) for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in names])
    events, recorded = [], {}
    def commit(target, batch, lens, indices, width):
        events.append('mamba')
        recorded.update(accept_lens=lens, accept_index=indices)
    def move(batch, indices, counts, allocator):
        events.append('move')
        assert torch.equal(counts + 1, recorded['accept_lens'])
    def logprobs(batch, output, predict, *, accept_index):
        events.append('logprobs')
        assert torch.equal(accept_index, recorded['accept_index'])
    namespace = dict(torch=torch, np=np, USE_FULL_MASK=True, _is_cpu=False,
        NgramVerifyInput=NgramVerifyInput, ForwardMode=ForwardMode, GenerationBatchResult=NS,
        assign_extend_cache_locs_func=assign_extend_cache_locs_func,
        reconstruct_indices_from_tree_mask_func=reconstruct_indices_from_tree_mask_func,
        prepare_mamba_track_for_verify=lambda batch: events.append('prepare'),
        record_stream_for_v2_verify=lambda *args: None, set_time_batch=lambda *args, **kwargs: None,
        maybe_detect_nan=lambda *args: None, maybe_detect_inf=lambda *args: None,
        commit_mamba_states_after_verify=commit, move_accept_tokens_to_target_kvcache=move,
        compute_spec_logprobs=logprobs,
        envs=NS(SGLANG_ENABLE_NV_MEGA_RUNTIME_OPTIMIZATION=NS(get=lambda: False)))
    def sample(verify, batch, output, grammar, **kwargs):
        result = eu.eagle_sample(verify, batch, output, grammar, **kwargs)
        recorded['predict'] = result[0]
        return result
    namespace['eagle_sample'] = sample
    exec(compile(ast.fix_missing_locations(ast.Module(body=[minimal], type_ignores=[])),
                 str(path), 'exec', flags=__import__('__future__').annotations.compiler_flag), namespace)
    config = NS(speculative_use_rejection_sampling=False,
                speculative_accept_threshold_single=1., speculative_accept_threshold_acc=1.)
    cases, tensors = [], {}
    device = torch.device('cuda:0')
    with patch.object(eu, 'get_spec', return_value=config), patch(
            'sglang.srt.runtime_context.get_parallel', return_value=NS(tp_group=NS(world_size=1))), patch(
            'sglang.srt.layers.dp_attention.is_dp_attention_enabled', return_value=False):
      for width in (1, 4, 12, 33):
       for match_type in ('BFS', 'PROB'):
        worker = namespace['Worker']()
        worker.device, worker.max_batch_size, worker.draft_token_num = device, 4, width
        worker.max_trie_depth, worker.speculative_num_draft_tokens = 32, width
        worker._prev_decode_rids, worker.token_to_kv_pool_allocator = set(), None
        worker.model_runner = NS(watermark_state=None)
        worker.ngram_corpus = NgramCorpus(max_trie_depth=32, max_bfs_breadth=8,
            draft_token_num=width, capacity=10000, match_type=match_type)
        worker.ngram_corpus.batch_put([list(range(1, 80))] * 2)
        worker._init_preallocated_tensors()
        actions = []
        # Failure must not update the corpus; a later request can still run.
        modes = ('extend', 'decode', 'decode', 'idle', 'decode', 'decode', 'decode')
        for step, mode in enumerate(modes):
            events.clear(); recorded.clear()
            fail, logprob = step == 5, step % 2 == 0
            order = [] if mode == 'idle' else [1, 0] if step == 2 else [0] if step >= 4 else [0, 1]
            requests = [dict(id=f'req-{i}', input=list(range(1, 9)),
                output=list(range(9, 10 + step)), inflight=2 if step == 2 and i == 0 else 1) for i in order]
            bs, ident = len(requests), f'{len(cases)}-{step}'
            previous_tokens = torch.arange(bs * width, dtype=torch.int32, device=device) % 60 + 1
            previous_lens = torch.tensor([min(width, 2)] * bs, dtype=torch.int32, device=device)
            lens = torch.tensor([len(r['input']) + len(r['output']) - 1 for r in requests], device=device, dtype=torch.int64)
            rows = torch.tensor([i + 1 for i in order], device=device, dtype=torch.int64)
            table = torch.arange(5 * 256, device=device, dtype=torch.int64).view(5, 256)
            sampling = NS(is_all_greedy=True, acc_additive_penalties=None, acc_scaling_penalties=None,
                logit_bias=None, has_watermark_candidates=False, sampling_seed=None)
            batch = NS(reqs=[NS(rid=r['id'], origin_input_ids_unpadded=r['input'],
                output_ids=r['output'], inflight_steps=r['inflight']) for r in requests],
                seq_lens=lens, seq_lens_cpu=lens.cpu().tolist(), req_pool_indices=rows,
                req_to_token_pool=NS(req_to_token=table), sampling_info=sampling,
                device=device, has_grammar=False, return_logprob=logprob,
                forward_mode=ForwardMode.DECODE if mode == 'decode' else
                    ForwardMode.IDLE if mode == 'idle' else ForwardMode.EXTEND,
                spec_info=NS(accept_tokens=previous_tokens, accept_lens=previous_lens))
            def forward(batch, **kwargs):
                verify = kwargs.get('is_verify', False)
                events.append('verify' if verify else 'ordinary')
                if verify:
                    info = batch.spec_info
                    for key in ('draft_token', 'custom_mask', 'positions', 'retrieve_index',
                                'retrieve_next_token', 'retrieve_next_sibling'):
                        recorded[key] = getattr(info, key)
                    recorded['out_cache_loc'] = batch.out_cache_loc
                    if fail:
                        raise RuntimeError('injected target failure')
                    ids = batch.input_ids
                    logits = torch.full((bs * width, 128), -3., device=device)
                    logits.scatter_(1, ((ids + 1) % 128).view(-1, 1), 10.)
                else:
                    logits = torch.zeros((bs, 128), device=device)
                recorded['logits'] = logits.clone()
                recorded['ordinary_predict'] = torch.arange(9, 9 + bs, device=device)
                return NS(logits_output=NS(next_token_logits=logits, next_token_logits_vocab_shard=None),
                          next_token_ids=recorded['ordinary_predict'], can_run_cuda_graph=True)
            worker.target_worker = NS(forward_batch_generation=forward)
            def publish(lens):
                events.append('publish')
                recorded['new_seq_lens'] = lens
            try:
                result = worker.forward_batch_generation(batch, on_publish=publish)
                assert not fail
                recorded.update(next_token_ids=result.next_token_ids, accept_lens=result.accept_lens,
                    accept_tokens=result.next_draft_input.accept_tokens)
            except RuntimeError as error:
                assert fail and str(error) == 'injected target failure'
            recorded.update(seq_lens=lens, req_pool_indices=rows,
                            previous_tokens=previous_tokens, previous_lens=previous_lens)
            for key, value in recorded.items():
                tensors[ident + '.' + key] = value.cpu().clone().contiguous()
            actions.append(dict(id=ident, mode=mode, fail=fail, logprob=logprob,
                                requests=requests, events=events[:]))
        worker.ngram_corpus.synchronize()
        cases.append(dict(width=width, match_type=match_type, actions=actions))
    with tempfile.TemporaryDirectory(dir=os.environ['TMPDIR']) as directory:
        directory = Path(directory)
        save_file(tensors, directory / 'model.safetensors')
        (directory / 'model.safetensors.index.json').write_text(json.dumps({
            'weight_map': {key: 'model.safetensors' for key in tensors}}))
        (directory / 'cases.json').write_text(json.dumps(cases))
        subprocess.run([sys.argv[1], str(directory), os.environ[keys[2]]], check=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
