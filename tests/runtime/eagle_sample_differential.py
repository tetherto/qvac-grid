"""Shared acceptance against SGLang's complete, unchanged eagle_sample."""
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
    import torch
    from safetensors.torch import save_file
    from sglang.srt.speculative import eagle_utils as eu
    if not torch.cuda.is_available():
        return 77
    source = Path(os.environ[keys[0]])
    assert Path(eu.__file__).read_bytes() == (source / 'python/sglang/srt/speculative/eagle_utils.py').read_bytes()
    device = torch.device('cuda:0')
    config = NS(speculative_use_rejection_sampling=False,
                speculative_accept_threshold_single=1., speculative_accept_threshold_acc=1.)
    tensors, cases, order_witnesses = {}, [], 0
    gen = torch.Generator().manual_seed(111804)
    # NGRAM depth follows the node budget, EAGLE depth can be smaller.
    # Cover irregular trees, full chains/misses, mixed sampling parameters,
    # reusable buffers and batches exceeding the preallocated capacity.
    with patch.object(eu, 'get_spec', return_value=config), patch(
            'sglang.srt.runtime_context.get_parallel', return_value=NS(tp_group=NS(world_size=1))), patch(
            'sglang.srt.layers.dp_attention.is_dp_attention_enabled', return_value=False), patch(
            'sglang.srt.layers.sampling_renorm.get_exec', return_value=NS(
                deterministic=NS(enable_deterministic_inference=False))), patch(
            'sglang.srt.layers.sampling_renorm.get_parallel', return_value=NS(tp_size=1)):
        for width in (1, 4, 12, 33):
          for bs in (1, 3, 2):
           for shape in ('ngram-chain', 'ngram-tree', 'eagle-tree', 'chain'):
            for sampled in (False, True):
                if shape == 'eagle-tree' and width < 4:
                    continue
                depth = min(width, 3) if shape == 'eagle-tree' else width
                ident = str(len(cases))
                candidates = torch.randint(0, 64, (bs, width), generator=gen).to(device)
                child = torch.full((bs, width), -1, device=device, dtype=torch.int64)
                sibling = child.clone()
                for b in range(bs):
                    parents = ([i - 1 for i in range(width)] if shape.endswith('chain') else
                               [-1] + [(i - 1) // 2 for i in range(1, width)])
                    first = {}
                    for i in reversed(range(width)):
                        child[b, i] = first.get(i, -1)
                        if parents[i] >= 0:
                            sibling[b, i] = first.get(parents[i], -1)
                            first[parents[i]] = i
                logits = torch.randn(bs * width, 64, generator=gen).to(device)
                if not sampled:
                    for b in range(bs):
                        for node in range(width - 1):
                            nxt = int(child[b, node])
                            if nxt >= 0 and b % 2 == 0:
                                logits[b * width + node, candidates[b, nxt]] = 50.
                top_ks = torch.tensor([1 if not sampled or i % 3 == 2 else
                    (7 if i % 3 == 0 else 1 << 30) for i in range(bs)], dtype=torch.int32, device=device)
                top_ps = torch.tensor([.55 if sampled and i % 3 == 0 else 1. for i in range(bs)], device=device)
                temps = torch.tensor([.7 if sampled and int(k) != 1 else 1. for k in top_ks], device=device).view(bs, 1)
                sampling = NS(is_all_greedy=not sampled, temperatures=temps,
                    top_ks=top_ks, top_ps=top_ps, need_top_k_sampling=bool((top_ks != 1 << 30).any()),
                    need_top_p_sampling=bool((top_ps != 1.).any()), need_min_p_sampling=False,
                    sampling_seed=torch.arange(42, 42 + bs, device=device).to(torch.uint64),
                    acc_additive_penalties=None, acc_scaling_penalties=None, logit_bias=None,
                    has_watermark_candidates=False)
                lens = torch.arange(7, 7 + bs, device=device)
                index = torch.arange(bs * width, device=device).view(bs, width)
                verify = NS(draft_token=candidates.flatten(), draft_token_num=width,
                    max_tree_depth=depth, tree_topk=1 if shape == 'chain' else -1,
                    retrieve_index=index, retrieve_next_token=child, retrieve_next_sibling=sibling)
                batch = NS(device=device, seq_lens=lens, sampling_info=sampling,
                    forward_mode=NS(is_idle=lambda: False), return_logprob=False)
                output = NS(next_token_logits=logits.clone(), next_token_logits_vocab_shard=None)
                predict, accept_lens, accept_index = eu.eagle_sample(verify, batch, output)
                data = dict(candidates=candidates, logits=logits, seq_lens=lens,
                    retrieve_index=index, next_token=child, next_sibling=sibling,
                    temperatures=temps.flatten(), top_ks=top_ks, top_ps=top_ps,
                    predict=predict, accept_lens=accept_lens, accept_index=accept_index)
                if sampled:
                    probs = eu.sampling_softmax(logits, temperatures=temps, rows_per_request=width)
                    data['probs'] = eu._apply_joint_top_k_top_p(probs, sampling, width,
                        eu.top_k_renorm_prob, eu.top_p_renorm_prob).view(bs, width, 64)
                    old_order = eu.top_p_renorm_prob(eu.top_k_renorm_prob(probs,
                        top_ks.repeat_interleave(width)), top_ps.repeat_interleave(width))
                    order_witnesses += not torch.allclose(old_order.view(bs, width, 64), data['probs'])
                for name, tensor in data.items():
                    tensors[ident + '.' + name] = tensor.cpu().clone().contiguous()
                cases.append(dict(id=ident, width=width, depth=depth, sampled=sampled, chain=shape == 'chain'))
    assert order_witnesses > 0, 'fixture must detect reversed top-p/top-k filtering'
    print(f'{order_witnesses} cases distinguish T filtering from reversed order', flush=True)
    with tempfile.TemporaryDirectory(dir=os.environ['TMPDIR']) as directory:
        directory = Path(directory)
        save_file(tensors, directory / 'model.safetensors')
        (directory / 'model.safetensors.index.json').write_text(json.dumps({
            'weight_map': {key: 'model.safetensors' for key in tensors}}))
        (directory / 'cases.json').write_text(json.dumps(cases))
        subprocess.run([sys.argv[1], str(directory), os.environ[keys[2]]], check=True)
    subprocess.run([sys.argv[2], str(Path(os.environ[keys[2]]) / 'manifest.json')], check=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
