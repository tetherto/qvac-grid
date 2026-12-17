"""Unchanged upstream compute_spec_logprobs vs the native device-result contract."""
import ast
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace as NS


def main():
    keys = ('QVAC_GRID_TEST_UPSTREAM_SOURCE', 'QVAC_GRID_TEST_UPSTREAM_VENV', 'TMPDIR')
    if any(not os.environ.get(k) for k in keys):
        print('SKIP: upstream source/venv and workspace TMPDIR required')
        return 77
    source, venv, scratch = (Path(os.environ[k]) for k in keys)
    python = venv / 'bin/python'
    relative = 'python/sglang/srt/layers/logprob_processor.py'
    path = source / relative
    if not path.is_file() or not scratch.is_dir() or not shutil.which(str(python)):
        print('SKIP: missing oracle input')
        return 77
    if Path(sys.prefix).resolve() != venv.resolve():
        return subprocess.call([str(python), __file__, *sys.argv[1:]])
    import torch
    from safetensors.torch import save_file
    torch.set_num_threads(1)
    nodes = [n for n in ast.parse(path.read_text()).body
             if isinstance(n, ast.FunctionDef) and n.name == 'compute_spec_logprobs']
    assert len(nodes) == 1
    ns = dict(torch=torch, envs=NS(SGLANG_RETURN_ORIGINAL_LOGPROB=NS(get=lambda: False)),
              get_top_logprobs=lambda probs, counts, **kwargs: probs.topk(max(counts), dim=-1))
    exec(compile(ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[])),
                 str(path), 'exec', flags=__import__('__future__').annotations.compiler_flag), ns)
    tensors, cases = {}, []
    rng = torch.Generator().manual_seed(20261118)
    for width in (1, 4, 12, 33, 129):
      for bs in (1, 3):
       for sampled in (False, True):
        for top_k in (0, 4):
         for full_depth in (False, True):
            depth = width if full_depth else min(width, 3)
            name = f'w{width}-b{bs}-s{int(sampled)}-k{top_k}-f{int(full_depth)}'
            index = torch.full((bs, depth), -1, dtype=torch.int32)
            for row in range(bs):
                count = max(1, depth-row)
                index[row, :count] = row*width + torch.linspace(0, width-1, count).long()
            logits = torch.randn(bs*width, 41, generator=rng)
            logits[:, 0] = -torch.inf
            predict = torch.randint(1, 41, (bs*width,), generator=rng, dtype=torch.int32)
            temperatures = torch.tensor([0.35 if sampled and row % 2 == 0 else 1.
                                         for row in range(bs)]).view(bs, 1)
            batch = NS(seq_lens=torch.ones(bs),
                       sampling_info=NS(is_all_greedy=not sampled, temperatures=temperatures),
                       top_logprobs_nums=[top_k]*bs, token_ids_logprobs=None)
            output = NS(next_token_logits=logits)
            ns['compute_spec_logprobs'](batch, output, predict, accept_index=index)
            data = dict(logits=logits, predict=predict, accept_index=index,
                        temperatures=temperatures, expected=output.next_token_logprobs)
            if top_k:
                data['top_values'] = output.next_token_top_logprobs_val.view(bs, depth, top_k)
                data['top_indices'] = output.next_token_top_logprobs_idx.view(bs, depth, top_k)
            for key, value in data.items():
                tensors[f'{name}.{key}'] = value.contiguous().clone()
            cases.append(dict(id=name, sampled=sampled, top_k=top_k))
            if full_depth:
                # chain_stride (DFLASH): out token (b, j) is logits row b * width + j.
                name = f'w{width}-b{bs}-s{int(sampled)}-k{top_k}-chain'
                output = NS(next_token_logits=logits)
                ns['compute_spec_logprobs'](batch, output, predict, chain_stride=width)
                data = dict(logits=logits, predict=predict, temperatures=temperatures,
                            expected=output.next_token_logprobs)
                if top_k:
                    data['top_values'] = output.next_token_top_logprobs_val.view(bs, width, top_k)
                    data['top_indices'] = output.next_token_top_logprobs_idx.view(bs, width, top_k)
                for key, value in data.items():
                    tensors[f'{name}.{key}'] = value.contiguous().clone()
                cases.append(dict(id=name, sampled=sampled, top_k=top_k, chain_stride=width))
    with tempfile.TemporaryDirectory(prefix='spec-logprobs-', dir=scratch) as directory:
        root = Path(directory)
        save_file(tensors, root / 'model.safetensors')
        (root / 'model.safetensors.index.json').write_text(json.dumps({
            'weight_map': {key: 'model.safetensors' for key in tensors}}))
        (root / 'cases.json').write_text(json.dumps(cases))
        return subprocess.call([sys.argv[1], str(root)])


if __name__ == '__main__':
    raise SystemExit(main())
