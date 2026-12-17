"""Real native target pools vs hashed upstream commit indices and KV movement."""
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
    keys = ('QVAC_GRID_TEST_UPSTREAM_SOURCE', 'QVAC_GRID_TEST_UPSTREAM_VENV',
            'QVAC_GRID_TEST_NGRAM_PACKAGE', 'TMPDIR')
    if any(not os.environ.get(k) for k in keys):
        print('SKIP: upstream source/venv, NGRAM package and workspace TMPDIR required')
        return 77
    source, venv, package, scratch = (Path(os.environ[k]) for k in keys)
    python = venv / 'bin/python'
    if (not (source / 'python/sglang/srt/speculative/spec_utils.py').is_file()
            or not (package / 'manifest.json').is_file() or not scratch.is_dir()
            or not shutil.which(str(python))):
        print('SKIP: one or more oracle inputs are missing')
        return 77
    if Path(sys.prefix).resolve() != venv.resolve():
        return subprocess.call([str(python), __file__, *sys.argv[1:]])
    import torch
    from safetensors.torch import save_file
    from sglang.kernels.ops.speculative.cache_locs import fill_front_out_cache_loc_func
    from sglang.kernels.ops.speculative.eagle import fill_accept_out_cache_loc_func
    from sglang.kernels.ops.speculative import cache_locs, eagle
    from sglang.kernels.ops.mamba import mamba_state_scatter_triton
    if not torch.cuda.is_available():
        return 77
    for module, relative in (
            (cache_locs, 'python/sglang/kernels/ops/speculative/cache_locs.py'),
            (eagle, 'python/sglang/kernels/ops/speculative/eagle.py'),
            (mamba_state_scatter_triton, 'python/sglang/kernels/ops/mamba/mamba_state_scatter_triton.py')):
        assert Path(module.__file__).read_bytes() == (source / relative).read_bytes(), relative
    path = source / 'python/sglang/srt/speculative/spec_utils.py'
    functions = [n for n in ast.parse(path.read_text()).body if isinstance(n, ast.FunctionDef)
                 and n.name in ('_verify_commit_step_indices', 'move_accept_tokens_to_target_kvcache')]
    assert len(functions) == 2
    namespace = dict(torch=torch, mamba_track_grid=lambda page: page,
        fill_accept_out_cache_loc_func=fill_accept_out_cache_loc_func,
        fill_front_out_cache_loc_func=fill_front_out_cache_loc_func,
        maybe_detect_oob=lambda *args: None)
    exec(compile(ast.fix_missing_locations(ast.Module(body=functions, type_ignores=[])),
        str(path), 'exec', flags=__import__('__future__').annotations.compiler_flag), namespace)
    cases, tensors = [], {}
    device = 'cuda:0'
    for width in (1, 4, 12, 33, 129):
      for bs in (1, 3):
       for tracking in (False, True):
        for topk in (-1, 1, 3):
          depth = width if topk != 1 else min(width, 4)
          name = f'w{width}-b{bs}-t{int(tracking)}-k{topk}'
          index = torch.full((bs, depth), -1, dtype=torch.int32, device=device)
          lens = torch.tensor([max(1, depth-i) for i in range(bs)], dtype=torch.int32, device=device)
          for i, count in enumerate(lens.tolist()):
              # Every path starts at root; deeper nodes may skip rejected branches.
              nodes = torch.linspace(0, width-1, count, device=device).to(torch.int32)
              index[i, :count] = i*width + nodes
          seq = torch.tensor([7, 16, 23][:bs], dtype=torch.int64, device=device)
          state = torch.tensor([3, 1, 2][:bs], dtype=torch.int32, device=device)
          track = torch.tensor([5, -1, 6][:bs], dtype=torch.int64, device=device) if tracking else None
          batch = NS(seq_lens=seq, mamba_track_indices=track, tree_cache=NS(page_size=8),
                     out_cache_loc=torch.arange(1, bs*width+1, dtype=torch.int64, device=device))
          last, steps = namespace['_verify_commit_step_indices'](batch=batch, accept_index=index,
              accept_lens=lens, draft_token_num=width)
          temporal = torch.full((2, 8, 1, 2, 2), -11., device=device)
          conv = torch.full((2, 8, 3, 4), -13., dtype=torch.bfloat16, device=device)
          it = torch.arange(2*bs*width*4, dtype=torch.float32, device=device).reshape(2, bs, width, 1, 2, 2)
          # Chain scratch windows overlap; make every shared element agree.
          if topk == 1:
              base = torch.arange(2*bs*3*(width+3), dtype=torch.float32, device=device).reshape(2, bs, 3, width+3)
              ic = base.unfold(-1, 4, 1).permute(0, 1, 3, 2, 4).to(torch.bfloat16)
          else:
              ic = torch.arange(2*bs*width*3*4, dtype=torch.float32, device=device).reshape(2, bs, width, 3, 4).to(torch.bfloat16)
          expected_temporal, expected_conv = temporal.clone(), conv.clone()
          for row in range(bs):
              for dst, step in [(int(state[row]), int(last[row]))] + (
                      [(int(track[row]), int(steps[row]))] if tracking else []):
                  if dst >= 0 and step >= 0:
                      expected_temporal[:, dst] = it[:, row, step]
                      expected_conv[:, dst] = ic[:, row, step]
          data = dict(accept_index=index, accept_lens=lens, seq_lens=seq, state_indices=state,
              last_correct=last, temporal=temporal, conv=conv, intermediate_temporal=it,
              intermediate_conv=ic, expected_temporal=expected_temporal, expected_conv=expected_conv,
              verify_loc=batch.out_cache_loc)
          if tracking:
              data.update(track_indices=track, steps_to_track=steps)
          buffers = []
          for kind in ('key', 'value'):
              for layer in range(2):
                  capacity = bs*width + int(seq.sum()) + 4
                  b = torch.arange((capacity+1)*2*8, dtype=torch.float32, device=device).reshape(-1, 2, 8) + (10000*len(buffers))
                  data[f'{kind}{layer}'] = b.clone()
                  buffers.append((kind, layer, b))
          def move(dst, src):
              for _, _, b in buffers:
                  b.index_copy_(0, dst, b.index_select(0, src))
          namespace['move_accept_tokens_to_target_kvcache'](batch, index, lens-1,
              NS(get_kvcache=lambda: NS(move_kv_cache=move)))
          for kind, layer, b in buffers:
              data[f'expected_{kind}{layer}'] = b
          for key, value in data.items():
              tensors[f'{name}.{key}'] = value.cpu().contiguous().clone()
          cases.append(dict(id=name, width=width, bs=bs, track=tracking, topk=topk))
    with tempfile.TemporaryDirectory(prefix='ngram-target-commit-', dir=scratch) as d:
        root = Path(d)
        save_file(tensors, root / 'model.safetensors')
        (root / 'model.safetensors.index.json').write_text(json.dumps({
            'weight_map': {key: 'model.safetensors' for key in tensors}}))
        (root / 'cases.json').write_text(json.dumps(cases))
        result = subprocess.run([sys.argv[1], str(root), str(package)], check=False)
        return result.returncode


if __name__ == '__main__':
    raise SystemExit(main())
