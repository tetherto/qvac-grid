#!/usr/bin/env python3
"""CPU differential against immutable pinned helper definitions, without JIT/import side effects."""
import ast
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
sys.path.append(str(Path(__file__).resolve().parents[2] / "tools"))
from sglang_commit import SGLANG_COMMIT  # noqa: E402

PIN = SGLANG_COMMIT

def oracle(source, out):
    import torch
    from safetensors.torch import save_file
    from enum import IntEnum
    from typing import List, Optional
    torch.set_num_threads(1)
    ns = dict(torch=torch, List=List, Optional=Optional,
              fast_topk=torch.topk, maybe_detect_oob=lambda *a: None)
    class TreeMaskMode(IntEnum):
        FULL_MASK = 0
        QLEN_ONLY = 1
        QLEN_ONLY_BITPACKING = 2
    ns.update(TreeMaskMode=TreeMaskMode, math=__import__('math'))
    # Only the device kernel is substituted. Verify wrapper initialization and
    # argument order on CPU; serving TP1/TP2 tests execute the unchanged kernel.
    active = {}
    def kernel(parents, selected, lens, mask, positions, index, child, sibling,
               topk, steps, width, mode):
        assert torch.equal(parents, active['parents'])
        assert torch.equal(selected, active['selected'])
        assert torch.equal(lens, active['lens'])
        assert (topk, steps, width, mode) == active['args']
        assert all(torch.all(t == -1) for t in (index, child, sibling))
        positions.copy_(torch.arange(positions.numel()))
    ns['build_tree_kernel_efficient_func'] = kernel
    hashes = {}
    for filename, names in (
        ('spec_utils', {'_select_top_k_tokens_first', '_select_top_k_tokens_later', 'select_top_k_tokens'}),
        ('eagle_utils', {'organize_draft_results', 'build_tree_kernel_efficient'})):
        path = f'python/sglang/srt/speculative/{filename}.py'
        text = subprocess.check_output(['git', '-C', source, 'show', f'{PIN}:{path}'], text=True)
        hashes[path] = hashlib.sha256(text.encode()).hexdigest()
        nodes = [n for n in ast.parse(text).body if isinstance(n, ast.FunctionDef) and n.name in names]
        assert {n.name for n in nodes} == names
        for node in nodes:
            node.decorator_list = []
            exec(compile(ast.Module(body=[node], type_ignores=[]), path, 'exec'), ns)
    gen = torch.Generator().manual_seed(1616)
    tensors, cases = {}, []
    def put(key, tensor):
        tensors[key] = tensor.to(torch.int64).contiguous() if tensor.dtype in (torch.uint16, torch.uint32) else tensor.clone().contiguous()
    for bs in (1, 3):
      for topk in (1, 2, 4):
       for steps in (1, 2, 4):
        for hidden_mode in ('normal', 'none', 'empty'):
         for tied in (False, True):
          ident = str(len(cases))
          scores = None
          hidden = None if hidden_mode == 'none' else torch.randn(
              (0 if hidden_mode == 'empty' else bs), 7, generator=gen)
          if hidden is not None: put(ident+'.hidden', hidden)
          score_list, token_list, parent_list = [], [], []
          for step in range(steps):
            rows = bs if step == 0 else bs * topk
            p = torch.rand(rows, topk, generator=gen) if not tied else torch.ones(rows, topk) / topk
            tokens = torch.randint(0, 117, (rows, topk), generator=gen)
            put(f'{ident}.p.{step}', p); put(f'{ident}.tokens.{step}', tokens)
            ids, hidden, scores, info = ns['select_top_k_tokens'](step, p, tokens, hidden, scores, topk)
            for name, value in zip(('ids', 'hidden_out', 'scores', 'tree_scores', 'tree_tokens', 'parents'),
                                   (ids, hidden, scores, *info)):
                if value is not None: put(f'{ident}.{name}.{step}', value)
            score_list.append(info[0]); token_list.append(info[1]); parent_list.append(info[2])
          count = topk + (steps-1)*topk*topk
          width = min(count + 1, 32)
          parents, selected, draft = ns['organize_draft_results'](score_list, token_list, parent_list, width)
          for name, value in zip(('parent_list', 'selected', 'draft'), (parents, selected, draft)):
              put(ident+'.'+name, value)
          lens = torch.arange(bs) * 5 + 1
          bonus = torch.arange(bs) + 200
          put(ident+'.lens', lens); put(ident+'.bonus', bonus)
          for mode in TreeMaskMode:
           for reuse in (False, True):
            for fill in (False, True):
             # The unfilled fresh FULL_MASK contains unspecified prefix data.
             if mode == TreeMaskMode.FULL_MASK and not reuse and not fill: continue
             size = (int(lens.sum())*width+bs*width*width) if mode == 0 else bs*width*width if mode == 1 else bs*width
             dtype = torch.bool if mode != 2 else (torch.uint8 if width <= 8 else torch.uint16 if width <= 16 else torch.uint32)
             buf = torch.zeros(size, dtype=dtype) if reuse else None
             active.update(parents=parents, selected=selected, lens=lens, args=(topk,steps,width,mode))
             result = ns['build_tree_kernel_efficient'](bonus, parents, selected, draft, lens,
                 int(lens.sum()), topk, steps, width, mode, buf, fill)
             for name, value in zip(('mask', 'positions', 'index', 'child', 'sibling', 'candidates'), result):
                 put(f'{ident}.tree.{int(mode)}.{int(reuse)}.{int(fill)}.{name}', value)
          cases.append(dict(id=ident, bs=bs, topk=topk, steps=steps, hidden=hidden_mode, width=width))
    save_file(tensors, str(out/'model.safetensors'))
    (out/'model.safetensors.index.json').write_text(json.dumps({'weight_map': {key: 'model.safetensors' for key in tensors}}))
    (out/'cases.json').write_text(json.dumps(cases))
    (out/'oracle.json').write_text(json.dumps(dict(pin=PIN, sources=hashes, cases=len(cases))))
    print(f'{len(cases)} pinned helper cases')

def main():
    if len(sys.argv) > 1 and sys.argv[1] == '--oracle':
        oracle(sys.argv[2], Path(sys.argv[3])); return
    venv, replay = sys.argv[1:3]
    source = os.environ.get("QVAC_GRID_TEST_UPSTREAM_SOURCE", "")
    python = Path(venv)/'bin/python'
    if not python.is_file() or not Path(replay).is_file() or not (Path(source)/'.git').exists():
        print('QVAC_GRID_TEST_SKIPPED: pinned upstream source, virtualenv or replay unavailable')
        sys.exit(77)
    scratch = os.environ.get('TMPDIR')
    if not scratch or not Path(scratch).is_dir():
        print('QVAC_GRID_TEST_SKIPPED: TMPDIR must name a remote-tree scratch directory')
        sys.exit(77)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', PYTHONDONTWRITEBYTECODE='1')
    with tempfile.TemporaryDirectory(prefix='eagle-utils-', dir=scratch) as directory:
        subprocess.run([str(python), __file__, '--oracle', source, directory], check=True, env=env)
        subprocess.run([replay, directory], check=True, env=env)
if __name__ == '__main__': main()
