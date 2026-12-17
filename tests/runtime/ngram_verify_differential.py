"""NGRAM metadata using unchanged upstream worker methods and its real CUDA kernel."""
import ast
import copy
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
from types import SimpleNamespace


def main():
    keys = ('QVAC_GRID_TEST_UPSTREAM_SOURCE', 'QVAC_GRID_TEST_UPSTREAM_VENV',
            'QVAC_GRID_TEST_NGRAM_PACKAGE', 'TMPDIR')
    if any(not os.environ.get(key) for key in keys):
        print('SKIP: upstream source/venv, NGRAM package and workspace TMPDIR required')
        return 77
    if Path(sys.prefix).resolve() != Path(os.environ[keys[1]]).resolve():
        return subprocess.call([str(Path(os.environ[keys[1]], 'bin/python')), __file__, *sys.argv[1:]])
    import numpy as np
    import torch
    import sglang
    from safetensors.torch import save_file
    from sglang.kernels.ops.speculative.reconstruct_tree import reconstruct_indices_from_tree_mask_func
    from flashinfer.quantization import segment_packbits
    if not torch.cuda.is_available():
        return 77
    source = Path(os.environ[keys[0]])
    for relative in ('kernels/ops/speculative/reconstruct_tree.py',
                     'kernels/ops/speculative/tree.py'):
        assert (Path(sglang.__file__).parent / relative).read_bytes() == (
            source / 'python/sglang' / relative).read_bytes(), relative
    path = source / 'python/sglang/srt/speculative/ngram_worker.py'
    cls = next(n for n in ast.parse(path.read_text()).body
               if isinstance(n, ast.ClassDef) and n.name == 'NGRAMWorker')
    methods = [copy.deepcopy(n) for n in cls.body if isinstance(n, ast.FunctionDef)
               and n.name in ('_init_preallocated_tensors', '_prepare_for_speculative_decoding')]
    program = ast.fix_missing_locations(ast.Module(body=[ast.ClassDef(name='Worker', bases=[],
        keywords=[], body=methods, decorator_list=[])], type_ignores=[]))
    # This fixture isolates preparation before target forward: cache-location
    # allocation and recurrent tracking are outside the component under test.
    namespace = dict(torch=torch, np=np, USE_FULL_MASK=True, _is_cpu=False,
        reconstruct_indices_from_tree_mask_func=reconstruct_indices_from_tree_mask_func,
        assign_extend_cache_locs_func=lambda **kwargs: None,
        prepare_mamba_track_for_verify=lambda batch: None,
        NgramVerifyInput=SimpleNamespace,
        ForwardMode=SimpleNamespace(TARGET_VERIFY='target_verify'))
    exec(compile(program, str(path), 'exec',
        flags=__import__('__future__').annotations.compiler_flag), namespace)
    info_path = source / 'python/sglang/srt/speculative/ngram_info.py'
    info_cls = next(n for n in ast.parse(info_path.read_text()).body
                    if isinstance(n, ast.ClassDef) and n.name == 'NgramVerifyInput')
    info_cls.bases = []
    info_cls.body = [n for n in info_cls.body if isinstance(n, ast.FunctionDef)
                     and n.name == 'generate_attn_arg_prefill']
    info_ns = dict(torch=torch, IdSpaceKind=SimpleNamespace(FULL='full'))
    exec(compile(ast.fix_missing_locations(ast.Module(body=[info_cls], type_ignores=[])),
                 str(info_path), 'exec', flags=__import__('__future__').annotations.compiler_flag), info_ns)
    cases, tensors = [], {}
    rng = random.Random(1118)
    for width in (1, 4, 12, 24, 33, 129):
        worker = namespace['Worker']()
        worker.device, worker.max_batch_size, worker.draft_token_num = torch.device('cuda:0'), 4, width
        worker._init_preallocated_tensors()
        for bs in (3, 1, 4, 2):
            identity = f'w{width}-b{bs}'
            mask = np.zeros((bs, width, width), dtype=np.uint8)
            for row in range(bs):
                for node in range(width):
                    # Mixed chain, branching and root-child padding shapes.
                    parent = rng.randrange(node) if node else None
                    if parent is not None:
                        mask[row, node] = mask[row, parent]
                    mask[row, node, node] = 1
            tokens = np.arange(bs * width, dtype=np.int32) % 257
            worker._prepare_draft_tokens = lambda batch: (tokens, mask.flatten())
            lengths = [((row + bs) * 17) % 129 for row in range(bs)]
            lengths[0] = 0 if bs == 1 else 4096
            batch = SimpleNamespace(reqs=[None] * bs, seq_lens_cpu=lengths,
                seq_lens=torch.tensor(lengths, device='cuda', dtype=torch.int64),
                forward_mode=SimpleNamespace(is_decode=lambda: True), has_grammar=True,
                req_pool_indices=None, req_to_token_pool=SimpleNamespace(req_to_token=None))
            worker._prepare_for_speculative_decoding(batch)
            result = batch.spec_info
            assert batch.forward_mode == 'target_verify'
            prefix = identity + '.'
            tensors[prefix + 'proposal_tokens'] = torch.from_numpy(tokens.copy())
            tensors[prefix + 'proposal_mask'] = torch.from_numpy(mask.flatten().copy())
            tensors[prefix + 'seq_lens'] = batch.seq_lens.cpu()
            for key in ('draft_token', 'positions', 'retrieve_index', 'retrieve_next_token',
                        'retrieve_next_sibling', 'custom_mask'):
                # The reference worker reuses these buffers in the next batch;
                # own every receipt.
                tensors[prefix + key] = getattr(result, key).cpu().clone().contiguous()
            # The target backend consumes the algorithm's CSR contract. This
            # test's read-stream oracle gathers a deliberately permuted table;
            # native uses the real packaged request-to-token CUDA kernel.
            table = (torch.arange(6 * (max(lengths) + width + 1), dtype=torch.int64)
                     .reshape(6, -1) * 13 + 7).to('cuda')
            row_ids = torch.tensor([4, 1, 3, 2][:bs], dtype=torch.int64, device='cuda')
            tensors[prefix + 'req_to_token'] = table.cpu()
            tensors[prefix + 'req_pool_indices'] = row_ids.cpu()
            info = info_ns['NgramVerifyInput']()
            info.device, info.draft_token_num = torch.device('cuda'), width
            def pack_read_stream(plan, *, req_pool_indices, seq_lens, indptr, out, kind, kv_start_idx):
                assert plan == 'plan' and kind == 'full' and kv_start_idx is None
                for i, row in enumerate(req_pool_indices.tolist()):
                    out[int(indptr[i]):int(indptr[i + 1])] = table[row, :int(seq_lens[i])]
            for padded in (False, True):
                name = 'padded_' if padded else 'csr_'
                info.custom_mask = result.custom_mask[:-width] if padded else result.custom_mask
                args = info.generate_attn_arg_prefill(req_pool_indices=row_ids,
                    paged_kernel_lens=batch.seq_lens, paged_kernel_lens_sum=sum(lengths),
                    runner_ids=SimpleNamespace(pack_read_stream=pack_read_stream), plan='plan')
                for key, value in zip(('kv_indices', 'kv_indptr', 'qo_indptr', 'custom_mask'), args):
                    tensors[prefix + name + key] = value.cpu().clone().contiguous()
                bit_indptr = torch.cat((torch.zeros(1, device='cuda', dtype=torch.int64),
                    torch.cumsum((args[1][1:] - args[1][:-1]) * width, 0)))
                packed, indptr = segment_packbits(args[3], bit_indptr, bitorder='little')
                tensors[prefix + name + 'packed_mask'] = packed.cpu()
                tensors[prefix + name + 'mask_indptr'] = indptr.cpu().to(torch.int32)
            cases.append(dict(id=identity, width=width, bs=bs))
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
