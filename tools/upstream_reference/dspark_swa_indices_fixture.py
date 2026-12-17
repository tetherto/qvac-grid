#!/usr/bin/env python3
"""Differential inputs/outputs for the DSpark draft block's SWA keys, from
SGLang.

The DSpark draft runner (is_dspark_draft, paged SWA) replaces the causal
per-row SWA window with get_dspark_swa_page_indices: ComputeDsparkWindowGather
and BuildDsparkSwaPageIndices. Every row of a request's block reads the last
min(prefix, SWA_WINDOW) context positions, then all of the block's rows.
Requests of mixed prefixes (shorter than, equal to and longer than the window)
over a random pooled token mapping. No native implementation is used as the
oracle.
"""
import argparse
import hashlib
from pathlib import Path

import torch
from safetensors.torch import save_file

import sglang.kernels.ops.speculative.dspark.dspark_attn_metadata as meta
from sglang.srt.layers.attention.deepseek_v4_backend import (
    PAGE_INDEX_ALIGNED_SIZE, SWA_WINDOW)
from sglang.srt.utils import ceil_align
import sys
sys.path.append(str(Path(__file__).resolve().parents[2] / "tools"))
from sglang_commit import SGLANG_COMMIT  # noqa: E402

PIN = SGLANG_COMMIT


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output')
    p.add_argument('--device', type=int, default=0)
    a = p.parse_args()
    digest = hashlib.sha256(Path(meta.__file__).read_bytes()).hexdigest()
    torch.cuda.set_device(a.device)
    dev = torch.device('cuda', a.device)
    gen = torch.Generator(device='cpu').manual_seed(5)
    slots, max_context, full_tokens = 16, 2048, 40000
    req_to_token = torch.randperm(full_tokens, generator=gen)[: slots * max_context]
    req_to_token = req_to_token.view(slots, max_context).to(torch.int32)
    full_to_swa = torch.randperm(full_tokens, generator=gen).to(torch.int64)
    valid_from = torch.zeros(slots, dtype=torch.int64)
    tensors = {'req_to_token': req_to_token, 'full_to_swa': full_to_swa,
               'valid_from': valid_from}
    cases = [(5, [1]), (5, [127]), (5, [128]), (5, [129]), (5, [300, 7, 128, 1000]),
             (5, [3, 64, 129, 500, 1, 900, 256, 2000]), (6, [1, 200, 128]), (1, [1000])]
    for case, (block, prefixes) in enumerate(cases):
        bs = len(prefixes)
        req_slots = torch.randperm(slots, generator=gen)[:bs].to(torch.int64)
        prefix = torch.tensor(prefixes, dtype=torch.int64)
        seq_lens_casual = meta.build_block_seq_lens_causal(
            seq_lens=prefix, block_size=block, device=torch.device('cpu'))
        positions = (prefix.view(-1, 1) + torch.arange(block).view(1, -1))
        out_loc = req_to_token[req_slots.view(-1, 1), positions].reshape(-1).to(torch.int64)
        req_rep = req_slots.repeat_interleave(block)
        width = ceil_align(SWA_WINDOW + block, PAGE_INDEX_ALIGNED_SIZE)
        on = lambda t: t.to(dev)
        gather = meta.ComputeDsparkWindowGather.execute(
            seq_lens_casual=on(seq_lens_casual), req_pool_indices_repeated=on(req_rep),
            block_size=block, swa_window=SWA_WINDOW, valid_from=on(valid_from))
        indices, lengths = meta.BuildDsparkSwaPageIndices.execute(
            req_to_token=on(req_to_token), full_to_swa_mapping=on(full_to_swa),
            req_pool_indices_per_request=gather.req_pool_indices_per_request,
            offsets=gather.offsets, invalid=gather.invalid, out_loc=on(out_loc)[: gather.num_q],
            context_lens=gather.context_lens, block_size=block, swa_window=SWA_WINDOW,
            page_index_aligned_size=PAGE_INDEX_ALIGNED_SIZE)
        assert indices.shape == (bs * block, width)
        k = f'case{case}.'
        tensors.update({k + 'block': torch.tensor([block], dtype=torch.int64),
                        k + 'request_slots': req_rep, k + 'seq_lens_causal': seq_lens_casual,
                        k + 'out_loc': out_loc, k + 'indices': indices.cpu(),
                        k + 'lengths': lengths.cpu()})
    tensors['cases'] = torch.tensor([len(cases)], dtype=torch.int64)
    tensors['swa_window'] = torch.tensor([SWA_WINDOW], dtype=torch.int64)
    save_file({k: v.contiguous().cpu().clone() for k, v in tensors.items()}, a.output,
              metadata={'upstream_revision': PIN, 'dspark_attn_metadata_sha256': digest})
    print(f'wrote {len(tensors)} tensors ({len(cases)} cases)')


if __name__ == '__main__':
    main()
