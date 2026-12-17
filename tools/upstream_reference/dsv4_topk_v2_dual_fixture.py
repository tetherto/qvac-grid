#!/usr/bin/env python3
"""DeepSeek V4 prefill C4 top-k (v2, raw output) reference for the native test.

  dsv4_topk_v2_dual_fixture.py <out.safetensors> [--device N]

The C4 indexer of every extend/prefill selects its 512 keys
per query row with plan_topk_v2(compressed_seq_lens) and
topk_transform_paged_v2(..., out_raw_indices=c4_sparse_raw_indices), the
DUAL_OUTPUT mode. This runs SGLang's own wrappers on seeded logits shaped like
a prefill chunk's (causal compressed lengths, -inf beyond each row's key end,
rows below and above 512 keys, heavy ties) with a random physical page table
(page size 64), and saves case<i>.{scores,lens,page_table} and the outputs
case<i>.{page_indices,raw_indices}. The kernel's output order (and which of
several keys tied at the 512th score it keeps) follows its atomics and
differs from run to run, so the native
qvac_grid_dsv4_topk_v2_dual_smoke compares each row's selected scores.
"""

from __future__ import annotations

import argparse

import torch
from safetensors.torch import save_file

from sglang.kernels.ops.attention.dsv4.topk import plan_topk_v2, topk_transform_paged_v2

PAGE = 64
# (rows, longest compressed length, tie levels or 0 for continuous scores)
CASES = (
    (1, 37, 0),
    (1, 2048, 0),
    (5, 700, 0),
    (300, 1100, 0),
    (300, 1100, 16),
    (2048, 2048, 0),
    (2048, 2048, 64),
    (8192, 2048, 0),
    (8192, 2048, 8),
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output")
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()
    device = torch.device("cuda", args.device)
    torch.cuda.set_device(device)
    tensors = {}
    for index, (rows, longest, ties) in enumerate(CASES):
        generator = torch.Generator(device=device).manual_seed(index)
        # Causal prefill: row r of the chunk sees ceil-ish (r+1)*longest/rows
        # compressed keys (0 for the first rows of a short prompt).
        lens = ((torch.arange(rows, device=device) + 1) * longest // rows).to(torch.int32)
        width = (longest + PAGE - 1) // PAGE * PAGE
        scores = torch.randn(rows, width, device=device, generator=generator)
        if ties:
            scores = torch.round(scores * ties / 4) / ties
        columns = torch.arange(width, device=device)
        scores = scores.masked_fill(columns[None, :] >= lens[:, None], float("-inf"))
        pages = width // PAGE
        page_table = torch.stack([
            torch.randperm(pages * 4, device=device, generator=generator)[:pages]
            for _ in range(rows)]).to(torch.int32)
        page_indices = torch.empty(rows, 512, dtype=torch.int32, device=device)
        raw_indices = torch.empty_like(page_indices)
        plan = plan_topk_v2(lens)
        topk_transform_paged_v2(scores, lens, page_table, page_indices, PAGE, plan, raw_indices)
        torch.cuda.synchronize()
        prefix = f"case{index}."
        tensors[prefix + "scores"] = scores.cpu()
        tensors[prefix + "lens"] = lens.cpu()
        tensors[prefix + "page_table"] = page_table.cpu()
        tensors[prefix + "page_indices"] = page_indices.cpu()
        tensors[prefix + "raw_indices"] = raw_indices.cpu()
    save_file(tensors, args.output)
    print(f"wrote {len(CASES)} cases to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
