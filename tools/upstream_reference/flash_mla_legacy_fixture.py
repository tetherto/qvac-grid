#!/usr/bin/env python3
"""FlashMLA sparse decode and prefill reference from sgl-flash-mla's legacy kernels.

  flash_mla_legacy_fixture.py <out.safetensors> [--device N]

The SM90 DeepSeek V4 decode, target verify and DSpark
draft attention call flash_mla_interface.flash_mla_with_kvcache and its
sparse prefill flash_mla_sparse_fwd, both with use_legacy=True: the
sgl-flash-mla 1.0.0 wheel's `_C_legacy` build (torch.ops.flash_mla_legacy).
This runs them, through SGLang's own interface, on seeded DeepSeek V4
inputs and saves inputs and outputs:

- decode<i>.*: q [b, 1, 64, 512] bf16, the V4 SWA cache (584-byte tokens,
  page 256: per page 256 x 576 bytes of fp8 nope + bf16 rope, then 256 x 8
  ue8m0 scale bytes, padded to a multiple of 576) as a byte page buffer,
  its indices / lengths, an optional extra (compressed) cache with its own
  indices / lengths, the padded attention sink; out and lse.
- prefill<i>.*: q [s_q, 64, 512] bf16, a bf16 kv [s_kv, 1, 512], indices
  [s_q, 1, topk] with -1 holes, topk_length, the sink; out (and the base-2
  lse); plus out_permuted, the output with every row's valid indices in a
  different order (the C4 top-k v2 order is not deterministic).

The native qvac_grid_flash_mla_legacy_smoke must reproduce out and lse bit
for bit with FlashMlaAot.
"""

from __future__ import annotations

import argparse
import math

import torch
from safetensors.torch import save_file

from sglang.kernels.ops.attention import flash_mla_interface

HEADS, DIM = 64, 512
NOPE, ROPE_BYTES, SCALES = 448, 128, 8
TOKEN_BYTES = NOPE + ROPE_BYTES + SCALES  # 584


def v4_pages(num_pages: int, page: int, device, generator) -> torch.Tensor:
    """A V4 paged cache as [num_pages, padded bytes] uint8 with finite values."""
    data = page * (NOPE + ROPE_BYTES)
    padded = math.ceil(page * TOKEN_BYTES / 576) * 576
    pages = torch.zeros(num_pages, padded, dtype=torch.uint8, device=device)
    tokens = pages[:, :data].view(num_pages, page, NOPE + ROPE_BYTES)
    nope = (torch.randn(num_pages, page, NOPE, device=device, generator=generator) * 2).to(
        torch.float8_e4m3fn)
    tokens[..., :NOPE] = nope.view(torch.uint8)
    rope = torch.randn(num_pages, page, ROPE_BYTES // 2, device=device,
                       generator=generator).to(torch.bfloat16)
    tokens[..., NOPE:] = rope.view(torch.uint8)
    scales = pages[:, data:data + page * SCALES].view(num_pages, page, SCALES)
    scales[..., :7] = torch.randint(120, 128, (num_pages, page, 7), device=device,
                                    generator=generator, dtype=torch.int32).to(torch.uint8)
    return pages


def cache_view(pages: torch.Tensor, page: int) -> torch.Tensor:
    # As the backend (and native) hands the pool to FlashMLA.
    return pages.narrow(1, 0, page * TOKEN_BYTES).view(pages.size(0), page, 1, TOKEN_BYTES)


def random_indices(rows: int, topk: int, tokens: int, lengths: torch.Tensor, device,
                   generator) -> torch.Tensor:
    indices = torch.randint(0, tokens, (rows, topk), device=device, generator=generator,
                            dtype=torch.int32)
    holes = torch.rand(rows, topk, device=device, generator=generator) < 0.05
    indices = indices.masked_fill(holes, -1)
    columns = torch.arange(topk, device=device)
    return indices.masked_fill(columns[None] >= lengths[:, None], -1)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output")
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()
    device = torch.device("cuda", args.device)
    torch.cuda.set_device(device)
    scale = 1.0 / math.sqrt(DIM)
    tensors = {}
    # (query tokens, swa topk, extra page size or 0, extra topk). DeepSeek V4
    # decodes, verifies and drafts every query token as its own batch row
    # (s_q 1): 8 x 6 is a DSpark verify at batch 8.
    decode_cases = ((1, 128, 0, 0), (4, 128, 64, 512), (8, 128, 16, 128),
                    (12, 128, 64, 512), (48, 128, 64, 512))
    for index, (batch, topk, extra_page, extra_topk) in enumerate(decode_cases):
        g = torch.Generator(device=device).manual_seed(100 + index)
        s_q = 1
        rows = batch
        q = torch.randn(batch, s_q, HEADS, DIM, device=device, generator=g).to(torch.bfloat16)
        swa = v4_pages(6, 256, device, g)
        lengths = torch.randint(1, topk + 1, (rows,), device=device, generator=g,
                                dtype=torch.int32)
        indices = random_indices(rows, topk, 6 * 256, lengths, device, g)
        sink = torch.randn(HEADS, device=device, generator=g)
        prefix = f"decode{index}."
        extra = {}
        if extra_page:
            extra_pages = v4_pages(40, extra_page, device, g)
            extra_lengths = torch.randint(0, extra_topk + 1, (rows,), device=device,
                                          generator=g, dtype=torch.int32)
            extra_indices = random_indices(rows, extra_topk, 40 * extra_page, extra_lengths,
                                           device, g)
            extra = dict(extra_k_cache=cache_view(extra_pages, extra_page),
                         extra_indices_in_kvcache=extra_indices.view(batch, s_q, extra_topk),
                         extra_topk_length=extra_lengths)
            tensors[prefix + "extra_pages"] = extra_pages.cpu()
            tensors[prefix + "extra_indices"] = extra_indices.view(batch, s_q, extra_topk).cpu()
            tensors[prefix + "extra_lengths"] = extra_lengths.cpu()
            tensors[prefix + "extra_page"] = torch.tensor([extra_page], dtype=torch.int32)
        swa_lengths = lengths
        out, lse = flash_mla_interface.flash_mla_with_kvcache(
            q=q, k_cache=cache_view(swa, 256), block_table=None, cache_seqlens=None,
            head_dim_v=DIM, tile_scheduler_metadata=flash_mla_interface.get_mla_metadata()[0],
            softmax_scale=scale, is_fp8_kvcache=True,
            indices=indices.view(batch, s_q, topk), topk_length=swa_lengths,
            attn_sink=sink, **extra)
        torch.cuda.synchronize()
        tensors[prefix + "q"] = q.cpu()
        tensors[prefix + "pages"] = swa.cpu()
        tensors[prefix + "indices"] = indices.view(batch, s_q, topk).cpu()
        tensors[prefix + "lengths"] = swa_lengths.cpu()
        tensors[prefix + "sink"] = sink.cpu()
        tensors[prefix + "out"] = out.cpu()
        tensors[prefix + "lse"] = lse.cpu()
    # (query rows, kv rows, topk): SWA 128 + C4 512, SWA + C128, long prompts.
    prefill_cases = ((1, 200, 128), (64, 1500, 640), (300, 4000, 640), (257, 3000, 256),
                     (2048, 9000, 640))
    for index, (s_q, s_kv, topk) in enumerate(prefill_cases):
        g = torch.Generator(device=device).manual_seed(200 + index)
        q = torch.randn(s_q, HEADS, DIM, device=device, generator=g).to(torch.bfloat16)
        kv = torch.randn(s_kv, 1, DIM, device=device, generator=g).to(torch.bfloat16)
        lengths = torch.randint(1, topk + 1, (s_q,), device=device, generator=g,
                                dtype=torch.int32)
        indices = random_indices(s_q, topk, s_kv, lengths, device, g).unsqueeze(1)
        sink = torch.randn(HEADS, device=device, generator=g)
        out, max_logits, lse = flash_mla_interface.flash_mla_sparse_fwd(
            q=q, kv=kv, indices=indices, sm_scale=scale, d_v=DIM, attn_sink=sink,
            topk_length=lengths)
        # Every row's first topk_length entries, in another order.
        order = torch.rand(s_q, topk, device=device, generator=g)
        order = order.masked_fill(torch.arange(topk, device=device)[None] >= lengths[:, None],
                                  2.0)
        permuted = indices.squeeze(1).gather(1, order.argsort(1)).unsqueeze(1).contiguous()
        out_permuted = flash_mla_interface.flash_mla_sparse_fwd(
            q=q, kv=kv, indices=permuted, sm_scale=scale, d_v=DIM, attn_sink=sink,
            topk_length=lengths)[0]
        torch.cuda.synchronize()
        prefix = f"prefill{index}."
        tensors[prefix + "q"] = q.cpu()
        tensors[prefix + "kv"] = kv.cpu()
        tensors[prefix + "indices"] = indices.cpu()
        tensors[prefix + "lengths"] = lengths.cpu()
        tensors[prefix + "sink"] = sink.cpu()
        tensors[prefix + "out"] = out.cpu()
        tensors[prefix + "lse"] = lse.cpu()
        tensors[prefix + "permuted_indices"] = permuted.cpu()
        tensors[prefix + "out_permuted"] = out_permuted.cpu()
    save_file(tensors, args.output)
    print(f"wrote {len(decode_cases)} decode and {len(prefill_cases)} prefill cases to "
          f"{args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
