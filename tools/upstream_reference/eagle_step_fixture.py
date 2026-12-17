#!/usr/bin/env python3
"""Greedy EAGLE chain step reference (sample, accept, commit) at widths 2-4.

  eagle_step_fixture.py <out.safetensors> [--device N]

Runs SGLang's top-k-1 EAGLE v2 verify path on seeded inputs, for
--speculative-num-steps 1, 2 and 3 (verify widths 2, 3 and 4):
build_chain_tree (verify tokens, positions and retrieve tensors), torch.argmax
over the target logits (eagle_sample's greedy branch), verify_tree_greedy_func
(acceptance) and prepare_verify_commit_outputs (the committed lengths, the
next bonus tokens, the last accepted and interval-crossing steps of the
recurrent-state commit, and the draft-extend select rows and input ids). Every
case stores its inputs under
case<i>.{width,interval,seq_lens,bonus,drafts,logits} and the reference
outputs under case<i>.{tokens,positions,predict,accept_lens,new_seq_lens,
next_bonus,last_steps,track_steps,select,ids}. Acceptance lengths cover full,
partial and zero acceptance; some target rows hold exact logit ties.
qvac_grid_eagle_step_smoke replays the cases through the shared EagleWorker.
"""

from __future__ import annotations

import argparse
import os

import torch
from safetensors.torch import save_file

from sglang.kernels.ops.speculative.eagle import (
    build_chain_tree,
    prepare_verify_commit_outputs,
)
from sglang.kernels.ops.speculative.spec_tree import verify_tree_greedy_func
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[2] / "tools"))
from sglang_commit import SGLANG_COMMIT  # noqa: E402

VOCAB = 96


def case_inputs(generator, width, bs, interval, device):
    seq_lens = torch.randint(5, 200, (bs,), generator=generator)
    if interval:
        # Put some rows just below a track boundary so the commit crosses it.
        seq_lens[: (bs + 1) // 2] = (seq_lens[: (bs + 1) // 2] // interval + 1) * interval - 1
    bonus = torch.randint(0, VOCAB, (bs,), generator=generator)
    drafts = torch.randint(0, VOCAB, (bs, width - 1), generator=generator)
    logits = torch.randn((bs * width, VOCAB), generator=generator, dtype=torch.float32)
    candidates = torch.cat([bonus.unsqueeze(1), drafts], 1)
    for row in range(bs):
        # Accept `accepted` drafts: the target predicts each next candidate,
        # then a different token at the first rejected position.
        accepted = (row + width) % width if row < width else int(
            torch.randint(0, width, (1,), generator=generator))
        for step in range(width):
            index = row * width + step
            if step < accepted:
                token = int(candidates[row, step + 1])
            elif step < width - 1:
                token = (int(candidates[row, step + 1]) + 1 +
                         int(torch.randint(0, VOCAB - 1, (1,), generator=generator))) % VOCAB
            else:
                token = int(torch.randint(0, VOCAB, (1,), generator=generator))
            logits[index, token] = 8.0
            if (row + step) % 3 == 0:
                # An exact tie with a later index: argmax keeps the first.
                logits[index, (token + 7) % VOCAB if token + 7 < VOCAB else token] = 8.0
    return (seq_lens.to(device), bonus.to(device), drafts.to(device),
            logits.to(device))


def main(sampled=False) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--upstream-revision", default=os.environ.get(
        "QVAC_GRID_TEST_UPSTREAM_REVISION", SGLANG_COMMIT))
    args = parser.parse_args()
    device = torch.device("cuda", args.device)
    torch.cuda.set_device(device)
    generator = torch.Generator().manual_seed(20261031)
    tensors = {}
    case = 0
    for width in (2, 3, 4):
        for bs in (1, 3, 8, 13):
            for interval in (0, 4, 64):
                seq_lens, bonus, drafts, logits = case_inputs(
                    generator, width, bs, interval, device)
                (_, positions, retrieve_index, retrieve_next_token,
                 retrieve_next_sibling, tokens) = build_chain_tree(
                     bonus, drafts, seq_lens)[:6]
                target_predict = torch.argmax(logits, dim=-1).reshape(bs, width)
                predict = torch.zeros((bs * width,), dtype=torch.int32, device=device)
                accept_index = torch.full((bs, width), -1, dtype=torch.int32,
                                          device=device)
                accepted = torch.empty((bs,), dtype=torch.int32, device=device)
                parameters = {}
                if sampled:
                    from types import SimpleNamespace
                    from sglang.srt.sampling.sampling_batch_info import _top_k_flags
                    from sglang.srt.speculative.eagle_utils import (
                        _apply_joint_top_k_top_p, _seeded_verify_coins)
                    from sglang.kernels.ops.speculative.verify_sampling import tree_speculative_sampling_target_only
                    from sglang.kernels.ops.sampling import softmax as sampling_softmax
                    # srt.layers.sampling_renorm resolves to these platform kernels at
                    # TP1 without deterministic inference.
                    from sglang.kernels.ops.sampling.renorm import top_k_renorm_prob, top_p_renorm_prob
                    logits = logits * 0.2
                    temperatures = torch.tensor([1.0 if (r % 3 == 0 and bs > 1) else 0.7 + 0.1 * (r % 3)
                                                 for r in range(bs)], device=device)
                    top_ks = torch.tensor([1 if (r % 3 == 0 and bs > 1) else (7 if r % 3 == 1 else 1 << 30)
                                           for r in range(bs)], dtype=torch.int32, device=device)
                    top_ps = torch.tensor([1.0 if (r % 3 == 0 and bs > 1) else 0.85 for r in range(bs)], device=device)
                    seeds = torch.arange(bs, dtype=torch.int64, device=device) + 42 + case
                    bias = torch.zeros((bs, VOCAB), device=device)
                    for r in range(bs):
                        bias[r, (r * 11 + 3) % VOCAB] = 2.0
                    processed = logits + bias.repeat_interleave(width, 0)
                    # eagle_sample's sampled branch: temperature softmax, then
                    # _apply_joint_top_k_top_p (top-p on the original distribution,
                    # then top-k) under the batch's SamplingBatchInfo flags.
                    # SamplingBatchInfo.temperatures is [bs, 1].
                    probs = sampling_softmax(processed, temperatures=temperatures.view(-1, 1),
                                             rows_per_request=width)
                    info = SimpleNamespace(
                        top_ks=top_ks, top_ps=top_ps,
                        need_top_p_sampling=bool((top_ps != 1.0).any()),
                        need_top_k_sampling=_top_k_flags(top_ks.tolist())["need_top_k_sampling"])
                    probs = _apply_joint_top_k_top_p(probs, info, width, top_k_renorm_prob,
                                                     top_p_renorm_prob)
                    coins, final = _seeded_verify_coins(sampling_seed=seeds.to(torch.uint64),
                        seq_lens=seq_lens, draft_token_num=width, device=device)
                    tree_speculative_sampling_target_only(
                        predicts=predict, accept_index=accept_index, accept_token_num=accepted,
                        candidates=tokens.reshape(bs, width), retrive_index=retrieve_index,
                        retrive_next_token=retrieve_next_token, retrive_next_sibling=retrieve_next_sibling,
                        uniform_samples=coins, uniform_samples_for_final_sampling=final,
                        target_probs=probs.view(bs, width, VOCAB),
                        draft_probs=torch.zeros((bs, width, VOCAB), device=device),
                        threshold_single=1.0, threshold_acc=1.0, deterministic=True)
                    parameters = dict(temperatures=temperatures, top_ks=top_ks, top_ps=top_ps, seeds=seeds, bias=bias)
                    logprobs = torch.log_softmax(processed / temperatures.repeat_interleave(width).view(-1, 1), -1)
                    parameters["logprobs"] = logprobs.gather(1, predict.long().view(-1, 1)).view(bs, width)
                    parameters["top_values"], parameters["top_indices"] = logprobs.topk(3, -1)
                else:
                    verify_tree_greedy_func(
                        predicts=predict, accept_index=accept_index,
                        accept_token_num=accepted,
                        candidates=tokens.reshape(bs, width),
                        retrieve_index=retrieve_index,
                        retrieve_next_token=retrieve_next_token,
                        retrieve_next_sibling=retrieve_next_sibling,
                        target_predict=target_predict)
                accept_lens = accepted + 1
                new_seq_lens, next_bonus, (last_steps, track_steps), (
                    _, select, ids) = prepare_verify_commit_outputs(
                        predict, accept_index, accept_lens, seq_lens,
                        num_draft_tokens=width, mamba_track_interval=interval)
                prefix = f"case{case}."
                outputs = dict(
                    width=torch.tensor([width]), interval=torch.tensor([interval]),
                    seq_lens=seq_lens, bonus=bonus, drafts=drafts, logits=logits,
                    tokens=tokens, positions=positions, predict=predict,
                    accept_lens=accept_lens, new_seq_lens=new_seq_lens,
                    next_bonus=next_bonus, last_steps=last_steps,
                    track_steps=(track_steps if track_steps is not None
                                 else torch.full_like(last_steps, -2)),
                    select=select, ids=ids)
                outputs.update(parameters)
                for name, value in outputs.items():
                    value = value.cpu().contiguous()
                    if value.dtype != torch.float32:
                        value = value.to(torch.int64)
                    tensors[prefix + name] = value
                case += 1
    save_file(tensors, args.output, metadata={
        "upstream": args.upstream_revision, "cases": str(case)})
    print(f"eagle_step_fixture cases={case}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
