#!/usr/bin/env python3
"""Differential inputs/outputs from SGLang's DSpark Markov draft block.

Run in the reference environment on one GPU. Each case runs the real
draft_markov_block twice in a row (the DraftNoise offset advances in between)
with the real DSparkV4MarkovHead, MarkovSampleStep and DraftNoise, as one rank
(rank 0) of a TP group whose other ranks' vocabulary shards are emulated in
the vocabulary gather (each rank's step logits are fp32(base) + fp32(bias), the
partial kernel's own sum at step dtype float32). The tp_sync broadcast is the
identity on rank 0. No native implementation is used as the oracle.
"""
import argparse
import hashlib
import zlib
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import save_file

import sglang.kernels.ops.speculative.dspark.markov_sample as markov_sample
import sglang.srt.speculative.dspark_components.dspark_draft as dspark_draft
from sglang.srt.models.deepseek_v4_dspark import DSparkV4MarkovHead, MarkovW2ShardGeometry
from sglang.srt.models.dspark import VocabShard
from sglang.srt.runtime_context import get_parallel
import sys
sys.path.append(str(Path(__file__).resolve().parents[2] / "tools"))
from sglang_commit import SGLANG_COMMIT  # noqa: E402

PIN = SGLANG_COMMIT
SOURCES = {
    markov_sample: 'bbc4a55ed0e8ed36288a4679423bc156252d5a42440ba565735cf8a78d020920',
    dspark_draft: '04c13c5eb52b7db15f87e6f45f04784ad710d07c47d9f14bda0227e92f442a24',
}
VOCAB = 129280  # DeepSeek-V4-Flash
GAMMA = 5       # dspark_block_size
RANK = 64       # markov rank (the checkpoint's is 256; the GEMV width is not under test)
SEED = 1234


class _Identity:
    def sync(self, site, tensor):
        return tensor


class _EmulatedGather:
    """VocabGather.__call__ for rank 0: the other ranks' step logits from the
    same step's inputs, side by side."""

    def __init__(self, head, w2, bases, world):
        self.head, self.w2, self.bases, self.world = head, w2, bases, world
        self.prev = None
        self.step = -1

    def __call__(self, local):
        width = local.shape[1]
        parts = [local]
        latent = self.head.get_prev_embeddings(self.prev)
        for rank in range(1, self.world):
            bias = F.linear(latent, self.w2[rank * width:(rank + 1) * width])
            parts.append(self.bases[rank][:, self.step].float() + bias.float())
        return torch.cat(parts, dim=1)

    def gather_stacked(self, local):
        raise AssertionError('the step logits are kept: no stacked gather')


def run_case(tensors, name, w1, w2, *, world, batch, temperatures, offset, tie=False, nan=False):
    local = VOCAB // world
    gen = torch.Generator(device='cuda').manual_seed(zlib.crc32(name.encode()))
    head = DSparkV4MarkovHead(vocab_size=VOCAB, markov_rank=RANK).cuda()
    bases = [(2 * torch.randn((batch * GAMMA, local), generator=gen, device='cuda')).to(torch.bfloat16)
             .view(batch, GAMMA, local) for _ in range(world)]
    anchors = torch.randint(0, VOCAB, (batch,), generator=gen, device='cuda')
    if tie:
        # Every value 0 on row 0: the lowest index (token 0) wins each step.
        anchors[0] = 0  # markov_w1 row 0 is zero
        for base in bases:
            base[0].zero_()
    if nan:
        # A NaN in another rank's shard wins step 0 of the last row.
        bases[world - 1][batch - 1, 0, 777] = float('nan')
    with torch.no_grad():
        head.markov_w1.weight.copy_(w1)
        head.markov_w2.weight.copy_(w2)
    head._tp_shard = MarkovW2ShardGeometry(
        tp_size=world, org_vocab_start=0, org_vocab_end=local,
        num_embeddings_per_partition=local, num_embeddings_padded=VOCAB)
    gather = None
    if world > 1:
        gather = _EmulatedGather(head, w2, bases, world)
        head.vocab_shard = VocabShard(start=0, width=local, gather=gather)
        step_bias = head.step_bias

        def recording_step_bias(prev_tokens, *, hidden_states, state):
            gather.prev = prev_tokens
            gather.step += 1
            return step_bias(prev_tokens, hidden_states=hidden_states, state=state)

        head.step_bias = recording_step_bias
    noise = dspark_draft.DraftNoise(
        key=dspark_draft.draft_noise_key(SEED),
        offset=torch.tensor([offset], dtype=torch.int64, device='cuda'))
    step_temperatures = torch.tensor(temperatures, dtype=torch.float32, device='cuda')
    prefix = name + '.'
    tensors.update({
        prefix + 'anchors': anchors,
        prefix + 'step_temperatures': step_temperatures,
        prefix + 'offset': noise.offset.clone(),
        prefix + 'meta': torch.tensor([world, batch, GAMMA, SEED, noise.key], dtype=torch.int64),
    })
    for rank, base in enumerate(bases):
        tensors[prefix + f'base{rank}'] = base.reshape(batch * GAMMA, local)
    for block in range(2):
        if gather is not None:
            gather.step = -1
        logits_out = torch.empty((batch, GAMMA, VOCAB), dtype=torch.float32, device='cuda')
        tokens, kept = dspark_draft.draft_markov_block(
            markov_head=head, base_logits=bases[0], anchor_tokens=anchors, draft_hidden=None,
            step_temperatures=step_temperatures, noise=noise, tp_sync=_Identity(),
            logits_out=logits_out, greedy_draft=False, sharded_accept=False)
        assert kept is logits_out
        tensors[prefix + f'block{block}.tokens'] = tokens
        tensors[prefix + f'block{block}.offset'] = noise.offset.clone()
        tensors[prefix + f'block{block}.step_logits'] = logits_out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output')
    p.add_argument('--device', type=int, default=0)
    a = p.parse_args()
    for module, expected in SOURCES.items():
        digest = hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()
        if digest != expected:
            raise RuntimeError(f'{module.__name__} differs from {PIN}: {digest}')
    torch.cuda.set_device(a.device)
    torch.set_default_dtype(torch.bfloat16)
    tensors = {}
    gen = torch.Generator(device='cuda').manual_seed(SEED)
    w1 = torch.randn((VOCAB, RANK), generator=gen, device='cuda').to(torch.bfloat16)
    w1[0].zero_()  # the tie case's anchor
    w2 = (torch.randn((VOCAB, RANK), generator=gen, device='cuda') / RANK ** 0.5).to(torch.bfloat16)
    tensors.update({'w1': w1, 'w2': w2})
    # markov_w1 is a VocabParallelEmbedding without TP; its symmetric-memory
    # context still reads the (absent) TP group.
    with torch.inference_mode(), get_parallel().override(tp_group=None):
        run_case(tensors, 'greedy1', w1, w2, world=4, batch=1, temperatures=[0.0], offset=0)
        run_case(tensors, 'sampled1', w1, w2, world=4, batch=1, temperatures=[0.7], offset=5)
        run_case(tensors, 'mixed3', w1, w2, world=4, batch=3, temperatures=[0.0, 1.0, 0.3], offset=123)
        run_case(tensors, 'mixed8', w1, w2, world=4, batch=8,
                 temperatures=[0.0, 0.7, 1.0, 1.3, 0.0, 0.5, 2.0, 1e-5], offset=2 ** 32 + 7)
        run_case(tensors, 'ties2', w1, w2, world=4, batch=2, temperatures=[0.0, 0.0], offset=1, tie=True, nan=True)
        run_case(tensors, 'whole2', w1, w2, world=1, batch=2, temperatures=[0.0, 0.9], offset=3)
    save_file({k: v.contiguous().cpu().clone() for k, v in tensors.items()}, a.output,
              metadata={'upstream_revision': PIN})
    print(f'wrote {len(tensors)} tensors')


if __name__ == '__main__':
    main()
