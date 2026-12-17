#!/usr/bin/env python3
"""Run SGLang's LogitsProcessor on CPU; only TP transport is simulated.

No logits, pruning, normalization or top-k implementation is replaced.
"""
import argparse
import itertools
import json
import os
from types import SimpleNamespace

os.environ["SGLANG_USE_CPU_ENGINE"] = "1"

import torch
from safetensors.torch import save_file
from sglang.srt.layers.logits_processor import LogitsMetadata, LogitsProcessor
from sglang.srt.model_executor.forward_batch_info import ForwardMode, CaptureHiddenMode
from sglang.srt.runtime_context import publish, get_parallel
from sglang.srt.server_args import ServerArgs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    # Publish ordinary CPU runtime defaults without downloading a checkpoint.
    with open(os.path.join(args.out, 'config.json'), 'w') as f:
        json.dump(dict(model_type='llama', architectures=['LlamaForCausalLM'],
                       hidden_size=16, num_attention_heads=2, num_hidden_layers=1,
                       intermediate_size=32, vocab_size=61), f)
    publish(ServerArgs(model_path=args.out, device='cpu'), role='test')
    torch.set_num_threads(1)
    gen = torch.Generator().manual_seed(417)
    tensors, cases = {}, []
    for mode, vocab, tp, chunk, transform, dtype in itertools.product(
            ['extend', 'logprob', 'empty_logprob', 'decode', 'verify', 'draft', 'idle'],
            [61, 128], [1, 2, 4], [1, 3, 2048], [False, True], [torch.float32, torch.bfloat16]):
        idx = str(len(cases))
        lens = [4, 5, 6]
        starts = [0, 5, 3] if mode == 'logprob' else lens
        tops = [2, 12, 10]
        n = 15 if mode in ('extend', 'logprob', 'empty_logprob') else (0 if mode == 'idle' else 3)
        hidden = torch.randn(n, 16, generator=gen).to(dtype)
        padded = ((vocab + 64 * tp - 1) // (64 * tp)) * 64 * tp
        weight = torch.randn(padded, 16, generator=gen).to(dtype)
        # Give padded columns large values: trimming is observable.
        weight[vocab:] = 99
        scale, cap = (0.75, 2.0) if transform else (None, None)
        mapping = dict(extend=ForwardMode.EXTEND, logprob=ForwardMode.EXTEND,
                       empty_logprob=ForwardMode.EXTEND, decode=ForwardMode.DECODE,
                       verify=ForwardMode.TARGET_VERIFY, draft=ForwardMode.DRAFT_EXTEND_V2,
                       idle=ForwardMode.IDLE)
        ids = torch.arange(sum(l-s for l, s in zip(lens, starts))) % vocab
        meta = LogitsMetadata(forward_mode=mapping[mode],
            capture_hidden_mode=CaptureHiddenMode.FULL,
            extend_seq_lens=torch.tensor(lens), extend_seq_lens_cpu=lens,
            extend_logprob_start_lens_cpu=starts,
            extend_logprob_pruned_lens_cpu=[l-s for l, s in zip(lens, starts)],
            extend_return_logprob=mode == 'logprob', extend_return_top_logprob=mode == 'logprob',
            top_logprobs_nums=tops, extend_input_logprob_token_ids_gpu=ids)
        with get_parallel().override(tp_size=1, attn_dp_size=1):
            processor = LogitsProcessor(SimpleNamespace(vocab_size=vocab, final_logit_softcapping=cap),
                                        logit_scale=scale)
            processor.input_logprob_processor.logprobs_chunk_size = chunk
            seen = []
            original = processor._compute_lm_head
            def record(h, *a, **kw):
                seen.append(h.clone())
                return original(h, *a, **kw)
            processor._compute_lm_head = record
            # Simulate transport only: project every other rank with the
            # processor's own _compute_lm_head, then concatenate shards like TP
            # all-gather.
            # A full-width CPU GEMM can round BF16 differently from shard GEMMs.
            width = padded // tp
            if tp > 1:
                processor.do_tensor_parallel_all_gather = True
                def gather(first):
                    shards = [first]
                    for rank in range(1, tp):
                        shard = original(seen[-1], SimpleNamespace(
                            weight=weight[rank*width:(rank+1)*width]), None)
                        if scale is not None:
                            shard.mul_(scale)
                        shards.append(shard)
                    return torch.cat(shards, dim=1)
                processor._logits_gatherer = gather
            output = processor(torch.zeros(n, dtype=torch.long), hidden,
                               SimpleNamespace(weight=weight[:width]), meta)
            output.finalize_input_logprobs()
        tensors[idx+'.hidden'] = hidden
        tensors[idx+'.weight'] = weight
        tensors[idx+'.pruned'] = torch.cat(seen)
        tensors[idx+'.logits'] = output.next_token_logits
        tensors[idx+'.captured'] = output.hidden_states.clone()
        if mode == 'logprob':
            tensors[idx+'.logprobs'] = output.input_token_logprobs
            for seq in (0, 2):
                tensors[f'{idx}.top_val.{seq}'] = torch.tensor(output.input_top_logprobs_val[seq])
                tensors[f'{idx}.top_idx.{seq}'] = torch.tensor(output.input_top_logprobs_idx[seq])
        cases.append(dict(id=int(idx), mode=mode, vocab=vocab, tp=tp, chunk=chunk,
                          scale=scale, cap=cap))
    save_file({k:v.contiguous() for k,v in tensors.items()}, os.path.join(args.out, 'tensors.safetensors'))
    with open(os.path.join(args.out, 'model.safetensors.index.json'), 'w') as f:
        json.dump({'weight_map': {k:'tensors.safetensors' for k in tensors}}, f)
    with open(os.path.join(args.out, 'cases.json'), 'w') as f:
        json.dump(cases, f)
    print(f'upstream: {len(cases)} cases')

if __name__ == '__main__':
    main()
