"""Execute SGLang's unchanged DP padding/restoration against the native runner boundary."""
import ast
import hashlib
import json
import itertools
import os
from pathlib import Path
import random
import subprocess
import sys
from types import SimpleNamespace as NS, ModuleType
from enum import IntEnum, auto


def main():
    root = os.environ.get("QVAC_GRID_TEST_UPSTREAM_SOURCE")
    if not root:
        print("SKIP: QVAC_GRID_TEST_UPSTREAM_SOURCE is not set")
        return 77
    srt = Path(root) / "python/sglang/srt"
    hashes = {
        "model_executor/forward_batch_info.py": "365011fc591cebe6fbe8e9fc1536bb7f2614f2819536c17ad6dbd49661f30759",
        "layers/dp_attention.py": "cdd40bddc6709329e0ce1d9583d5c1f6a427744d4a21a2a95742a326ea5f58ea",
        "model_executor/forward_mode.py": "fd163e125055d2e7fe0a88443bd3211035176b17efac00dcd7c3896e41a6e0bc",
    }
    for path, sha in hashes.items():
        if not (srt / path).is_file():
            print("SKIP: missing T source " + path)
            return 77
        assert hashlib.sha256((srt / path).read_bytes()).hexdigest() == sha, path
    try:
        import torch
    except ImportError:
        print("SKIP: CPU torch is unavailable")
        return 77
    torch.set_num_threads(1)
    scope = dict(torch=torch, IntEnum=IntEnum, auto=auto, _USE_ROCM700A_WA=False,
                 _is_cpu=True, _kernel_writes_metadata=lambda _: False,
                 ceil_align=lambda n, a: (n + a - 1) // a * a,
                 _mega_moe_materializes_idle_rank=lambda _: False,
                 _elastic_should_preserve_local_token_counts=lambda **_: False,
                 set_dp_buffer_len_from_batch=lambda _: None,
                 set_is_extend_in_batch=lambda _: None, mambaish_config=lambda _: None)
    def extract(path, names, methods=None):
        source = ast.parse((srt / path).read_text())
        nodes = [n for n in source.body if getattr(n, "name", None) in names]
        if methods:
            for node in nodes:
                node.decorator_list = []
                node.bases = []
                node.body = [n for n in node.body if getattr(n, "name", None) in methods]
        code = ast.unparse(ast.Module(nodes, type_ignores=[]))
        exec(compile("from __future__ import annotations\n" + code, str(srt / path), "exec"), scope)
    extract("model_executor/forward_mode.py", {"ForwardMode"})
    extract("layers/dp_attention.py", {"DpPaddingMode", "_decode_sum_len_fits_custom_all_reduce"})
    extract("model_executor/forward_batch_info.py", {"ForwardBatch"}, {
        "prepare_mlp_sync_batch", "post_forward_mlp_sync_batch", "_pad_inputs_to_size", "_pad_tensor_to_size", "logical_forward_mode"})
    # Only the off-path TBO/backend services are stubbed; row preparation,
    # padding policy, tensor mutations and output slicing are the reference
    # methods themselves.
    tbo = ModuleType("sglang.srt.batch_overlap.two_batch_overlap")
    tbo.TboForwardBatchPreparer = NS(prepare=lambda **_: None)
    sys.modules[tbo.__name__] = tbo
    moe = ModuleType("sglang.srt.layers.moe.utils")
    sys.modules[moe.__name__] = moe
    class Custom:
        disabled = False
    scope["CustomAllReduceV2"] = Custom
    class Batch(scope["ForwardBatch"]):
        def __getattr__(self, _):
            return None
    Mode = scope["ForwardMode"]
    def values(t):
        return None if t is None else t.long().flatten().tolist()
    def snapshot(b):
        return dict(mode=int(b.forward_mode), logical_mode=int(b.logical_forward_mode), bs=b.batch_size, sum=b.seq_lens_sum,
                    buffer=b.global_dp_buffer_len, padding=int(b.dp_padding_mode),
                    counts=b.global_num_tokens_cpu, logprobs=b.global_num_tokens_for_logprob_cpu,
                    ids=values(b.input_ids), positions=values(b.positions),
                    slots=values(b.req_pool_indices), lengths=values(b.seq_lens),
                    cpu_lengths=values(b.seq_lens_cpu), cpu_slots=values(b.req_pool_indices_cpu),
                    cache=values(b.out_cache_loc), embeds=values(b.input_embeds),
                    mrope=values(b.mrope_positions), extend=values(b.extend_seq_lens),
                    prefix=values(b.extend_prefix_lens), track=values(b.mamba_track_mask),
                    count_gpu=values(b.global_num_tokens_gpu))
    inputs, expected = [], []
    rng = random.Random(1187)
    topologies = ((1, 1), (4, 1), (2, 2), (4, 2), (4, 4), (8, 2), (8, 4), (8, 8))
    for (tp, dp), prefill in itertools.product(topologies, range(8)):
        for case in range(60):
            counts = [rng.randrange(0, 24) for _ in range(dp)]
            if case % 4 == 0: counts[0] = 0
            if not any(counts): counts[-1] = 1
            rank = case % tp
            slot = rank // (tp // dp)
            n = counts[slot]
            mode = 4 if n == 0 else (1, 2, 3)[case % 3]
            hybrid, force = case % 5 == 0, case % 11 == 0
            extend = mode in (1, 3) or case % 2 == 0
            capacity = (0, 1024, 65536)[case % 3]
            buckets = ([], [8, 16, 32], [8, 16, 32], [8, 16, 32],
                       [2, 4], [32, 8, 16], [24], [])[prefill]
            vote = prefill not in (0, 2)
            sum_len = prefill == 3
            test = dict(prefill_buckets=buckets, prefill_vote=vote, prefill_sum_len=sum_len, tp=tp, dp=dp, rank=rank, mode=mode, hybrid=hybrid, force=force,
                        counts=counts, capacity=capacity, extend_in_batch=extend)
            comm = Custom(); comm.max_size = capacity; comm.disabled = capacity == 0
            scope["dp_gather_width"] = lambda: dp
            scope["dp_slot_in"] = lambda rows: 0 if len(rows) == 1 else slot
            scope["get_parallel"] = lambda: NS(attn_tp_size=tp // dp, tp_group=NS(ca_comm=comm))
            scope["get_flags"] = lambda: NS(dp=NS(max_len_with_idle=hybrid, buffer_hidden_size=128,
                                                  buffer_dtype=torch.bfloat16))
            scope["get_spec"] = lambda: NS(speculative_algorithm=None)
            scope["get_exec"] = lambda: NS(graph=NS(cuda_graph_config=NS(prefill=NS(bs=buckets))))
            scope["prefill_graph_tolerates_sum_len"] = lambda: sum_len
            scope["envs"] = NS(SGLANG_DEEPEP_V2_FORCE_MAX_LEN=NS(get=lambda: False))
            moe.get_moe_a2a_backend = lambda: NS(is_pplx=lambda: force, is_deepep_v2=lambda: False,
                                               is_none=lambda: not force)
            b = Batch()
            bs = n if mode == 2 else 0 if mode == 4 else 1
            b.batch_size, b.forward_mode, b.is_extend_in_batch = bs, Mode(mode), extend
            b.can_run_dp_prefill_cuda_graph = vote
            b.input_ids = torch.arange(n) + 10
            b.positions = torch.arange(n)
            b.input_embeds = torch.arange(n * 2, dtype=torch.float).reshape(n, 2)
            b.mrope_positions = torch.arange(n * 3).reshape(3, n)
            b.req_pool_indices = torch.arange(bs) + 1
            b.req_pool_indices_cpu = b.req_pool_indices.clone()
            b.seq_lens = torch.full((bs,), 5, dtype=torch.int64)
            b.seq_lens_cpu, b.orig_seq_lens = b.seq_lens.clone(), b.seq_lens.clone()
            b.seq_lens_sum = bs * 5
            b.out_cache_loc = torch.arange(n) + 20
            b.mamba_track_mask = torch.ones(bs, dtype=torch.bool)
            b.global_num_tokens_cpu = list(counts)
            b.global_num_tokens_for_logprob_cpu = list(counts)
            b.global_num_tokens_gpu = torch.tensor(counts)
            if mode in (1, 3):
                b.extend_num_tokens = n
                b.extend_seq_lens = torch.full((bs,), n, dtype=torch.int32)
                b.extend_prefix_lens = torch.full((bs,), 2, dtype=torch.int32)
                b.extend_seq_lens_cpu, b.extend_prefix_lens_cpu = [n] * bs, [2] * bs
                b.extend_logprob_start_lens_cpu = [0] * bs
            runner = NS(attn_tp_sequence_sharded=lambda _: True, is_draft_worker=False,
                        model_config=None, attn_backend=NS(get_cpu_graph_seq_len_fill_value=lambda: 1,
                                                         late_layer_num_tokens=lambda _: None))
            b.prepare_mlp_sync_batch(runner)
            before = snapshot(b)
            output = NS(next_token_logits=b.input_ids.reshape(-1, 1), hidden_states=b.input_embeds,
                        mm_input_embeds=None, last_hidden_states=None)
            b.post_forward_mlp_sync_batch(output)
            inputs.append(test)
            expected.append(dict(before=before, after=snapshot(b), logits=values(output.next_token_logits),
                                 hidden=values(output.hidden_states)))
    # DFLASH target verify (DFlashVerifyInput: uniform block width): busy
    # shards pad to tokens / width requests; an idle shard of a hybrid-SSM
    # target runs TARGET_VERIFY over padding rows (MAX_LEN) or none
    # (SUM_LEN). Counts arrive scaled by the width (init_mlp_sync_metadata).
    scope["SpecInputType"] = NS(EAGLE_DRAFT_EXTEND=object())
    spec_cases = 0
    for (tp, dp), case in itertools.product(topologies, range(48)):
        width = (8, 8, 4)[case % 3]
        requests = [rng.randrange(0, 6) for _ in range(dp)]
        if case % 4 == 0: requests[0] = 0
        if not any(requests): requests[-1] = 1
        counts = [r * width for r in requests]
        rank = case % tp
        slot = rank // (tp // dp)
        n = counts[slot]
        mode = int(Mode.TARGET_VERIFY) if n else int(Mode.IDLE)
        hybrid, hybrid_ssm, force = case % 3 == 0, case % 2 == 0, case % 13 == 0
        capacity = (0, 1024, 65536)[case % 3]
        test = dict(tp=tp, dp=dp, rank=rank, mode=mode, hybrid=hybrid, force=force, counts=counts,
                    capacity=capacity, extend_in_batch=False, spec_width=width, hybrid_ssm=hybrid_ssm)
        comm = Custom(); comm.max_size = capacity; comm.disabled = capacity == 0
        scope["dp_gather_width"] = lambda: dp
        scope["dp_slot_in"] = lambda rows: 0 if len(rows) == 1 else slot
        scope["get_parallel"] = lambda: NS(attn_tp_size=tp // dp, tp_group=NS(ca_comm=comm))
        scope["get_flags"] = lambda: NS(dp=NS(max_len_with_idle=hybrid, buffer_hidden_size=128,
                                              buffer_dtype=torch.bfloat16))
        scope["get_spec"] = lambda: NS(speculative_algorithm="DFLASH")
        scope["get_exec"] = lambda: NS(graph=NS(cuda_graph_config=NS(prefill=NS(bs=[]))))
        scope["prefill_graph_tolerates_sum_len"] = lambda: False
        scope["mambaish_config"] = lambda _: object() if hybrid_ssm else None
        moe.get_moe_a2a_backend = lambda: NS(is_pplx=lambda: force, is_deepep_v2=lambda: False,
                                           is_none=lambda: not force)
        b = Batch()
        bs = n // width
        b.batch_size, b.forward_mode, b.is_extend_in_batch = bs, Mode(mode), False
        b.can_run_dp_prefill_cuda_graph = False
        b.spec_info = NS(num_tokens_per_req=width, num_tokens_for_logprob_per_req=width,
                         is_draft_input=lambda: False, spec_input_type=None)
        b.input_ids = torch.arange(n) + 10
        b.positions = torch.arange(n)
        b.input_embeds = torch.arange(n * 2, dtype=torch.float).reshape(n, 2)
        b.req_pool_indices = torch.arange(bs) + 1
        b.req_pool_indices_cpu = b.req_pool_indices.clone()
        b.seq_lens = torch.full((bs,), 5, dtype=torch.int64)
        b.seq_lens_cpu, b.orig_seq_lens = b.seq_lens.clone(), b.seq_lens.clone()
        b.seq_lens_sum = bs * 5
        b.out_cache_loc = torch.arange(n) + 20
        b.mamba_track_mask = torch.ones(bs, dtype=torch.bool)
        b.global_num_tokens_cpu = list(counts)
        b.global_num_tokens_for_logprob_cpu = list(counts)
        b.global_num_tokens_gpu = torch.tensor(counts)
        runner = NS(attn_tp_sequence_sharded=lambda _: True, is_draft_worker=False,
                    model_config=None, attn_backend=NS(get_cpu_graph_seq_len_fill_value=lambda: 1,
                                                     late_layer_num_tokens=lambda _: None))
        b.prepare_mlp_sync_batch(runner)
        before = snapshot(b)
        output = NS(next_token_logits=b.input_ids.reshape(-1, 1), hidden_states=b.input_embeds,
                    mm_input_embeds=None, last_hidden_states=None)
        b.post_forward_mlp_sync_batch(output)
        inputs.append(test)
        expected.append(dict(before=before, after=dict(mode=int(b.forward_mode), bs=b.batch_size),
                             logits=values(output.next_token_logits),
                             hidden=values(output.hidden_states)))
        spec_cases += 1
    result = subprocess.run([sys.argv[1]], input="\n".join(map(json.dumps, inputs)) + "\n",
                            text=True, capture_output=True)
    if result.returncode:
        raise RuntimeError(result.stderr)
    actual = list(map(json.loads, result.stdout.splitlines()))
    assert len(actual) == len(expected), (len(actual), len(expected))
    for i, (a, b) in enumerate(zip(actual, expected)):
        assert a == b, dict(case=inputs[i], native=a, upstream=b)
    print(f"T DP ForwardBatch eager/prefill-bucket padding/restoration exact: {len(actual)} cases "
          f"({spec_cases} DFLASH verify)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
