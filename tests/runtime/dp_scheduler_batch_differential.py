"""SGLang's unmodified prepare_mlp_sync_batch_raw vs the native normal-loop adapter."""
from dataclasses import dataclass
from enum import IntEnum, auto
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time
from types import SimpleNamespace as NS
from typing import Optional

from dp_attention_foundation_differential import extract


def main():
    root = os.environ.get("QVAC_GRID_TEST_UPSTREAM_SOURCE")
    if not root:
        print("SKIP: QVAC_GRID_TEST_UPSTREAM_SOURCE is not set")
        return 77
    srt = Path(root) / "python/sglang/srt"
    sources = {
        "managers/scheduler_components/recv_skipper.py": "40fb3b7c1cbf4be6b2409401af6923c44730f9b938fc39742cb45a8ce54e82f6",
        "managers/scheduler_components/dp_attn.py": "608047707bd0f8f73d7b3e46358aa77520da201e684eecc59f7a7b3891b44d54",
        "managers/scheduler_components/metrics_reporter.py": "d53ac69793f66e0412447f57b1419dbfcd1b31fe2967e43bd516e358ab4cd74f",
        "batch_overlap/two_batch_overlap.py": "6fadcdc647b946049b50c8dd5850e3685b6a70e224bfd69249853c7a69e52339",
        "model_executor/forward_mode.py": "fd163e125055d2e7fe0a88443bd3211035176b17efac00dcd7c3896e41a6e0bc",
    }
    for name, sha in sources.items():
        if not (srt / name).is_file():
            print("SKIP: missing T source " + name)
            return 77
        assert hashlib.sha256((srt / name).read_bytes()).hexdigest() == sha, name
    try:
        import torch
    except ImportError:
        print("SKIP: CPU torch is unavailable")
        return 77
    false = NS(get=lambda: False)
    scope = dict(torch=torch, time=time, dataclass=dataclass, Optional=Optional,
                 IntEnum=IntEnum, auto=auto, _ENABLE_METRICS_DP_ATTENTION=False,
                 DRAIN_STATE_NO_LISTENER=8,
                 envs=NS(SGLANG_ENABLE_DP_SPEC_PREFILL_COORDINATION=false,
                         SGLANG_SCHEDULER_SKIP_ALL_GATHER=false),
                 check_cuda_graph_backend=lambda *args: False,
                 Phase=NS(PREFILL=0), Backend=NS(BREAKABLE=0, FULL=1),
                 get_deepep_mode=lambda: None, get_moe_a2a_backend=lambda: NS(is_none=lambda: True),
                 is_tbo_enabled=lambda: False, world_dp_gather_enabled=lambda: False,
                 is_health_check_generate_req=lambda r: r.rid.startswith("HEALTH_CHECK"))
    extract(srt / "model_executor/forward_mode.py", {"ForwardMode"}, scope)
    extract(srt / "managers/scheduler_components/recv_skipper.py", {"SchedulerRecvSkipper"}, scope)
    extract(srt / "batch_overlap/two_batch_overlap.py", {"TboDPAttentionPreparer"}, scope)
    extract(srt / "managers/scheduler_components/metrics_reporter.py",
            {"_decode_total_seq_lens", "_prefill_attention_pairs"}, scope)
    extract(srt / "managers/scheduler_components/dp_attn.py", {
        "MLPSyncBatchInfo", "_spec_input_cuda_graph_compatible", "_update_gather_batch",
        "should_skip_scheduler_all_gather", "_local_decode_cuda_graph_vote",
        "_local_prefill_cuda_graph_vote", "_local_attention_pairs",
        "DPShutdownVote", "DPDrainColumn", "prepare_mlp_sync_batch_raw"}, scope)
    captured = []
    cls = scope["MLPSyncBatchInfo"]
    def capture(**kwargs):
        result = cls(**kwargs)
        captured.append(result._get_local_tensor("cpu").tolist())
        return result
    scope["MLPSyncBatchInfo"] = capture
    Mode = scope["ForwardMode"]
    def batch(mode, rows):
        if mode is None:
            return None
        return NS(forward_mode=Mode(mode), reqs=[NS(rid="HEALTH_CHECK_x" if r[4] else "request") for r in rows],
                  batch_size=lambda: len(rows), extend_num_tokens=sum(r[1] for r in rows),
                  extend_lens=[r[1] for r in rows], prefix_lens=[r[0] for r in rows],
                  extend_logprob_start_lens=[r[2] for r in rows], seq_lens_cpu=torch.tensor([r[3] for r in rows]),
                  return_logprob=any(r[2] < r[1] for r in rows), spec_info=None, encoder_swa_reset=None)
    rng = random.Random(118)
    inputs, expected = [], []
    for tp, dp in ((1, 1), (4, 1), (2, 2), (4, 2), (4, 4), (8, 2), (8, 4), (8, 8)):
        for case in range(80):
            disable_graph = case < 40
            mode = (None, 1, 2, 3, 4)[case % 5]
            rows = []
            if mode not in (None, 4):
                for _ in range(1 + case % 4):
                    length = rng.randint(1, 31)
                    rows.append([rng.randint(0, 128), length, rng.randint(0, length),
                                 rng.randint(1, 1024), case % 7 == 0])
            peers = []
            for rank in range(tp):
                count = 0 if case % 8 == 0 else rng.randint(0, 64)
                peers.append([count, count, int(not disable_graph and (case % 3 != 0 or rank != 0)), int(rank % 3 == 0 and count > 0), 0,
                              4 if not count else 1 if rank % 3 == 0 else 2,
                              int(count == 0), 0, 1, 0, count * 4,
                              int(case == 39 and rank == 0), 0])
            local_shutdown = case == 38
            scope["get_parallel"] = lambda: NS(num_dp_ranks=dp, attn_tp_size=tp // dp,
                attn_cp_size=1, tp_group=NS(device="cpu", device_group=None,
                                          active_ranks_cpu=torch.ones(tp, dtype=torch.int64)))
            data = torch.tensor(peers, dtype=torch.int64)
            scope["exchange_sync_rows"] = lambda dst, src, group: dst.copy_(data.flatten())
            vote = scope["DPShutdownVote"](local_shutdown)
            local = batch(mode, rows)
            result = scope["prepare_mlp_sync_batch_raw"](
                local, NS(spec_algorithm=None, model_config=None), lambda: batch(4, []), disable_graph,
                case % 2 == 0, True, set(), shutdown_vote=vote)
            out_batch = None
            if result is not None and not vote.any:
                out_batch = dict(mode=int(result.forward_mode), tokens=result.global_num_tokens,
                                 logprobs=result.global_num_tokens_for_logprob,
                                 extend=result.is_extend_in_batch,
                                 decode_graph=result.can_run_decode_cuda_graph,
                                 prefill_graph=result.can_run_dp_prefill_cuda_graph)
            expected.append(dict(row=captured[-1], batch=out_batch,
                                 shutdown=vote.any, calls=int(dp != 1)))
            inputs.append(dict(tp=tp, dp=dp, mode=mode, rows=rows, peers=peers,
                               shutdown=local_shutdown, gather=case % 2 == 0,
                               disable_graph=disable_graph))
    process = subprocess.run([sys.argv[1]], input="\n".join(map(json.dumps, inputs)) + "\n",
                             text=True, capture_output=True, check=True)
    actual = list(map(json.loads, process.stdout.splitlines()))
    assert len(actual) == len(expected)
    for case, native, upstream in zip(inputs, actual, expected):
        assert native == upstream, (case, native, upstream)
    print(f"PASS: {len(actual)} T batch-preparation cases, eager/decode graph voting")
    return 0


if __name__ == "__main__":
    sys.exit(main())
