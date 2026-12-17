"""Compare real native multiprocess MLP exchanges with upstream's metadata result."""
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace
from typing import Optional

from dp_attention_foundation_differential import extract


def row(rank, iteration):
    tokens = 0 if iteration % 4 == 0 else (rank * 11 + iteration * 3) % 37
    extend = (rank + iteration) % 5 == 0
    return [tokens, rank + 1 if tokens else 0, int((rank + iteration) % 3 != 0),
            int(extend), int((rank + iteration) % 2 == 0),
            4 if not tokens else 1 if extend else 2,
            int((rank + iteration) % 7 != 0), rank * 128 + iteration,
            int((rank + iteration) % 6 != 0), int(iteration == 9 and rank % 2 == 0),
            (1 << 40) + rank * 17 + iteration, int(iteration == 15 and rank % 2 == 0),
            -1 if iteration == 14 else rank % 8]


def main():
    root = os.environ.get("QVAC_GRID_TEST_UPSTREAM_SOURCE")
    if not root:
        print("SKIP: QVAC_GRID_TEST_UPSTREAM_SOURCE is not set")
        return 77
    path = Path(root) / "python/sglang/srt/managers/scheduler_components/dp_attn.py"
    if not path.is_file():
        print("SKIP: T DP scheduler source is unavailable")
        return 77
    assert hashlib.sha256(path.read_bytes()).hexdigest() == (
        "608047707bd0f8f73d7b3e46358aa77520da201e684eecc59f7a7b3891b44d54"), "not T source"
    try:
        import torch
    except ImportError:
        print("SKIP: CPU torch is unavailable")
        return 77
    scope = dict(dataclass=dataclass, torch=torch, time=time, Optional=Optional,
                 DRAIN_STATE_NO_LISTENER=8, _ENABLE_METRICS_DP_ATTENTION=False,
                 ForwardMode=SimpleNamespace(IDLE=SimpleNamespace(value=4)))
    extract(path, {"MLPSyncBatchInfo"}, scope)
    result = subprocess.run([sys.argv[1], "--dump"], capture_output=True, text=True,
                            check=True, timeout=60)
    cases = 0
    for line in result.stdout.splitlines():
        world, dp, iteration, *actual = map(int, line.split())
        rows = [row(r, iteration) for r in range(world)]
        local = rows[0]
        info = scope["MLPSyncBatchInfo"](
            num_dp_ranks=dp, tp_size=world // dp, cp_size=1,
            num_tokens=local[0], num_tokens_for_logprob=local[1],
            can_run_decode_cuda_graph=bool(local[2]), is_extend_in_batch=bool(local[3]),
            local_can_run_tbo=bool(local[4]), local_forward_mode=local[5],
            can_run_prefill_cuda_graph=bool(local[6]), prefill_cuda_graph_max_prefix_len=local[7],
            can_run_draft_cuda_graph=bool(local[8]), is_health_check=bool(local[9]),
            attention_pairs=local[10], is_shutting_down=bool(local[11]), drain_state=local[12])
        if dp == 1:
            info.finalize_local()
        else:
            data = torch.tensor(rows, dtype=torch.int64)
            scope["exchange_sync_rows"] = lambda dst, src, group: dst.copy_(data.flatten())
            scope["get_parallel"] = lambda: SimpleNamespace(
                tp_group=SimpleNamespace(active_ranks_cpu=torch.ones(world, dtype=torch.int64)))
            info.all_gather("cpu", None)
        expected = [*info.global_num_tokens, *info.global_num_tokens_for_logprob,
                    *info.global_attention_pairs, int(info.can_run_decode_cuda_graph),
                    int(info.can_run_draft_cuda_graph), int(info.can_run_prefill_cuda_graph),
                    int(info.is_extend_in_batch), info.prefill_cuda_graph_max_prefix_len,
                    int(info.any_health_check), int(info.any_shutting_down),
                    int(max(info.global_num_tokens) > 0), *info.tp0_info_cpu.flatten().tolist()]
        assert actual == expected, (world, dp, iteration, actual, expected)
        cases += 1
    assert cases == 176, cases
    print(f"PASS: {cases} real CPU exchange / T finalize-local and all-gather cases")
    return 0


if __name__ == "__main__":
    sys.exit(main())
