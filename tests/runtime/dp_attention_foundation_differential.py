"""CPU differential against SGLang's actual rank and MLP-sync implementations.

AST loading avoids importing CUDA kernels. Only transport/context dependencies
are supplied by the fixture; the tested Python implementations are unmodified.
"""
import ast
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import random
import subprocess
import sys
import time
from types import SimpleNamespace
from typing import Optional


def extract(path, names, scope):
    tree = ast.parse(path.read_text())
    nodes = [n for n in tree.body if getattr(n, "name", None) in names]
    assert len(nodes) == len(names), (path, names)
    future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[future, *nodes], type_ignores=[])),
                 str(path), "exec"), scope)


def run(probe, mode, lines):
    result = subprocess.run([probe, mode], input="\n".join(lines) + "\n",
                            text=True, capture_output=True, check=True)
    return [[int(v) for v in row.split()] for row in result.stdout.splitlines()]


def main():
    root = os.environ.get("QVAC_GRID_TEST_UPSTREAM_SOURCE")
    if not root:
        print("SKIP: QVAC_GRID_TEST_UPSTREAM_SOURCE is not set")
        return 77
    srt = Path(root) / "python/sglang/srt"
    if not (srt / "managers/scheduler_components/dp_attn.py").is_file():
        print("SKIP: T scheduler DP attention source is unavailable")
        return 77
    for relative, digest in {
        "runtime_context.py": "1e330d9fd7b05573160716465e096e836b8a09f39d6997d74ecac9fa46df8b7e",
        "distributed/parallel_state.py": "e9ccd23aaebd711c7b2bee2c7294c55757643982edb636cdc0afe2f73f2e7ba5",
        "managers/scheduler_components/dp_attn.py": "608047707bd0f8f73d7b3e46358aa77520da201e684eecc59f7a7b3891b44d54",
    }.items():
        assert hashlib.sha256((srt / relative).read_bytes()).hexdigest() == digest, f"not T source: {relative}"
    try:
        import torch
    except ImportError:
        print("SKIP: CPU torch is unavailable")
        return 77
    scope = {}
    extract(srt / "runtime_context.py",
            {"derive_attn_tp_size", "derive_attention_ranks", "derive_spawn_ranks",
             "derive_parallel_widths"}, scope)
    inputs, expected = [], []
    for tp in range(1, 33):
        for dp in range(1, tp + 1):
            if tp % dp:
                continue
            for ep in range(1, tp + 1):
                if tp % ep:
                    continue
                widths = scope["derive_parallel_widths"](
                    tp_size=tp, attn_cp_size=1, attn_dp_size=dp,
                    moe_ep_size=ep, moe_dp_size=1, dcp_size=1, dcp_enabled=False)
                a, m = widths["attn_tp_size"], widths["moe_tp_size"]
                # Execute the group-building statements with a group recorder.
                groups = topology_groups(srt, scope, tp, dp, ep)
                for rank in range(tp):
                    ar, dr = scope["derive_attention_ranks"](
                        tp_rank=rank, attn_tp_size=a, attn_cp_size=1)
                    ranks = scope["derive_spawn_ranks"](
                        world_rank=rank, tp_size=tp, ep_join_rank_offset=0,
                        attn_cp_size=1, attn_tp_size=a, moe_dp_size=1, moe_ep_size=ep)
                    def membership(name):
                        return next(g for g in groups[name] if rank in g)
                    attn = membership("attention_tp")
                    inputs.append(f"{tp} {dp} {ep} {rank}")
                    expected.append([a, ar, dr, m, ranks["moe_tp_rank"], ranks["moe_ep_rank"],
                                     attn[0], *attn, *membership("moe_tp"), *membership("moe_ep")])
    assert run(sys.argv[1], "topology", inputs) == expected, "T topology mismatch"
    topology_count = len(inputs)

    scope = dict(dataclass=dataclass, torch=torch, time=time, Optional=Optional,
                 DRAIN_STATE_NO_LISTENER=8, _ENABLE_METRICS_DP_ATTENTION=False,
                 ForwardMode=SimpleNamespace(IDLE=SimpleNamespace(value=4)))
    extract(srt / "managers/scheduler_components/dp_attn.py", {"MLPSyncBatchInfo"}, scope)
    rng = random.Random(83)
    inputs, expected = [], []
    for tp in (1, 2, 3, 4, 8, 16):
        for dp in range(1, tp + 1):
            if tp % dp:
                continue
            for case in range(25):
                rows = []
                for rank in range(tp):
                    tokens = 0 if case == 0 else rng.randrange(0, 129)
                    rows.append([tokens, rng.randrange(0, 9), rng.randrange(2), rng.randrange(2),
                                 rng.randrange(2), rng.randrange(10), rng.randrange(2), rng.randrange(256),
                                 rng.randrange(2), rng.randrange(2), rng.randrange(65536), rng.randrange(2),
                                 rng.randrange(16)])
                row = rows[0]
                info = scope["MLPSyncBatchInfo"](
                    num_dp_ranks=dp, tp_size=tp // dp, cp_size=1,
                    num_tokens=row[0], num_tokens_for_logprob=row[1],
                    can_run_decode_cuda_graph=bool(row[2]), is_extend_in_batch=bool(row[3]),
                    local_can_run_tbo=bool(row[4]), local_forward_mode=row[5],
                    can_run_prefill_cuda_graph=bool(row[6]), prefill_cuda_graph_max_prefix_len=row[7],
                    can_run_draft_cuda_graph=bool(row[8]), is_health_check=bool(row[9]),
                    attention_pairs=row[10], is_shutting_down=bool(row[11]), drain_state=row[12])
                assert info._get_local_tensor("cpu").tolist() == row
                data = torch.tensor(rows, dtype=torch.int64)
                scope["exchange_sync_rows"] = lambda dst, local, group: dst.copy_(data.flatten())
                scope["get_parallel"] = lambda: SimpleNamespace(
                    tp_group=SimpleNamespace(active_ranks_cpu=torch.ones(tp, dtype=torch.int64)))
                info.all_gather("cpu", None)
                inputs.append(f"{tp} {dp} " + " ".join(str(v) for r in rows for v in r))
                expected.append([*info.global_num_tokens, *info.global_num_tokens_for_logprob,
                                 *info.global_attention_pairs, int(info.can_run_decode_cuda_graph),
                                 int(info.can_run_draft_cuda_graph), int(info.can_run_prefill_cuda_graph),
                                 int(info.is_extend_in_batch), info.prefill_cuda_graph_max_prefix_len,
                                 int(info.any_health_check), int(info.any_shutting_down),
                                 int(max(info.global_num_tokens) > 0), *info.tp0_info_cpu.flatten().tolist()])
    assert run(sys.argv[1], "sync", inputs) == expected, "T MLP sync mismatch"
    print(f"PASS: {topology_count} T rank/group cases; {len(inputs)} T MLP-sync cases")
    return 0


def topology_groups(srt, widths_scope, tp, dp, ep):
    # Keep the complete TP/attention/MoE group construction through _MOE_TP.
    # Context/communicator creation is recorded, not replaced with new algebra.
    tree = ast.parse((srt / "distributed/parallel_state.py").read_text())
    fn = next(n for n in tree.body if getattr(n, "name", None) == "initialize_model_parallel")
    start = next(i for i, n in enumerate(fn.body) if isinstance(n, ast.AnnAssign)
                 and getattr(n.target, "id", None) == "num_tensor_model_parallel_groups")
    end = next(i for i, n in enumerate(fn.body) if isinstance(n, ast.Global) and "_PP" in n.names)
    nodes = [n for n in fn.body[start:end] if not isinstance(n, (ast.Import, ast.ImportFrom))]
    def init(ranks, *args, **kwargs):
        return [list(r) for r in ranks]
    scope = dict(widths_scope, world_size=tp, tensor_model_parallel_size=tp,
                 attention_data_parallel_size=dp, attention_context_model_parallel_size=1,
                 expert_model_parallel_size=ep, moe_data_model_parallel_size=1,
                 decode_context_parallel_size=1, pipeline_model_parallel_size=1,
                 shared_experts_tensor_parallel_size=None, backend="nccl", recovered_rank=None,
                 rank_offset=0, max_world_size=None, _is_npu=False, SYNC_TOKEN_IDS_ACROSS_TP=True,
                 enable_symm_mem=False, init_model_parallel_group=init,
                 get_world_group=lambda: SimpleNamespace(local_rank=0),
                 envs=SimpleNamespace(SGLANG_USE_MESSAGE_QUEUE_BROADCASTER=SimpleNamespace(get=lambda: False)))
    for name in ("_TP", "_DCP", "_ATTN_CP", "_ATTN_TP", "_SHARED_EXPERTS_TP", "_MOE_DP", "_MOE_EP", "_MOE_TP"):
        scope[name] = None
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "T-group-construction", "exec"), scope)
    return {"attention_tp": scope["_ATTN_TP"], "moe_tp": scope["_MOE_TP"], "moe_ep": scope["_MOE_EP"]}


if __name__ == "__main__":
    sys.exit(main())
