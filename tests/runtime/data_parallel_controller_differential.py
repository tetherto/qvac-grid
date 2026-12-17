"""Execute SGLang's unmodified controller methods with captured socket/load adapters."""
import ast
from enum import Enum, auto
import hashlib
import json
import logging
import os
from pathlib import Path
import random
import subprocess
import sys
from types import SimpleNamespace as NS


def oracle(source):
    tree = ast.parse(source.read_text())
    names = {"LoadBalanceMethod", "DPBudget", "DataParallelController"}
    nodes = [n for n in tree.body if getattr(n, "name", None) in names]
    assert len(nodes) == len(names)
    future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
    scope = dict(Enum=Enum, auto=auto, logger=logging.getLogger("T-controller"))
    exec(compile(ast.fix_missing_locations(ast.Module(body=[future, *nodes], type_ignores=[])),
                 str(source), "exec"), scope)
    return scope


def reference(scope, test):
    cls, method = scope["DataParallelController"], scope["LoadBalanceMethod"]
    c = cls.__new__(cls)
    n = test["dp"]
    c.load_balance_method = method.from_str(test["method"])
    c.workers = list(range(n))
    c.dp_active = c.status = [True] * n
    c.max_dp_size = n
    c._refresh_active_workers()
    c.round_robin_counter = c.health_round_robin_counter = 0
    c.control_message_step = 1 if test["local"] else test["tp"]
    c.dp_budget = scope["DPBudget"](n)
    c.refresh_load_budget_on_dispatch = c.load_balance_method in (method.TOTAL_REQUESTS, method.TOTAL_TOKENS)
    c.dispatching = {
        method.ROUND_ROBIN: c.round_robin_scheduler,
        method.FOLLOW_BOOTSTRAP_ROOM: c.follow_bootstrap_room_scheduler,
        method.TOTAL_REQUESTS: c.total_requests_scheduler,
        method.TOTAL_TOKENS: c.total_tokens_scheduler,
    }[c.load_balance_method]
    c._last_refresh_time = 0.0
    state = NS(now=0.0, loads=[], reads=0, sent=[])
    def read():
        state.reads += 1
        return state.loads
    c.load_snapshot_reader = NS(read_all=read)
    scope.update(
        time=NS(perf_counter=lambda: state.now),
        sock_send=lambda worker, obj: state.sent.append(worker),
        is_health_check_generate_req=lambda req: req.health,
        unwrap_from_pickle=lambda obj: obj, wrap_as_pickle=lambda obj: obj,
        DPControllerReqTimeStats=NS(new_from_obj=lambda obj: NS(
            set_dp_dispatch_time=lambda: None, set_dp_dispatch_finish_time=lambda: None)))
    def request(row):
        # Cover both token IDs and input embeddings through the real estimator.
        return NS(routed_dp_rank=row["rank"], bootstrap_room=row["room"], health=row["health"],
                  input_ids=None if row.get("embeds") else [0] * row["tokens"],
                  input_embeds=[0] * row["tokens"], time_stats=None)
    records = []
    for op in test["ops"]:
        state.sent = []
        error = ""
        kind, value = op["kind"], op.get("value")
        try:
            if kind == "time": state.now = value
            elif kind == "loads":
                state.loads = [NS(dp_rank=r, timestamp=t, num_running_reqs=a,
                                  num_waiting_reqs=b, num_total_tokens=k) for r, t, a, b, k in value]
            elif kind == "status": c.update_active_ranks(NS(status=value))
            elif kind == "one": c.dispatching_with_trace(request(value))
            elif kind == "generate": c.dispatch_batch_generate([request(row) for row in value])
            elif kind == "embedding": c.dispatch_batch_embedding([request(row) for row in value])
            elif kind == "control": c.send_control_message(None)
            elif kind == "all": c.send_to_all_workers(None)
            else: raise AssertionError(kind)
        except (ValueError, RuntimeError, AssertionError) as exc:
            error = str(exc)
        records.append(dict(sent=state.sent.copy(), error=error, reads=state.reads,
                            requests=c.dp_budget.total_requests.copy(), tokens=c.dp_budget.total_tokens.copy(),
                            active=c._active_workers.copy()))
    return records


def cases():
    rng = random.Random(999)
    def req(rank=None, room=0, tokens=0, health=False, embeds=False):
        return dict(rank=rank, room=room, tokens=tokens, health=health, embeds=embeds)
    for tp in (1, 2, 4, 8, 16):
        for dp in range(1, tp + 1):
            if tp % dp: continue
            for method in ("round_robin", "FOLLOW_BOOTSTRAP_ROOM", "Total_Requests", "total_tokens"):
                for local in (False, True):
                    ops = []
                    def add(kind, value=None): ops.append(dict(kind=kind, value=value))
                    add("time", 1.0)
                    # Burst heuristics, stale timestamp, unchanged timestamp zero,
                    # older-but-different snapshots and exact 20ms boundary.
                    for now, stamp in ((1.0, 0), (1.01, 1), (1.02, 1), (1.05, 1), (1.08, 0.5)):
                        add("time", now)
                        add("loads", [[r, stamp, 0, r % 2, r * 3] for r in range(dp)])
                        add("generate", [req(tokens=i % 7, health=i % 3 == 0, embeds=i % 2 == 0)
                                         for i in range(17)])
                        add("generate", [req(health=True)] * 3)
                        add("embedding", [])
                    add("one", req(rank=-1))
                    add("one", req(rank=dp))
                    add("one", req(room=None))
                    add("one", req(room=-7))
                    add("generate", [req(), req(rank=dp), req()])  # partial dispatch before error
                    for _ in range(70):
                        choice = rng.randrange(6)
                        if choice == 0:
                            add("status", [rng.choice((False, True)) for _ in range(dp)])
                            add("control"); add("all")
                        elif choice == 1:
                            add("status", [True] * (dp + 1))  # ignored, no mutation
                        else:
                            add("one", req(rank=rng.choice([None, None, rng.randrange(dp)]),
                                           room=rng.randrange(-50, 51), tokens=rng.randrange(50),
                                           health=choice == 2, embeds=choice == 3))
                    add("status", [False] * dp)
                    add("one", req()); add("one", req(health=True))
                    add("control"); add("all")
                    yield dict(tp=tp, dp=dp, method=method, local=local, ops=ops)


def main():
    root = os.environ.get("QVAC_GRID_TEST_UPSTREAM_SOURCE")
    source = Path(root or "") / "python/sglang/srt/managers/data_parallel_controller.py"
    if not root or not source.is_file():
        print("SKIP: QVAC_GRID_TEST_UPSTREAM_SOURCE must contain T's controller")
        return 77
    assert hashlib.sha256(source.read_bytes()).hexdigest() == "8ed0707484c87eb77005f294b37d166f41ee9c2f57ca3d1f7125a928da8cad3a", "not T controller source"
    logging.disable(logging.CRITICAL)
    scope = oracle(source)
    tests = list(cases())
    native = subprocess.run([sys.argv[1], "--json"], input="".join(json.dumps(t) + "\n" for t in tests),
                            text=True, capture_output=True, check=True)
    actual = [json.loads(line) for line in native.stdout.splitlines()]
    assert len(actual) == len(tests)
    for test, result in zip(tests, actual):
        expected = reference(scope, test)
        assert len(result) == len(expected)
        for i, (a, b) in enumerate(zip(result, expected)):
            assert a == b, (test["tp"], test["dp"], test["method"], test["local"], i,
                            test["ops"][i], a, b)
    print(f"PASS: {len(tests)} T controller traces; {sum(len(t['ops']) for t in tests)} state transitions")
    return 0


if __name__ == "__main__":
    sys.exit(main())
