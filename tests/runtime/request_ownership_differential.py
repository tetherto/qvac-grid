"""Request-list ownership contract against hash-checked upstream sources."""
import ast
import hashlib
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace


def main():
    root = os.environ.get("QVAC_GRID_TEST_UPSTREAM_SOURCE")
    if not root:
        print("QVAC_GRID_TEST_SKIPPED: target upstream source missing")
        return 77
    base = Path(root) / "python/sglang/srt/managers"
    sources = {}
    for name, expected in {
        "scheduler_components/request_list.py": "3017378da6db7726b756af473aecf70be8b1a88a16cac5d95d70b2ae7eaa5227",
        "scheduler.py": "e13fb71302ba3b40123ef5950b5595d67e3972988c5e8933d0552b49f79f3ea2",
    }.items():
        path = base / name
        if not path.is_file():
            print(f"QVAC_GRID_TEST_SKIPPED: missing {path}")
            return 77
        raw = path.read_bytes()
        assert hashlib.sha256(raw).hexdigest() == expected, f"not T source: {path}"
        sources[name] = raw
    ns = {}
    exec(compile(sources["scheduler_components/request_list.py"], "request_list.py", "exec"), ns)
    kind, req_list, move = ns["ListKind"], ns["IndexedReqList"], ns["move"]

    class Req:
        def __init__(self, rid):
            self.rid, self.owner_list, self.finished_reason = rid, None, None
            self.http_worker_ipc = rid

        def finish_outside_step(self, reason):
            self.finished_reason = reason

    def release(req, **_):
        if req.owner_list is not None:
            req.owner_list._leave([req])

    waiting, decoding = req_list(kind.WAITING), req_list(kind.DECODING)
    a, b, c = [Req(name) for name in "abc"]
    expected = []

    def show():
        expected.append("".join(r.rid + "," for r in waiting) + "|" +
                        "".join(r.rid + "," for r in decoding))

    move([a, b, c], waiting); show()
    move([b], decoding); show()
    move([b], waiting, at=0); show()
    waiting.reorder([c, b, a]); show()
    release(b); show()
    move(list(waiting), decoding); show()
    release(c); show()

    scheduler = next(n for n in ast.parse(sources["scheduler.py"]).body
                     if isinstance(n, ast.ClassDef) and n.name == "Scheduler")
    health = next(n for n in scheduler.body if isinstance(n, ast.FunctionDef)
                  and n.name == "_ack_waiting_health_checks")
    health_ns = dict(is_health_check_generate_req=lambda r: r.rid.startswith("HEALTH_CHECK"),
                     DisaggregationMode=SimpleNamespace(PREFILL="prefill"),
                     record_send=lambda *_: None, FINISH_ABORT=lambda: "abort")
    exec(compile(ast.Module(body=[health], type_ignores=[]), "health.py", "exec"), health_ns)
    for busy in (False, True):
        queue = req_list(kind.WAITING)
        probe = Req("HEALTH_CHECK_probe")
        move(([Req("work")] if busy else []) + [probe], queue)
        state = SimpleNamespace(waiting_queue=queue, chunked_req=None,
                                disaggregation_mode=None, return_health_check_ipcs=[],
                                request_retirer=SimpleNamespace(release=release))
        health_ns["_ack_waiting_health_checks"](state)
        expected.append(f"health:{int(busy)}:{int(probe.finished_reason is not None)}:"
                        f"{len(state.return_health_check_ipcs)}")
    actual = subprocess.check_output([sys.argv[1], "--upstream-trace"], text=True).splitlines()
    assert actual == expected, (actual, expected)
    print("owner move/rejoin/reorder/settle and queued/lone health exact")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
