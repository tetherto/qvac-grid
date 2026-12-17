"""Run selected SGLang grammar cache/queue methods on the native CPU cases."""
import ast
import concurrent.futures as futures
import hashlib
import json
import logging
import os
from pathlib import Path
import subprocess
import sys
import time
from types import MethodType, SimpleNamespace
sys.path.append(str(Path(__file__).resolve().parents[2] / "tools"))
from sglang_commit import SGLANG_COMMIT  # noqa: E402

PIN = SGLANG_COMMIT
SOURCE_HASHES = {
    "python/sglang/srt/constrained/base_grammar_backend.py":
        "2744d82b831ba5e2618a83aaeb9d55003c52231a2ec2270515e713c3f3b2b121",
    "python/sglang/srt/constrained/grammar_manager.py":
        "2360c5b1d3aea9924f052ad4a1fbe70b2a354ea3eb50283c7343fad2d8e0218a",
}


def main():
    root = os.environ.get("QVAC_GRID_TEST_UPSTREAM_SOURCE")
    if not root or not Path(root).is_dir():
        print("QVAC_GRID_TEST_SKIPPED: set QVAC_GRID_TEST_UPSTREAM_SOURCE")
        return 0
    hashes = {}

    def load(relative, names, ns):
        raw = (Path(root) / relative).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == SOURCE_HASHES[relative], "not T upstream source"
        hashes[relative] = hashlib.sha256(raw).hexdigest()
        selected = [node for node in ast.walk(ast.parse(raw))
                    if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names]
        assert len(selected) == len(names)
        module = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0),
                                  *selected], type_ignores=[])
        exec(compile(ast.fix_missing_locations(module), relative, "exec"), ns)

    class Grammar:
        grammar_stats = None

        def copy(self):
            return Grammar()

        def maybe_init_reasoning(self, reasoning):
            pass

    class InvalidGrammarObject(Grammar):
        def __init__(self, error_message):
            self.error_message = error_message

        def copy(self):
            return InvalidGrammarObject(self.error_message)

    ns = dict(futures=futures, time=time, json=json, logger=logging.getLogger("grammar_queue"),
              InvalidGrammarObject=InvalidGrammarObject, ReasonerGrammarObject=type("ReasonerGrammarObject", (), {}),
              move=lambda reqs, queue: queue.extend(reqs))
    load("python/sglang/srt/constrained/base_grammar_backend.py",
         {"_grammar_key_contains_nul", "_init_value_dispatch", "get_cached_or_future_value", "set_cache", "reset",
          "get_request_grammar_key"}, ns)
    load("python/sglang/srt/constrained/grammar_manager.py", {"GrammarManager"}, ns)
    backend = SimpleNamespace(cache={})
    for name in ("_init_value_dispatch", "get_cached_or_future_value", "set_cache", "reset", "get_request_grammar_key"):
        setattr(backend, name, MethodType(ns[name], backend))
    dispatch = lambda value: InvalidGrammarObject("bad regex") if value == "invalid" else Grammar()
    backend.dispatch_regex = backend.dispatch_ebnf = backend.dispatch_json = dispatch
    backend.dispatch_structural_tag = dispatch

    def submit(fn, key, reasoning):
        future = futures.Future()
        if key[1] != "slow":
            future.set_result(fn(key, reasoning))
        return future

    backend.executor = SimpleNamespace(submit=submit)
    manager = ns["GrammarManager"].__new__(ns["GrammarManager"])
    manager.grammar_backend = backend
    manager.grammar_queue = []
    manager._enable_strict_thinking = False
    manager.pp_rank = 0
    manager.pp_size = 1
    manager.pp_group = None
    manager.grammar_sync_size = 1
    manager.SGLANG_GRAMMAR_POLL_INTERVAL = 0.0001
    manager.SGLANG_GRAMMAR_MAX_POLL_ITERATIONS = 10000

    class Req:
        def __init__(self, rid, kind=None, payload=None):
            self.rid = rid
            self.origin_input_ids = [1]
            self.require_reasoning = False
            self.grammar = None
            self.grammar_wait_ct = 0
            self.error = ""
            self.sampling_params = SimpleNamespace(json_schema=None, regex=None, ebnf=None, structural_tag=None,
                                                   ebnf_full_assistant=False, custom_params=None)
            if kind:
                setattr(self.sampling_params, kind, payload)

        def finished(self):
            return bool(self.error)

        def set_finish_with_abort(self, message):
            self.error = message

    expected = []

    def emit(name, ready, *, consume=True):
        # The reference returns borrowed queue entries; its caller moves them
        # out. This harness owns only that list operation, not the production
        # request-ownership contract.
        if consume:
            manager.grammar_queue[:] = [req for req in manager.grammar_queue if req not in ready]
        expected.append(dict(name=name, ready=[dict(rid=req.rid, status=400 if req.error else 0,
                                                    error=req.error) for req in ready],
                             remaining=len(manager.grammar_queue)))

    slow = Req("slow", "regex", "slow")
    assert manager.process_req_with_grammar(slow)
    assert not manager.process_req_with_grammar(Req("plain"))
    assert manager.get_ready_grammar_requests() == []
    assert manager.process_req_with_grammar(Req("fast", "regex", "fast"))
    emit("out_of_order", manager.get_ready_grammar_requests())
    cached = Req("cached", "regex", "fast")
    assert not manager.process_req_with_grammar(cached)
    emit("cache_hit", [cached])
    assert manager.process_req_with_grammar(Req("invalid", "regex", "invalid"))
    emit("invalid", manager.get_ready_grammar_requests())
    bad = Req("invalid-hit", "regex", "invalid")
    assert not manager.process_req_with_grammar(bad)
    emit("invalid_hit", [bad])
    manager._abort(SimpleNamespace(matches=lambda rid: rid.startswith("sl")))
    emit("abort", manager.get_ready_grammar_requests())
    manager.clear()
    assert manager.process_req_with_grammar(Req("after-clear", "regex", "fast"))
    emit("reset", manager.get_ready_grammar_requests())
    assert manager.process_req_with_grammar(Req("nul", "json_schema", r'{"pattern":"\u0000"}'))
    emit("nul", manager.get_ready_grammar_requests())
    manager.SGLANG_GRAMMAR_MAX_POLL_ITERATIONS = 1
    assert manager.process_req_with_grammar(Req("timeout", "ebnf", "slow"))
    emit("timeout", manager.get_ready_grammar_requests())
    timeout_hit = Req("timeout-hit", "ebnf", "slow")
    assert manager.process_req_with_grammar(timeout_hit)
    emit("timeout_hit", [timeout_hit], consume=False)
    actual = [json.loads(line) for line in subprocess.check_output([sys.argv[1]], text=True).splitlines()]
    assert actual == expected, (actual, expected)
    print(json.dumps(dict(status="pass", cases=len(expected), upstream=PIN, source_sha256=hashes)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
