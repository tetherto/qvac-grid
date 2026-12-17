#!/usr/bin/env python3
"""Exercise production grammar failure handling against pinned original methods."""
import ast
import hashlib
from http import HTTPStatus
import json
import logging
import os
from pathlib import Path
import subprocess
import sys
from types import MethodType, SimpleNamespace
from typing import List, Union
sys.path.append(str(Path(__file__).resolve().parents[2] / "tools"))
from sglang_commit import SGLANG_COMMIT  # noqa: E402

PIN = SGLANG_COMMIT


def main():
    root = os.environ.get("QVAC_GRID_TEST_UPSTREAM_SOURCE")
    if not root or not Path(root).is_dir():
        print("QVAC_GRID_TEST_SKIPPED: set QVAC_GRID_TEST_UPSTREAM_SOURCE")
        return 0
    assert subprocess.check_output(["git", "-C", root, "rev-parse", "HEAD"], text=True).strip() == PIN
    hashes = {}

    def methods(relative, names, ns):
        raw = subprocess.check_output(["git", "-C", root, "show", f"{PIN}:{relative}"])
        assert (Path(root) / relative).read_bytes() == raw, "modified upstream source"
        hashes[relative] = hashlib.sha256(raw).hexdigest()
        selected = [n for n in ast.walk(ast.parse(raw))
                    if isinstance(n, ast.FunctionDef) and n.name in names]
        assert len(selected) == len(names)
        exec(compile(ast.Module(body=selected, type_ignores=[]), relative, "exec"), ns)

    ns = dict(Req=object, List=List, Union=Union, HTTPStatus=HTTPStatus,
              logger=logging.getLogger("grammar_cpu"),
              FINISH_ABORT=lambda message, status, err_type: dict(
                  message=message, status=int(status), err_type=err_type))
    ns["logger"].addHandler(logging.NullHandler()); ns["logger"].propagate = False
    methods("python/sglang/srt/managers/scheduler_components/batch_result_processor.py",
            {"_accept_grammar_tokens", "_apply_prefill_grammar"}, ns)
    grammar_ns = {}
    methods("python/sglang/srt/constrained/xgrammar_backend.py", {"accept_token"}, grammar_ns)
    # The abort is recorded through Req.request_finish (finish at the next commit).
    req_ns = dict(BaseFinishReason=object)
    methods("python/sglang/srt/managers/schedule_batch.py", {"request_finish"}, req_ns)
    wire, expected = [], []
    for mode in ("P", "D"):
        for tokens in ([1], [1, 2, 3, 4], [2, 2, 3, 1]):
            if mode == "P" and len(tokens) != 1: continue
            for reject in (-1, 1, 2, 3, 4):
                for stop in (-1, 1, 2, 3, 4):
                    grammar = SimpleNamespace(accepted_tokens=[], key_string="test grammar", done=False)
                    def accept(token):
                        if token == reject: return False
                        grammar.done = token == stop
                        return True
                    grammar.matcher = SimpleNamespace(accept_token=accept)
                    grammar.is_terminated = lambda: grammar.done
                    grammar.accept_token = MethodType(grammar_ns["accept_token"], grammar)
                    req = SimpleNamespace(rid="row", grammar=grammar, to_finish=None, finished=lambda: False)
                    req.request_finish = MethodType(req_ns["request_finish"], req)
                    if mode == "P":
                        ns["_apply_prefill_grammar"](None, req=req, next_token_id=tokens[0])
                        retained = tokens
                    else:
                        retained = ns["_accept_grammar_tokens"](None, req, tokens)
                    wire.append(" ".join(map(str, [mode, reject, stop, len(tokens), *tokens])))
                    expected.append(dict(tokens=retained, finish=req.to_finish))
    result = subprocess.run([sys.argv[1]], input="\n".join(wire) + "\n", text=True,
                            capture_output=True, check=True)
    actual = []
    for line in result.stdout.splitlines():
        fields = line.split(); n = int(fields[0]); status = int(fields[n + 1])
        actual.append(dict(tokens=list(map(int, fields[1:n + 1])), finish=None if not status else
                           dict(status=status, message=bytes.fromhex(fields[n + 2]).decode(),
                                err_type=fields[n + 3])))
    assert len(actual) == len(expected)
    for i, (a, e) in enumerate(zip(actual, expected)):
        assert a == e, (wire[i], a, e)
    summary = dict(upstream=PIN, source_sha256=hashes, cases=len(wire), exact=True,
                   scope="retained tokens, rejection diagnostics, abort status and error type")
    if len(sys.argv) > 2:
        out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
        (out / "reference.json").write_text(json.dumps(summary, indent=2) + "\n")
        (out / "cases.json").write_text(json.dumps(dict(inputs=wire, native=actual, upstream=expected), indent=2) + "\n")
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
