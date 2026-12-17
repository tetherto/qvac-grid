"""CLI/wire/HTTP admission against upstream's hash-checked validate_n."""
import ast
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace as NS


def main():
    source = os.environ.get("QVAC_GRID_TEST_UPSTREAM_SOURCE")
    if not source or not Path(source).is_dir():
        print("QVAC_GRID_TEST_SKIPPED: set QVAC_GRID_TEST_UPSTREAM_SOURCE")
        return 77
    path = Path(source) / "python/sglang/srt/sampling/sampling_params.py"
    raw = path.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == "585d15516a1ac5567fd12f56cead7571589e91b573c5602c4182aab3bfbd4973"
    scope = {"Any": object}
    method = next(n for n in ast.parse(raw).body if isinstance(n, ast.FunctionDef) and n.name == "validate_n")
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), "exec"), scope)
    rows, expected = [], []

    def add(maximum, path, body, native_limit=False):
        cap = 4096 if maximum is None else maximum
        scope["envs"] = NS(SGLANG_MAX_BATCH_REQS_PER_HTTP_REQ=NS(get=lambda: cap))
        row = dict(path=path, body=body)
        if maximum is not None:
            row["maximum"] = maximum
        rows.append(row)
        try:
            if path == "/generate":
                prompts = len(body["input_ids"]) if isinstance(body["input_ids"][0], list) else 1
                params = body.get("sampling_params", {})
                values = [p.get("n", 1) for p in params] if isinstance(params, list) else [params.get("n", 1)]
                ns = [scope["validate_n"](n) for n in values]
                if any(n != ns[0] for n in ns):
                    raise ValueError("unequal n")
                n = ns[0]
            else:
                prompts = 1
                n = body.get("n", 1)
                if not 1 <= n <= 128:
                    raise ValueError("OpenAI fixed bound")
                scope["validate_n"](n)
            if native_limit:
                raise ValueError("native uint32 width")
            expected.append(dict(n=n, prompts=prompts))
        except (ValueError, TypeError):
            expected.append(dict(error=True))

    for maximum in [None, -7, -1, 0, 1, 2, 128, 4096, 200000]:
        for n in [-1, 0, 1, 2, 128, 129, 4096, 4097, 131073, None, True, False, 1.0, "2", [], {}]:
            for ids in [[0], [[0], [1]]]:
                add(maximum, "/generate", dict(input_ids=ids, sampling_params=dict(n=n)))
        for params in [{}, [{}, {}], [dict(n=2), dict(n=2)], [dict(n=1), dict(n=2)], [dict(n=1), dict(n=None)]]:
            add(maximum, "/generate", dict(input_ids=[[0], [1]], sampling_params=params))
        add(maximum, "/generate", dict(input_ids=[0]))
        for path, prompt in [("/v1/completions", dict(prompt=[0])),
                             ("/v1/chat/completions", dict(messages=[dict(role="user", content="ab")]))]:
            for n in [1, 2, 128, 129]:
                add(maximum, path, dict(**prompt, n=n, max_tokens=1))
    for n in [2**32, 2**63, 10**100]:
        add(-1, "/generate", dict(input_ids=[0], sampling_params=dict(n=n)), native_limit=True)
    with tempfile.TemporaryDirectory(prefix="sample-cap-") as scratch:
        subprocess.run([sys.argv[2], "--fixture", scratch], check=True)
        actual = [json.loads(line) for line in subprocess.check_output(
            [sys.argv[1], scratch], input="".join(json.dumps(row) + "\n" for row in rows), text=True).splitlines()]
    assert len(actual) == len(expected), (len(actual), len(expected))
    assert actual == expected, [(row, a, b) for row, a, b in zip(rows, actual, expected) if a != b]
    # The CLI accepts signed integer caps and rejects non-integers/overflow.
    command = [sys.argv[3], "--model", "fixture", "--artifacts", "fixture", "--max-batch-reqs-per-http-req"]
    for invalid in ["1.0", "true", "", str(2**63), str(-2**63 - 1)]:
        result = subprocess.run(command + [invalid], capture_output=True, text=True)
        assert result.returncode != 0, invalid
    print(json.dumps(dict(status="pass", admission_cases=len(rows), invalid_flags=5,
                         sampling_params_sha256=hashlib.sha256(raw).hexdigest())))
    return 0


if __name__ == "__main__":
    sys.exit(main())
