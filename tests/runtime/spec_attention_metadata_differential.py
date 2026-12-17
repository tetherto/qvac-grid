"""Upstream's uniform EAGLE query hint and unsupported GDN compact-verify boundary."""
import ast
import hashlib
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace as NS


def main():
    source = os.environ.get("QVAC_GRID_TEST_UPSTREAM_SOURCE")
    if not source:
        print("QVAC_GRID_TEST_SKIPPED: upstream source missing")
        return 77
    root = Path(source) / "python/sglang/srt/layers/attention"
    def load(relative, digest, name, scope):
        data = (root / relative).read_bytes()
        assert hashlib.sha256(data).hexdigest() == digest, relative
        tree = ast.parse(data)
        function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
        exec(compile(ast.Module(body=[function], type_ignores=[]), relative, "exec"), scope)
        return scope[name]
    uniform = load("flashinfer_backend.py",
        "ebfcd7ea598ee6553db02ac96f0d9d73ef1a40a6ea3478701c1f846d237cf029",
        "_verify_plan_uniform_q_len", {"Optional": __import__("typing").Optional,
                                     "SpecInputType": NS(EAGLE_VERIFY="eagle")})
    count = 0
    for width in (1, 2, 3, 4, 17, 32, 65):
        for rows in (1, 2, 8, 32):
            expected = uniform(NS(spec_input_type="eagle", num_tokens_per_req=width))
            for mode in (1, 2, 5, 7):  # EXTEND, DECODE, TARGET_VERIFY, PREBUILT
                qo = [str(i * width) for i in range(rows + 1)]
                actual = subprocess.check_output([sys.argv[1], "--verify-q-len", str(mode), *qo], text=True).strip()
                assert int(actual) == (expected if mode == 5 else 0), (width, rows, mode, actual)
                count += 1
    assert uniform(None) is None
    assert uniform(NS(spec_input_type="draft", num_tokens_per_req=4)) is None
    for qo in ([0, 0], [1, 3], [0, 2, 3], [0, 2, 1], [0, -1], [0]):
        actual = subprocess.check_output([sys.argv[1], "--verify-q-len", "5", *map(str, qo)], text=True).strip()
        assert actual == "rejected", (qo, actual)
        count += 1
    scope = {"ModelRunner": object, "ragged_verify_compact_enabled": lambda: True}
    validate = load("linear/gdn_backend.py",
        "b4ff5027db4a8156096c2c6336a41ed50e81f6bbfcd74514556fdd8e162571a4",
        "_validate_gdn_target_verify_layout", scope)
    for draft in (False, True):
        for ragged in (False, True):
            for compact in (False, True):
                scope["ragged_verify_compact_enabled"] = lambda: compact
                rejected = False
                try:
                    validate(NS(is_draft_worker=draft,
                                spec_algorithm=NS(supports_ragged_verify=lambda: ragged)))
                except ValueError:
                    rejected = True
                assert rejected == (not draft and ragged and compact)
                count += 1
    print(f"{count} T verify metadata/boundary comparisons passed; source SHA-256 verified")
    return 0


if __name__ == "__main__":
    sys.exit(main())
