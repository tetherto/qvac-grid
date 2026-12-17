"""Real cache ownership against SGLang's checkpoint selection/defer methods."""
import ast
import hashlib
import itertools
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace as NS


def main():
    root = os.environ.get("QVAC_GRID_TEST_UPSTREAM_SOURCE")
    path = Path(root or "") / "python/sglang/srt/mem_cache/unified_cache/components/mamba.py"
    if not root or not path.is_file():
        print("QVAC_GRID_TEST_SKIPPED: target Mamba component missing")
        return 77
    source = path.read_bytes()
    assert hashlib.sha256(source).hexdigest() == (
        "b51f7c83cd18c2a5585563867e3d5b7914b6e9fb6ac425710e5b27bd110fef91"
    ), "not the T Mamba component"
    cls = next(n for n in ast.parse(source).body if isinstance(n, ast.ClassDef)
               and n.name == "MambaComponent")
    body = ast.parse("from __future__ import annotations").body
    body += [n for n in cls.body if getattr(n, "name", None) in
             {"_select_finished_checkpoint", "_defers_checkpoint"}]
    ns = {"get_disagg": lambda: NS(disaggregation_mode="null")}
    exec(compile(ast.fix_missing_locations(ast.Module(body=body, type_ignores=[])),
                 str(path), "exec"), ns)
    cases, expected = [], []
    # Exercise both strategies, levels, overlap buffers, fork/chunk/end and
    # overshot tracking slots. The oracle executes the verified reference
    # methods; the native process performs allocation, insertion, retirement and
    # flush.
    for extra, level, buffers, finished in itertools.product((0, 1), (2, 3), (1, 2), (0, 1)):
        for key_len, latest, prev, branch in itertools.product(
                (4, 6, 8), (None, 0, 2, 4, 6, 8), (None, 2, 4), (None, 2, 4, 6, 8)):
            if not finished and latest is not None and latest > key_len:
                continue  # running checkpoints cannot exceed the published key
            for keep in range(buffers):
                pool = NS(mamba_ping_pong_track_buffer_size=buffers,
                          get_mamba_ping_pong_keep_idx=lambda req: keep,
                          get_mamba_ping_pong_other_idx=lambda idx: (idx + 1) % buffers)
                obj = NS(checkpoints_level=level,
                         cache=NS(req_to_token_pool=pool, is_swa_enabled=False))
                req = NS(mamba_branching_seqlen=branch, origin_input_ids=list(range(8)),
                         kv=NS(mamba_last_track_seqlen=latest, mamba_prev_track_seqlen=prev))
                selected = ((key_len, 0) if not extra else
                            ns["_select_finished_checkpoint"](obj, req, key_len) if finished else
                            None if latest is None or latest == 0 else (latest, keep))
                cached = selected[0] if selected else 0
                if not finished and ns["_defers_checkpoint"](obj, req, key_len, cached):
                    cached = 0
                states = int(cached > 0)
                expected.append([cached, states, 16 - states, 64 - cached])
                cases.append([extra, level, buffers, finished, 8, key_len,
                              -1 if branch is None else branch,
                              -1 if latest is None else latest,
                              -1 if prev is None else prev, keep])
    result = subprocess.run([sys.argv[1], "--checkpoint-replay"], check=True, text=True,
                            input="".join(" ".join(map(str, c)) + "\n" for c in cases),
                            stdout=subprocess.PIPE)
    actual = [list(map(int, line.split())) for line in result.stdout.splitlines()]
    assert len(actual) == len(expected), (len(actual), len(expected))
    for case, got, want in zip(cases, actual, expected):
        assert got == want, (case, got, want)
    print(f"target_checkpoint_cases={len(cases)} status=pass")
    return 0


if __name__ == "__main__":
    sys.exit(main())
