"""Compare native sampling to unchanged, hash-verified SGLang functions."""
import ast
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import random
import subprocess
import sys


def upstream_functions():
    source = os.environ.get("QVAC_GRID_TEST_UPSTREAM_SOURCE")
    if not source:
        return None
    source = Path(source)
    files = {
        "python/sglang/srt/multimodal/processors/qwen_vl.py": "017f7727c7650bba3e24857f27d8789c58762cba2d8dbe69816950045a349727",
        "python/sglang/srt/multimodal/media_io.py": "ec4abcd3058706026a9e11ebe9bfd07b42c5c0905faac65fca7b7c5a3e810876",
    }
    import numpy as np
    ns = dict(np=np, math=math, logger=logging.getLogger(__name__), FRAME_FACTOR=2,
              FPS=2.0, FPS_MIN_FRAMES=4, FPS_MAX_FRAMES=768)
    functions = {"round_by_factor", "ceil_by_factor", "floor_by_factor",
                 "smart_nframes", "sample_video_frames"}
    for name, digest in files.items():
        path = source/name
        if not path.is_file():
            return None
        raw = path.read_bytes()
        if digest is not None:
            assert hashlib.sha256(raw).hexdigest() == digest, name
        nodes = [node for node in ast.parse(raw).body
                 if isinstance(node, ast.FunctionDef) and node.name in functions]
        exec(compile(ast.Module(body=nodes, type_ignores=[]), name, "exec"), ns)
    return ns


def main():
    venv = os.environ.get("QVAC_GRID_TEST_UPSTREAM_VENV")
    python = str(Path(venv, "bin/python")) if venv else None
    if python and not Path(python).is_file():
        print("QVAC_GRID_TEST_SKIPPED: T Python required")
        return 77
    # Venv executables may resolve to the same base Python but use different
    # site-packages; compare invocation paths rather than symlink targets.
    if venv and Path(sys.prefix).resolve() != Path(venv).resolve():
        os.execv(python, [python, *sys.argv])
    ns = upstream_functions()
    if ns is None:
        print("QVAC_GRID_TEST_SKIPPED: T source required")
        return 77
    import numpy as np
    cases, expected = [], []
    random.seed(71)
    for total in [1, 2, 3, 4, 7, 31, 256, 769, 1001, 8193]:
        for fps in [0.5, 2, 23.976, 25, 29.97, 60]:
            for options in [{}, {"fps": 0}, {"fps": 1.5}, {"fps": 70},
                            {"min_frames": 7, "max_frames": 9},
                            {"min_frames": 99, "max_frames": 2},
                            *[{"nframes": n} for n in [0, 1, 2, 3, 5, 7, 9, 768]],
                            {"nframes": 4, "fps": 2}]:
                cases.append(dict(op="qwen", total=total, fps=fps, options=options))
                try:
                    count = ns["smart_nframes"](options, total, fps)
                    expected.append(dict(count=count, indices=np.unique(
                        np.linspace(0, total-1, num=count, dtype=np.int64)).tolist()))
                except (ValueError, AssertionError):
                    expected.append(None)
    for _ in range(1000):
        total, fps = random.randint(1, 10000), random.choice([0, .5, 23.976, 25, 60])
        desired, maximum = random.choice([0, .25, 2, 30, 100]), random.randint(0, 1000)
        cases.append(dict(op="sample", total=total, fps=fps, desired=desired, maximum=maximum))
        class Video:
            avg_fps = fps
            def __len__(self): return total
        expected.append(dict(indices=ns["sample_video_frames"](
            Video(), desired_fps=desired, max_frames=maximum)))
    result = subprocess.run([sys.argv[1]], input="".join(json.dumps(c)+"\n" for c in cases),
                            text=True, capture_output=True, check=True)
    actual = [json.loads(line) for line in result.stdout.splitlines()]
    assert len(actual) == len(expected), result.stderr
    for case, a, e in zip(cases, actual, expected):
        assert ("error" in a) if e is None else a == e, (case, a, e)
    print(f"video sampling: {len(cases)} exact T cases")
    return 0


if __name__ == "__main__":
    sys.exit(main())
