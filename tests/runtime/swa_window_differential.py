#!/usr/bin/env python3
"""Compare native SWA request lifecycle with upstream retirement policy."""
import json
import os
from pathlib import Path
import subprocess
import sys

venv, native, reference = map(Path, sys.argv[1:4])
python = venv / "bin/python"
if not all(path.exists() for path in (python, native, reference)):
    print("QVAC_GRID_TEST_SKIPPED: SWA retirement differential inputs missing")
    sys.exit(77)
env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1", SGLANG_RUST_BUILD_MODE="never")
expected_text = subprocess.check_output([str(python), str(reference)], env=env, text=True)
actual_text = subprocess.check_output([str(native), "--swa-retirement"], text=True)
expected = [json.loads(line) for line in expected_text.splitlines()]
actual = [json.loads(line) for line in actual_text.splitlines()]
if len(sys.argv) > 4:
    out = Path(sys.argv[4])
    out.mkdir(parents=True, exist_ok=True)
    (out / "swa-window-upstream.jsonl").write_text(expected_text)
    (out / "swa-window-native.jsonl").write_text(actual_text)
assert len(expected) == len(actual) == 128, (len(expected), len(actual))
for i, (want, got) in enumerate(zip(expected, actual)):
    assert want == got, (i, want, got)
print("swa_window_cases=128 status=pass")
