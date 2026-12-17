#!/usr/bin/env python3
"""Compare native lifecycle to pinned MambaComponent prepare/cleanup on CPU."""
import json
import os
from pathlib import Path
import subprocess
import sys
venv, native, reference = map(Path, sys.argv[1:4])
python = venv / 'bin/python'
if not all(p.exists() for p in (python, native, reference)):
    print('QVAC_GRID_TEST_SKIPPED: no-buffer differential inputs missing')
    sys.exit(77)
env = dict(os.environ, CUDA_VISIBLE_DEVICES='', PYTHONDONTWRITEBYTECODE='1',
           SGLANG_RUST_BUILD_MODE='never')
want = subprocess.check_output([str(python), str(reference)], env=env, text=True)
got = subprocess.check_output([str(native)], text=True)
assert [json.loads(x) for x in want.splitlines()] == [json.loads(x) for x in got.splitlines()], (want, got)
print(f'no_buffer_cases={len(want.splitlines())} status=pass')
