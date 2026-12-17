#!/usr/bin/env python3
"""CTest wrapper: missing upstream environment is a skip; scratch stays in ~/temp."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile

venv, replay, harness = sys.argv[1:4]
python = Path(venv) / 'bin/python'
if not python.is_file():
    print('QVAC_GRID_TEST_SKIPPED: upstream virtualenv is unavailable')
    sys.exit(77)
scratch_root = Path.home() / 'temp'
scratch_root.mkdir(exist_ok=True)
env = dict(os.environ, CUDA_VISIBLE_DEVICES='', TMPDIR=str(scratch_root))
with tempfile.TemporaryDirectory(prefix='logits-', dir=scratch_root) as scratch:
    subprocess.run([str(python), harness, '--out', scratch], check=True, env=env)
    sys.exit(subprocess.run([replay, scratch], env=env).returncode)
