#!/usr/bin/env python3
"""CPU oracle/replay; scratch always lives under ~/temp, never system temp."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile

venv, replay, harness = sys.argv[1:4]
python = Path(venv) / 'bin/python'
if not python.is_file() or not Path(replay).is_file():
    print('QVAC_GRID_TEST_SKIPPED: upstream venv or replay missing')
    sys.exit(77)
scratch_root = Path(os.environ.get('TMPDIR', str(Path.home() / 'temp')))
scratch_root.mkdir(exist_ok=True)
cuda = '--complex-cuda' in sys.argv[4:]
env = dict(os.environ, CUDA_DISABLE_PTX_JIT='1',
           PYTHONDONTWRITEBYTECODE='1', TMPDIR=str(scratch_root))
if not cuda:
    env['CUDA_VISIBLE_DEVICES'] = ''
else:
    available = subprocess.run([str(python), '-c', 'import torch; raise SystemExit(0 if torch.cuda.is_available() else 77)'], env=env)
    if available.returncode:
        print('QVAC_GRID_TEST_SKIPPED: CUDA unavailable')
        sys.exit(77)
with tempfile.TemporaryDirectory(dir=scratch_root, prefix='qvac-grid-rope-') as scratch:
    subprocess.run([str(python), harness, '--out', scratch] + (['--complex-cuda'] if cuda else []), check=True, env=env)
    subprocess.run([replay, scratch], check=True, env=env)
