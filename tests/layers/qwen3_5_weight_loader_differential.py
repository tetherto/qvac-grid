#!/usr/bin/env python3
"""CPU differential against upstream model load_weights, including TP shard bytes."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile

venv, replay, harness = sys.argv[1:]
python = Path(venv) / 'bin/python'
if not python.exists():
    print('QVAC_GRID_TEST_SKIPPED: upstream virtualenv unavailable')
    sys.exit(0)
with tempfile.TemporaryDirectory(prefix='qvac-grid-weight-loader-') as scratch:
    subprocess.run([str(python), harness, '--out', scratch], check=True,
                   env=dict(os.environ, CUDA_VISIBLE_DEVICES=''))
    result = subprocess.run([replay, scratch], text=True, capture_output=True)
    print(result.stdout, end='')
    print(result.stderr, end='', file=sys.stderr)
    result.check_returncode()
    assert 'Parameter model.unknown_tensor not found in params_dict' in result.stderr
    assert 'q_proj.bias not found' not in result.stderr
