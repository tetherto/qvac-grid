"""CTest wrapper for FlashInfer's unmodified autotuner and complete tactic set."""
import os
from pathlib import Path
import runpy
import sys

# Explicit build target supplied by the test environment, never a model/host
# special case. Missing input is skipped by the repository's CTest wrapper.
os.environ['TORCH_CUDA_ARCH_LIST'] = os.environ['QVAC_GRID_TEST_AUTOTUNE_ARCH']
sys.argv = ['flashinfer_autotune_probe.py', '--m', '128', '--n', '256', '--k', '256']
runpy.run_path(str(Path(__file__).parents[2] / 'tools/benchmark/flashinfer_autotune_probe.py'), run_name='__main__')
