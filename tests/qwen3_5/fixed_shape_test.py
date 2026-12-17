"""Replay a recorded SGLang computational-shape fixture using native runners."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile

binary, model, manifest, tp = sys.argv[1:]
fixture = Path(os.environ[f'QVAC_GRID_TEST_FIXED_SHAPE_TP{tp}_FIXTURE'])
for path in (Path(model),Path(manifest),fixture):
    if not path.exists():
        print(f'QVAC_GRID_TEST_SKIPPED: missing {path}')
        raise SystemExit(0)
root = os.environ.get('QVAC_GRID_TEST_OUTPUT_ROOT', os.getcwd())
Path(root).mkdir(parents=True,exist_ok=True)
output=Path(tempfile.mkdtemp(prefix=f'fixed-tp{tp}-',dir=root))/'native.jsonl'
subprocess.run([binary,model,manifest,str(fixture),tp,str(output)],check=True)
sys.path.insert(0,str(Path(__file__).parents[2]/'tools/benchmark'))
from fixed_evidence import native_allocation_errors,read_rows
errors=native_allocation_errors(read_rows(output))
if errors:raise RuntimeError('; '.join(errors))
comparison=Path(__file__).parents[2]/'tools/benchmark/compare_fixed_shape.py'
raise SystemExit(subprocess.run([sys.executable,str(comparison),str(fixture),str(output),
                                '--output',str(output.with_name('comparison.json'))]).returncode)
