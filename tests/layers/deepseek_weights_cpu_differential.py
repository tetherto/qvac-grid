"""Compare all loaded target compression kinds and DSpark non-expert tensors on the requested device."""
import json
import os
from pathlib import Path
import subprocess
import sys
model, candidate, output = map(Path, sys.argv[1:4])
baseline = Path(os.environ.get('QVAC_GRID_TEST_WEIGHT_BASELINE', ''))
if not model.is_dir() or not candidate.is_file() or not baseline.is_file():
    print('QVAC_GRID_TEST_SKIPPED: model or weight replay executable missing')
    sys.exit(77)
output.mkdir(parents=True, exist_ok=True)
device = sys.argv[4] if len(sys.argv) > 4 else 'cpu'
env = dict(os.environ, CUDA_DISABLE_PTX_JIT='1')
if device == 'cpu':
    env['CUDA_VISIBLE_DEVICES'] = ''
count = 0
for rank in range(4):
    records = []
    for label, binary in [('main', baseline), ('candidate', candidate)]:
        result = subprocess.run([str(binary), str(model), str(rank), device], check=False,
                                capture_output=True, text=True, env=env)
        (output / f'{label}-{rank}.txt').write_text(result.stdout)
        (output / f'{label}-{rank}.stderr').write_text(result.stderr)
        result.check_returncode()
        records.append(result.stdout.splitlines())
    assert records[0] and records[0] == records[1], f'rank {rank} weight mismatch'
    names = [line.split()[0] for line in records[0]]
    assert len(names) == len(set(names)), 'duplicate parameters in replay'
    count += len(names)
(output / 'summary.json').write_text(json.dumps({'exact_parameter_hashes': count, 'ranks': 4, 'device': device}) + '\n')
print(f'PASS {count} exact non-expert tensor hashes across TP4 ranks; {device} parameter loading only')
