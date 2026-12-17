"""Byte hashes for all mHC dispatch paths, baseline twice then candidate."""
import os
from pathlib import Path
import subprocess
import sys
model, package, candidate, device, output = sys.argv[1:6]
baseline = Path(os.environ.get('QVAC_GRID_TEST_MHC_BASELINE', ''))
if not baseline.is_file():
    print('QVAC_GRID_TEST_SKIPPED: baseline mHC replay missing')
    sys.exit(77)
output = Path(output)
output.mkdir(parents=True, exist_ok=True)
records = []
for label, exe in [('main1', str(baseline)), ('main2', str(baseline)), ('candidate', candidate)]:
    run = subprocess.run([exe, model, str(Path(package)/'manifest.json'), package, device],
                         check=True, capture_output=True, text=True)
    (output / f'{label}.stdout').write_text(run.stdout)
    (output / f'{label}.stderr').write_text(run.stderr)
    rows = [line.split() for line in run.stdout.splitlines() if line.startswith('RESULT ')]
    assert [int(row[1]) for row in rows] == [1, 2, 8, 32, 33, 48, 256, 257]
    assert all(len(row) == 14 for row in rows)
    records.append(rows)
assert records[0] == records[1], 'baseline mHC hashes vary across launches'
assert records[2] == records[0], 'candidate mHC dispatch numerical mismatch'
print('PASS 96 mHC tensor hashes; two exact baseline launches and candidate')
