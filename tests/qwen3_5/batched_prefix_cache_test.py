"""Replay SGLang's recorded cold/cache-hit/flush lifecycle through native HTTP."""
import json
import os
from pathlib import Path
import sys
import tempfile
sys.path.insert(0, str(Path(__file__).parents[2] / 'tools/upstream_reference'))
from batched_prefix_cache_serving import record, compare

tp = sys.argv[1]
reference = Path(os.environ[f'QVAC_GRID_TEST_BATCHED_PREFIX_TP{tp}_REFERENCE'])
if not reference.is_file():
    print(f'QVAC_GRID_TEST_SKIPPED: missing {reference}')
    raise SystemExit(0)
root = Path(os.environ.get('QVAC_GRID_TEST_OUTPUT_ROOT', os.getcwd()))
root.mkdir(parents=True, exist_ok=True)
output = Path(tempfile.mkdtemp(prefix=f'batched-prefix-tp{tp}-', dir=root))
expected = json.loads(reference.read_text())
results = []
# Reuse the same process and captured graphs across allocator/cache resets.
# The regression escaped five-cycle checks; the 100-cycle diagnostic caught
# it four times. Retain every cycle: a later pass cannot replace a failure.
for cycle in range(100):
    actual = record(os.environ[f'QVAC_GRID_TEST_NATIVE_TP{tp}_URL'], expected['request'],
                    output / f'native-{cycle}.json')
    result = compare(expected, actual)
    results.append(result)
    (output / f'comparison-{cycle}.json').write_text(json.dumps(result, indent=2))
    print(f'cycle={cycle}', json.dumps(result, indent=2), '\nevidence:', output, flush=True)
raise SystemExit(any(result['status'] != 'pass' for result in results))
