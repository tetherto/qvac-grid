"""Exercise a running optimized server against a preserved matching-TP reference."""
import argparse
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
sys.path.insert(0, str(Path(__file__).parents[2] / 'tools/upstream_reference'))
import prefix_cache_serving
import graph_bucket_serving

p = argparse.ArgumentParser()
p.add_argument('suite', choices=['prefix', 'graph'])
p.add_argument('tp', type=int)
a = p.parse_args()
prefix = f'QVAC_GRID_TEST_{a.suite.upper()}_TP{a.tp}'
reference = Path(os.environ[prefix + '_REFERENCE'])
probe = Path(os.environ[f'QVAC_GRID_TEST_QWEN3_5_TP{a.tp}_PROBE'])
for path in (reference, probe):
    if not path.is_file():
        print(f'QVAC_GRID_TEST_SKIPPED: missing {path}')
        raise SystemExit(0)
root = os.environ.get('QVAC_GRID_TEST_OUTPUT_ROOT', os.getcwd())
Path(root).mkdir(parents=True, exist_ok=True)
out = Path(tempfile.mkdtemp(prefix=f'{a.suite}-tp{a.tp}-', dir=root)) / 'result.json'
args = SimpleNamespace(url=os.environ[f'QVAC_GRID_TEST_NATIVE_TP{a.tp}_URL'], probe=probe,
    out=out, kv_capacity=int(os.environ['QVAC_GRID_TEST_KV_CAPACITY']),
    chunk=int(os.environ['QVAC_GRID_TEST_PREFILL_CHUNK']), batches=[1, 2, 3, 4, 5, 8, 2, 1])
args.cancel_reuse = os.environ.get('QVAC_GRID_TEST_CANCEL_REUSE') == '1'
(prefix_cache_serving if a.suite == 'prefix' else graph_bucket_serving).record(args)
verdict = prefix_cache_serving.compare(json.loads(reference.read_text()), json.loads(out.read_text()))
print(json.dumps(verdict, indent=2), '\nevidence:', out)
raise SystemExit(0 if verdict['status'] == 'pass' else 1)
