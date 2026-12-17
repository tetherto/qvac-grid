"""Run the production native sampler against a retained fixed-shape reference."""
import os
import json
from pathlib import Path
import subprocess
import sys
import tempfile
binary,manifest=sys.argv[1:]
fixture=Path(os.environ['QVAC_GRID_TEST_CONTROLLED_SAMPLING_FIXTURE'])
reference=fixture.parent/'sampling-upstream.json'
for path in (fixture,reference,Path(manifest)):
    if not path.exists():
        print(f'QVAC_GRID_TEST_SKIPPED: missing {path}');raise SystemExit(0)
if json.loads(fixture.read_text()).get('schema',1)<2:
    print('QVAC_GRID_TEST_SKIPPED: schema-2 reference with per-row histograms required');raise SystemExit(0)
root=Path(os.environ.get('QVAC_GRID_TEST_OUTPUT_ROOT',os.getcwd()));root.mkdir(parents=True,exist_ok=True)
out=Path(tempfile.mkdtemp(prefix='sampling-',dir=root))
subprocess.run([binary,manifest,str(fixture),str(out/'native.json')],check=True)
program=Path(__file__).parents[2]/'tools/benchmark/compare_controlled_sampling.py'
raise SystemExit(subprocess.run([sys.executable,str(program),str(fixture),str(reference),str(out/'native.json'),'--output',str(out/'comparison.json')]).returncode)
