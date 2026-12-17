"""GLM5-Next Marlin MoE replay against a fixture recorded live from SGLang.

  marlin_differential.py <qvac_grid_glm5_next_marlin_replay>

Runs tests/glm5_next/marlin_fixture.py in the reference environment
(QVAC_GRID_TEST_UPSTREAM_VENV, sources verified against
QVAC_GRID_TEST_UPSTREAM_SOURCE) on the GLM5-Next checkpoint, then replays the
recorded fixture through the native Marlin path with the glm5_next package.
"""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def main():
    venv = os.environ.get('QVAC_GRID_TEST_UPSTREAM_VENV')
    source = os.environ.get('QVAC_GRID_TEST_UPSTREAM_SOURCE')
    model = os.environ.get('QVAC_GRID_TEST_GLM5_NEXT_MODEL')
    artifacts = os.environ.get('QVAC_GRID_TEST_ARTIFACTS')
    if not venv or not source or not model or not artifacts or not os.environ.get('TMPDIR'):
        print('QVAC_GRID_TEST_SKIPPED: upstream venv/source, GLM model/artifacts or TMPDIR missing')
        return 77
    python = str(Path(venv, 'bin/python'))
    if Path(sys.prefix).resolve() != Path(venv).resolve():
        return subprocess.run([python, __file__, *sys.argv[1:]]).returncode
    import sglang
    root = Path(sglang.__file__).resolve().parent
    files = ['srt/layers/linear.py', 'srt/layers/parameter.py',
             'srt/layers/quantization/modelopt_quant.py', 'srt/layers/quantization/fp8.py',
             'srt/layers/moe/topk.py', 'srt/layers/moe/hash_topk.py']
    hashes = {}
    for name in files:
        actual = (root/name).read_bytes()
        assert actual == (Path(source)/'python/sglang'/name).read_bytes(), name
        hashes[name] = hashlib.sha256(actual).hexdigest()
    print(json.dumps(dict(source_sha256=hashes)), flush=True)
    replay = sys.argv[1]
    with tempfile.TemporaryDirectory(prefix='marlin-', dir=os.environ['TMPDIR']) as directory:
        subprocess.run([python, str(Path(__file__).with_name('marlin_fixture.py')), model, directory],
                       check=True)
        return subprocess.run([replay, str(Path(artifacts)/'sm90/glm5_next/manifest.json'),
                               directory, '0']).returncode


if __name__ == '__main__':
    sys.exit(main())
