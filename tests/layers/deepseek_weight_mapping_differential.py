import ast
import os
from pathlib import Path
import subprocess
import sys
sys.path.append(str(Path(__file__).resolve().parents[2] / "tools"))
from sglang_commit import SGLANG_COMMIT  # noqa: E402
source = Path(os.environ.get('QVAC_GRID_TEST_UPSTREAM_SOURCE', ''))
replay = Path(sys.argv[1])
if not source.is_dir() or not replay.is_file():
    print('QVAC_GRID_TEST_SKIPPED: upstream source or replay missing')
    sys.exit(77)
try:
    code = subprocess.check_output(['git', '-C', str(source), 'show',
        f'{SGLANG_COMMIT}:python/sglang/srt/models/deepseek_v4.py'],
        text=True, stderr=subprocess.DEVNULL)
except (subprocess.CalledProcessError, FileNotFoundError):
    print('QVAC_GRID_TEST_SKIPPED: pinned upstream Git object missing')
    sys.exit(77)
node = next(n for n in ast.parse(code).body if isinstance(n, ast.AnnAssign)
            and isinstance(n.target, ast.Name) and n.target.id == 'DEEPSEEK_V4_STACKED_PARAMS_MAPPING')
expected = [' '.join(map(str, row)) for row in ast.literal_eval(node.value)]
got = subprocess.check_output([str(replay), '--mapping'], text=True).splitlines()
assert got == expected, (got, expected)
subprocess.run([str(replay)], check=True)
print('PASS pinned non-expert stacked mapping')
