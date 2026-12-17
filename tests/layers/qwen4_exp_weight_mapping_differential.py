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
        f'{SGLANG_COMMIT}:python/sglang/srt/models/qwen4_exp.py'],
        text=True, stderr=subprocess.DEVNULL)
except (subprocess.CalledProcessError, FileNotFoundError):
    print('QVAC_GRID_TEST_SKIPPED: pinned upstream Git object missing')
    sys.exit(77)
node = next(n for n in ast.walk(ast.parse(code)) if isinstance(n, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == 'stacked_params_mapping' for t in n.targets))
rows = ast.literal_eval(node.value)
expected = [' '.join([a, b, ','.join(map(str, c)) if isinstance(c, tuple) else str(c)]) for a, b, c in rows]
got = subprocess.check_output([str(replay), '--mapping'], text=True).splitlines()
assert got == expected, (got, expected)
print('PASS pinned Qwen4Exp non-expert stacked mapping: 9 entries')
