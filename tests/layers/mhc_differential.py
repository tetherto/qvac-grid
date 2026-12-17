"""Run SGLang's bucket functions on CPU, compare native dispatch."""
import ast
import os
from pathlib import Path
import subprocess
import sys
import types
sys.path.append(str(Path(__file__).resolve().parents[2] / "tools"))
from sglang_commit import SGLANG_COMMIT  # noqa: E402

source = Path(os.environ.get('QVAC_GRID_TEST_UPSTREAM_SOURCE', ''))
replay = Path(sys.argv[1])
pin = SGLANG_COMMIT
if not source.is_dir() or not replay.is_file():
    print('QVAC_GRID_TEST_SKIPPED: upstream checkout or native replay missing')
    sys.exit(77)
try:
    code = subprocess.check_output(['git', '-C', str(source), 'show',
        pin + ':python/sglang/kernels/ops/layernorm/mhc.py'], text=True,
        stderr=subprocess.DEVNULL)
except (subprocess.CalledProcessError, FileNotFoundError):
    print('QVAC_GRID_TEST_SKIPPED: pinned upstream Git object missing')
    sys.exit(77)
names = {'_compute_num_split_for_mhc_pre', 'get_mhc_pre_token_count_representatives'}
functions = [n for n in ast.parse(code).body if isinstance(n, ast.FunctionDef) and n.name in names]
assert len(functions) == 2
for f in functions:
    f.decorator_list = []
    f.returns = None
    for arg in f.args.args:
        arg.annotation = None
sms = 1
# The reference bucket function reads the device SM count from current_arch().
scope = {'current_arch': lambda: types.SimpleNamespace(num_sms=sms)}
exec(compile(ast.Module(body=functions, type_ignores=[]), '<pinned mhc>', 'exec'), scope)
cases = 0
for sms in (1, 78, 114, 132):
    for width in (128, 3072, 16384, 28672):
        for limit in (1, 32, 64, 65, 129, 4096, 16384):
            expected = '\n'.join(f'{n}:{scope["_compute_num_split_for_mhc_pre"](n,width)}'
                for n in scope['get_mhc_pre_token_count_representatives'](limit,width))
            got = subprocess.check_output([str(replay),str(limit),str(width),str(sms)],text=True).strip()
            assert got == expected, (sms,width,limit,got,expected)
            cases += 1
subprocess.run([str(replay)], check=True)
print(f'PASS {cases} pinned-upstream mHC bucket differentials')
