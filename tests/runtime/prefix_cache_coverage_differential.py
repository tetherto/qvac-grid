"""Compare the typed lookup cap to the actual pinned cache functions; CPU only."""
import ast
import __future__
from array import array
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import MethodType, SimpleNamespace
from typing import Optional
from unittest.mock import patch
sys.path.append(str(Path(__file__).resolve().parents[2] / "tools"))
from sglang_commit import SGLANG_COMMIT  # noqa: E402

source = Path(os.environ.get("QVAC_GRID_TEST_UPSTREAM_SOURCE", ""))
venv = Path(os.environ.get("QVAC_GRID_TEST_UPSTREAM_VENV", ""))
if not (source / "python").is_dir() or not (venv / "bin/python").is_file():
    raise SystemExit(77)
if Path(sys.prefix).resolve() != venv.resolve():
    raise SystemExit(subprocess.run([str(venv / "bin/python"), *sys.argv]).returncode)
pin = SGLANG_COMMIT
sys.path.insert(0, str(source / "python"))
import sglang.srt.layers.attention.dsv4.unified_kv_gate as gate

hashes = {}
def pinned(relative):
    raw = subprocess.check_output(["git", "-C", str(source), "show", pin+":"+relative])
    assert raw == (source / relative).read_bytes()
    hashes[relative] = hashlib.sha256(raw).hexdigest()
    return ast.parse(raw)

common = pinned("python/sglang/srt/mem_cache/common.py")
unified = pinned("python/sglang/srt/mem_cache/unified_radix_cache.py")
key = next(n for n in common.body if isinstance(n, ast.FunctionDef) and n.name == "_req_radix_key")
cls = next(n for n in unified.body if isinstance(n, ast.ClassDef) and n.name == "UnifiedRadixCache")
tail = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "window_reprefill_tail_tokens")
namespace = dict(BasePrefixCache=object, Req=object, array=array, Optional=Optional,
                 RadixKey=SimpleNamespace)
exec(compile(ast.Module(body=[key, tail], type_ignores=[]), "pinned-cache-functions", "exec",
             flags=__future__.annotations.compiler_flag), namespace)

cases, expected = [], []
# The qualified backend uses FlashMLA, not the separately pruned unified_kv ring.
with patch.object(gate, "is_unified_kv_triton", return_value=False):
    for length in [0, 1, 127, 128, 129, 255, 256, 257, 258, 263, 383, 384, 385, 398, 508, 2048, 2406, 4096]:
        for window in [0, 1, 64, 128, 256, 512]:
            for bounded in [False, True]:
                for owns in [False, True]:
                    for logprobs in [False, True]:
                        for maximum in sorted({0, length//2, max(0, length-1)}):
                            req = SimpleNamespace(extra_key="", cache_salt=None, owns_record=owns,
                                                  return_logprob=logprobs)
                            # One sliding-window component (the tail is the longest window's).
                            cache = SimpleNamespace(
                                window_slots=lambda: [0],
                                components={0: SimpleNamespace(sliding_window_size=window)},
                                decoder_swa_bounded_replay=bounded,
                                session=SimpleNamespace(will_lend_record=lambda r: r.owns_record))
                            cache.window_reprefill_tail_tokens = MethodType(namespace["window_reprefill_tail_tokens"], cache)
                            actual = namespace["_req_radix_key"](cache, req, array("q", range(length)), maximum)
                            cases.append((length, maximum, window if bounded else 0, int(owns)))
                            expected.append(actual.limit)
payload = "".join(" ".join(map(str, row))+"\n" for row in cases)
actual = list(map(int, subprocess.check_output([sys.argv[1]], input=payload, text=True).splitlines()))
assert actual == expected, next((row, a, b) for row, a, b in zip(cases, actual, expected) if a != b)
result = dict(passed=True, exact_cases=len(cases), pin=pin, source_sha256=hashes,
              scope="default/bounded/whole-logprob caps and own-record exemption; FlashMLA backend")
if output := os.environ.get("QVAC_GRID_TEST_PREFIX_CACHE_COVERAGE_OUTPUT"):
    Path(output).write_text(json.dumps(result, indent=2)+"\n")
print(f"PASS {len(cases)} exact pinned prefix-coverage cases")
