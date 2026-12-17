#!/usr/bin/env python3
"""The humming spec's measured tuning intervals (kernels/specs/humming_kernels.json
tuning_overrides) and how tools/aot/humming_kernels.py cuts them into the
release heuristic's interval table. CPU only; needs no humming release."""
import copy
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "aot"))
import humming_kernels  # noqa: E402

A = {"block_shape": [8, 128, 64], "mma_type": "mma", "use_stream_k": True}
B = {"block_shape": [16, 128, 128], "mma_type": "wgmma", "use_stream_k": False}
C = {"block_shape": [24, 128, 64], "mma_type": "wgmma", "use_stream_k": True}
X = {"block_shape": [8, 128, 128], "warp_shape": [8, 32, 64], "mma_type": "wgmma",
     "num_stages": 4, "num_ctas_per_sm": 2, "use_stream_k": False}
TABLE = [[0, 808, A], [808, 2464, B], [2464, 1 << 30, C]]
TMA = dict(use_tma_a=False, use_tma_c=False, use_tma_as=False, use_tma_as2=False)
PROBLEM = dict(sm_version=90, num_sms=132, num_experts=384, shape_n=640, shape_k=5120,
               a_dtype="bfloat16", b_dtype="float4e2m1", gemm_type="indexed")


def expect(cond, message):
    if not cond:
        print("FAIL:", message)
        sys.exit(1)


def spliced(overrides, indexed=True):
    return humming_kernels.splice_tuning(copy.deepcopy(TABLE), overrides, indexed, False)


# No override: the release's table is untouched.
expect(spliced([]) == TABLE, "empty override changed the table")

# An override covering whole heuristic intervals replaces and merges them.
x = dict(X, use_f16_accum=False, **TMA)
got = spliced([{"min": 0, "max": 2464, "tuning": X}])
expect(got == [[0, 2464, x], [2464, 1 << 30, C]], f"whole-interval override: {got}")

# A partial override splits the heuristic intervals it cuts.
got = spliced([{"min": 100, "max": 1000, "tuning": X}])
expect(got == [[0, 100, A], [100, 1000, x], [1000, 2464, B], [2464, 1 << 30, C]],
       f"partial override: {got}")

# Dense GEMMs keep the override's TMA flags (the release disables them only when indexed).
got = spliced([{"min": 0, "max": 808, "tuning": X}], indexed=False)
expect(got[0] == [0, 808, dict(X, use_f16_accum=False)], f"dense override: {got}")

# Matching needs every key of the problem.
spec = {"tuning_overrides": [dict(PROBLEM, intervals=[{"min": 0, "max": 2464, "tuning": X}])]}
expect(len(humming_kernels.tuning_overrides(spec, PROBLEM)) == 1, "exact problem did not match")
for key, value in (("num_sms", 114), ("num_experts", 128), ("shape_n", 768), ("sm_version", 100)):
    expect(humming_kernels.tuning_overrides(spec, dict(PROBLEM, **{key: value})) == [],
           f"override matched a different {key}")


def rejects(spec, why):
    try:
        humming_kernels.tuning_overrides(spec, PROBLEM)
    except ValueError:
        return
    expect(False, f"accepted {why}")


rejects({"tuning_overrides": spec["tuning_overrides"] * 2}, "two overrides for one problem")
rejects({"tuning_overrides": [dict(PROBLEM, intervals=[{"min": 0, "max": 900, "tuning": X},
                                                       {"min": 800, "max": 2464, "tuning": X}])]},
        "overlapping intervals")
rejects({"tuning_overrides": [dict(PROBLEM, intervals=[{"min": 5, "max": 5, "tuning": X}])]},
        "an empty interval")

# The shipped spec's overrides are well formed and name a complete problem.
shipped = json.loads((ROOT / "kernels" / "specs" / "humming_kernels.json").read_text())
for entry in shipped.get("tuning_overrides", []):
    problem = {key: entry[key] for key in humming_kernels.TUNING_KEYS}
    expect(humming_kernels.tuning_overrides(shipped, problem), f"shipped override {problem}")
    for interval in entry["intervals"]:
        for key in ("block_shape", "warp_shape", "mma_type", "num_stages", "num_ctas_per_sm",
                    "use_stream_k"):
            expect(key in interval["tuning"], f"shipped override {problem} lacks {key}")
print("humming tuning overrides: ok")
