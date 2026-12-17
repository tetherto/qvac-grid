#!/usr/bin/env python3
"""Run SGLang's real finished-checkpoint selector on CPU.

Only the request metadata and pool slot lookup are faked; the selection method
comes from the real class, without copying or translating its body.
"""
import json
import os
from pathlib import Path
import subprocess
from types import SimpleNamespace

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["SGLANG_RUST_BUILD_MODE"] = "never"
import sglang
from sglang.srt.mem_cache.unified_cache.components.mamba import MambaComponent
import sys
sys.path.append(str(Path(__file__).resolve().parents[2] / "tools"))
from sglang_commit import SGLANG_COMMIT  # noqa: E402

PIN = SGLANG_COMMIT
source = Path(sglang.__file__).resolve().parents[2]
revision = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
assert revision == PIN, (revision, PIN)
component = MambaComponent.__new__(MambaComponent)
component.cache = SimpleNamespace(req_to_token_pool=SimpleNamespace(
    mamba_ping_pong_track_buffer_size=2,
    get_mamba_ping_pong_keep_idx=lambda req: 1,
    get_mamba_ping_pong_other_idx=lambda idx: 1 - idx))
for page in (1, 4, 64):
    for previous in (0, 1):
        for verify in (0, 1):
            for retained in (32, 96, 128):
                req = SimpleNamespace(kv=SimpleNamespace(
                    mamba_last_track_seqlen=128,
                    mamba_prev_track_seqlen=64 if previous else None))
                selected = component._select_finished_checkpoint(req, retained)
                length = selected[0] if selected is not None else 0
                kept = "none" if selected is None else "latest" if selected[1] == 1 else "previous"
                print(json.dumps(dict(page=page, previous=previous, verify=verify,
                                      retained=retained, length=length, kept=kept)))
