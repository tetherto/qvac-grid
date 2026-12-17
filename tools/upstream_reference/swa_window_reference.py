#!/usr/bin/env python3
"""Execute SGLang's SWA retirement function with CPU request rows."""
import json
import os
from pathlib import Path
import subprocess
from types import SimpleNamespace

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["SGLANG_RUST_BUILD_MODE"] = "never"
import torch
import sglang
from sglang.srt.mem_cache.base_swa_memory_pool import BaseSWAKVPool
from sglang.srt.mem_cache.kv.advance import retire_window_rows
import sys
sys.path.append(str(Path(__file__).resolve().parents[2] / "tools"))
from sglang_commit import SGLANG_COMMIT  # noqa: E402

PIN = SGLANG_COMMIT
source = Path(sglang.__file__).resolve().parents[2]
revision = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
assert revision == PIN, (revision, PIN)

class KV:
    holds_kv = True
    cache_protected_len = 0
    req_pool_idx = 0
    end = 0
    def get_evicted_seqlen(self, sub_pool):
        assert sub_pool == BaseSWAKVPool.WINDOW_SUB_POOL, sub_pool
        return self.end
    def set_evicted_seqlen(self, sub_pool, value):
        assert sub_pool == BaseSWAKVPool.WINDOW_SUB_POOL, sub_pool
        self.end = value
    def window_dead_lo(self, page_size):
        return self.cache_protected_len

for page in (1, 4, 64, 256):
    for window in (4, 13, 128, 200):
        for shares in (0, 1):
            for offset in (0, 1, page - 1, (page - 1 - (window + 512) % page) % page):
                pre_len = window + 512 + offset
                req = SimpleNamespace(kv=KV())
                row = torch.arange(pre_len + 1, dtype=torch.int64).unsqueeze(0)
                freed = []
                def free(indices, start_pos):
                    freed.extend(indices.tolist())
                retire_window_rows(
                    req, pre_len, window_sub_pool=BaseSWAKVPool.WINDOW_SUB_POOL,
                    sliding_window_size=window, page_size=page,
                    req_to_token_pool=SimpleNamespace(req_to_token=row),
                    token_to_kv_pool_allocator=SimpleNamespace(free_swa_segment=free),
                    supports_prefix_sharing=bool(shares))
                assert freed == list(range(req.kv.end)), freed
                print(json.dumps(dict(page=page, window=window, shares=shares,
                                      pre_len=pre_len, end=req.kv.end)))
