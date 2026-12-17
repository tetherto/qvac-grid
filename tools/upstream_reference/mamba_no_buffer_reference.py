#!/usr/bin/env python3
"""SGLang MambaComponent no-buffer prepare/cleanup, with CPU storage doubles."""
import json
from types import SimpleNamespace as NS
import torch
# Imports and revision assertion shared with the existing selector reference.
import sglang
import subprocess
from pathlib import Path
from sglang.srt.mem_cache.unified_cache.components.mamba import MambaComponent
from sglang.srt.mem_cache.base_prefix_cache import InsertParams
from sglang.srt.runtime_context import get_exec
from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler
import sys
sys.path.append(str(Path(__file__).resolve().parents[2] / "tools"))
from sglang_commit import SGLANG_COMMIT  # noqa: E402
pin = SGLANG_COMMIT
assert subprocess.check_output(['git', '-C', str(Path(sglang.__file__).resolve().parents[2]),
                                'rev-parse', 'HEAD'], text=True).strip() == pin

class Storage:
    def __init__(self, length):
        self.values = {1: length}
        self.free = list(range(2, 9))
        self.copies = 0
    def tree_sub_pool(self, name, family): return name
    def quantizes_checkpoints(self, sub): return False
    def take_state_slots(self, sub, count):
        result, self.free = self.free[:count], self.free[count:]
        return torch.tensor(result)
    def copy_state(self, sub, src, dst):
        self.values[int(dst[0])] = self.values[int(src[0])]
        self.copies += 1
    def settle_replay(self, sub, slot): return 0
    def free_state_slots(self, sub, slots): self.free.extend(slots.tolist())
    def release_state(self, sub, req): self.free.append(int(req.kv.mamba_pool_idx))

# Checkpoint level 3 checkpoints every chunk; level 2 (the default)
# defers a running request's checkpoint unless it reached its branching point
# (_defers_checkpoint). `branching` sets req.mamba_branching_seqlen to the
# checkpoint length; otherwise the request has no branching point.
for level in (3, 2):
    set_global_server_args_for_scheduler(
        ServerArgs(model_path="dummy", hybrid_cache_checkpoints_level=level))
    for branching in (False, True):
        for finished in (False, True):
            for length in (1, 63, 64, 65, 129):
                storage = Storage(length)
                component = MambaComponent.__new__(MambaComponent)
                component.cache = NS(enable_mamba_extra_buffer=False, is_swa_enabled=False,
                                     kv_storage=lambda: storage)
                # MambaComponent.__init__ state: the configured checkpoint level
                # and device-resident checkpoints.
                component.checkpoints_level = get_exec().mamba.hybrid_cache_checkpoints_level
                component.host_only_checkpoint = False
                req = NS(kv=NS(mamba_pool_idx=torch.tensor(1)),
                         mamba_branching_seqlen=length if branching else None)
                params = InsertParams(key=[])
                cached = component.prepare_for_caching_req(req, params, length, finished)
                state = None
                if params.mamba_value is not None:
                    state = storage.values[int(params.mamba_value[0])]
                component.cleanup_after_caching_req(req, finished, NS(mamba_exist=False), params)
                print(json.dumps(dict(level=level, branching=int(branching), finished=int(finished),
                                      length=length, cached=cached, state=state,
                                      copies=storage.copies, free=len(storage.free))))
