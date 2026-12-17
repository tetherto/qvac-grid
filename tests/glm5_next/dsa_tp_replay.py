"""Run the native DSA fixture on four real process ranks (no serving Python)."""
import os
from pathlib import Path
import subprocess
import sys
import time

import torch

root = Path(os.environ["QVAC_GRID_TEST_DSA_TP_FIXTURE"])
if torch.cuda.device_count() < 4 or any(not (root / f"rank{r}" / "identity.json").is_file() for r in range(4)):
    print("QVAC_GRID_TEST_SKIPPED: four GPUs and four pinned rank fixtures required")
    sys.exit(77)

unique_id = torch.cuda.nccl.unique_id().hex()
children = []
try:
    for rank in range(4):
        env = dict(os.environ, QVAC_GRID_TP_RANK=str(rank),
                   QVAC_GRID_TP_WORLD_SIZE="4", QVAC_GRID_NCCL_UNIQUE_ID=unique_id,
                   QVAC_GRID_TEST_DSA_TP_WORLD="4",
                   QVAC_GRID_TEST_DSA_ATTENTION_FIXTURE=str(root / f"rank{rank}"))
        children.append(subprocess.Popen([sys.argv[1]], env=env))
    deadline = time.monotonic() + 540
    while any(child.poll() is None for child in children):
        if any(child.returncode not in (None, 0) for child in children):
            raise RuntimeError("native DSA TP4 rank failed")
        if time.monotonic() > deadline:
            raise TimeoutError("native DSA TP4 ranks timed out")
        time.sleep(0.1)
    if any(child.returncode for child in children):
        raise RuntimeError("native DSA TP4 rank failed")
finally:
    for child in children:
        if child.poll() is None:
            child.terminate()
    for child in children:
        try:
            child.wait(timeout=5)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()
print("PASS native DSA TP4: four process ranks, disjoint query heads, replicated KV/indices, exact gathered outputs")
