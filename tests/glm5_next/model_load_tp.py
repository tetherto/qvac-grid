"""Run the complete target/vision loader on four claimed H100 process ranks."""
import os
import subprocess
import sys
import time
from pathlib import Path

def wait_for_ranks(children, timeout=3540):
    """Observe every rank even while earlier ranks are still in collectives."""
    try:
        deadline = time.monotonic() + timeout
        while True:
            statuses = [p.poll() for p in children]
            for rank, status in enumerate(statuses):
                if status not in (None, 0):
                    raise RuntimeError(f"native GLM rank {rank} exited with {status}")
            if all(status == 0 for status in statuses):
                return
            if time.monotonic() > deadline:
                raise TimeoutError("native GLM target/vision load timed out")
            time.sleep(0.2)
    finally:
        for p in children:
            if p.poll() is None:
                p.terminate()
        for p in children:
            try:
                p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                p.kill(); p.wait()


def main():
    # Check fixtures before importing CUDA or starting ranks. A stale checkpoint
    # path is a missing input, not a failed distributed forward.
    for variable, relative in (("QVAC_GRID_TEST_GLM5_NEXT_MODEL", "config.json"),
                           ("QVAC_GRID_TEST_MARLIN_MANIFEST", "")):
        value = os.environ.get(variable)
        if not value or not (Path(value) / relative).is_file():
            print(f"QVAC_GRID_TEST_SKIPPED: {variable} input is missing")
            return 77

    import torch

    if torch.cuda.device_count() < 4:
        print("QVAC_GRID_TEST_SKIPPED: four GPUs required")
        return 77
    unique_id = torch.cuda.nccl.unique_id().hex()
    children = []
    try:
        for rank in range(4):
            env = dict(os.environ, QVAC_GRID_TP_RANK=str(rank),
                   QVAC_GRID_TP_WORLD_SIZE="4", QVAC_GRID_NCCL_UNIQUE_ID=unique_id)
            children.append(subprocess.Popen(sys.argv[1:], env=env))
    except BaseException:
        for p in children:
            p.kill(); p.wait()
        raise
    wait_for_ranks(children)
    print("PASS native GLM TP4 " + ("full forward" if len(sys.argv) > 2 else "complete target/vision loading and outer model"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
