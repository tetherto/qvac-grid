"""Bounded, fresh-process attention subgroup collective/graph fixture."""
import os
import selectors
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def main():
    exe, world = sys.argv[1], int(sys.argv[2])
    extra = sys.argv[3:]
    if any(x in extra for x in ("--dp-rows", "--dp-logits", "--dp-boundary", "--dp-runner")) and not (Path(os.environ.get("QVAC_GRID_TEST_DP_PACKAGE", "")) / "manifest.json").is_file():
        print("SKIP: QVAC_GRID_TEST_DP_PACKAGE is unavailable")
        return 77
    count = int(subprocess.check_output([exe, "--devices"], text=True).strip())
    if count < world:
        print(f"SKIP: need {world} visible CUDA devices, have {count}")
        return 77
    processes, outputs = [], []
    bootstrap = subprocess.Popen([exe, "--id"], stdin=subprocess.PIPE,
                                 stdout=subprocess.PIPE, text=True,
                                 start_new_session=True)
    try:
        with selectors.DefaultSelector() as selector:
            selector.register(bootstrap.stdout, selectors.EVENT_READ)
            if not selector.select(timeout=30):
                raise TimeoutError("NCCL bootstrap ID timed out")
            identity = bootstrap.stdout.readline().strip()
        if not identity or bootstrap.poll() is not None:
            raise RuntimeError("NCCL bootstrap exited before ranks connected")
        for rank in range(world):
            output = tempfile.TemporaryFile(mode="w+")
            outputs.append(output)
            processes.append(subprocess.Popen([exe, str(rank), str(world), identity] + extra,
                                               stdout=output, stderr=subprocess.STDOUT,
                                               start_new_session=True))
        deadline = time.monotonic() + 180
        while any(p.poll() is None for p in processes):
            if any(p.returncode not in (None, 0) for p in processes):
                raise RuntimeError("attention subgroup rank failed")
            if time.monotonic() >= deadline:
                raise TimeoutError("attention subgroup collective/shutdown timed out")
            time.sleep(0.05)
        if any(p.returncode != 0 for p in processes):
            raise RuntimeError("attention subgroup rank failed")
        print(f"PASS: TP{world}, {extra or 'all attention-DP divisors'}, eager/graph and teardown")
    finally:
        for process in processes:
            if process.poll() is None:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
        for process in processes:
            process.wait()
        for output in outputs:
            output.seek(0)
            print(output.read(), end="")
            output.close()
        try:
            bootstrap.stdin.close()
        except BrokenPipeError:
            pass
        try:
            bootstrap.wait(timeout=5)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(bootstrap.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            bootstrap.wait()
        bootstrap.stdout.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
