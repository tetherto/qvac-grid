#!/usr/bin/env python3
"""A failed server must not leave its separately grouped ranks running."""
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).parents[2] / "tools/upstream_reference"))
import traffic_parity as traffic

if not Path("/proc/self/stat").exists():
    sys.exit(77)

fixture = r"""
import os, signal, sys, time
from pathlib import Path
pid = os.fork()
if pid == 0:
    os.setpgid(0, 0)
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    Path(sys.argv[1]).write_text(str(os.getpid()))
    while True: time.sleep(1)
while not Path(sys.argv[1]).exists(): time.sleep(.01)
if sys.argv[2] == 'orphan': os._exit(1)
while True: time.sleep(1)
"""

with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR", str(Path.cwd()))) as folder:
    root = Path(folder)
    sentinel = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"],
                                start_new_session=True)
    try:
        for mode in ("running", "orphan"):
            ready = root / (mode + ".pid")
            server = traffic.start([sys.executable, "-c", fixture, str(ready), mode],
                                   root / (mode + ".log"))
            try:
                deadline = time.monotonic() + 10
                while not ready.exists():
                    assert time.monotonic() < deadline, "rank did not start"
                    time.sleep(.01)
                if mode == "orphan":
                    assert server.wait(timeout=10) == 1
                groups = traffic.session_groups(server.pid)
                assert int(ready.read_text()) in groups, groups
                traffic.stop(server, grace=.1)
                assert not traffic.session_groups(server.pid)
                assert sentinel.poll() is None, "unrelated session was killed"
            finally:
                traffic.stop(server, grace=.1)
    finally:
        os.killpg(sentinel.pid, signal.SIGKILL)
        sentinel.wait(timeout=10)
print("server session cleanup: running and exited leaders pass")
