"""CPU projections from the pinned model and shared linears; no CUDA needed."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile

root=Path(os.environ.get("QVAC_GRID_TEST_UPSTREAM_SOURCE",""))
scratch=os.environ.get("TMPDIR")
if not (root/"python/sglang/srt/models/glm5_next.py").is_file() or not scratch:
    print("QVAC_GRID_TEST_SKIPPED: set QVAC_GRID_TEST_UPSTREAM_SOURCE and TMPDIR")
    sys.exit(77)
out=Path(tempfile.mkdtemp(prefix="kda-projections-",dir=scratch))
env=dict(os.environ,PYTHONPATH=str(root/"python"),PYTHONDONTWRITEBYTECODE="1")
subprocess.run([sys.executable,str(Path(__file__).with_name("kda_layer_fixture.py")),str(out),"--cpu"],env=env,check=True)
subprocess.run([sys.argv[1],"--cpu",str(out)],env=env,check=True)
