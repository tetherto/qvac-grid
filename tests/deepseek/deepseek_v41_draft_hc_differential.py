"""Replay the genuine pinned post-load HC backend fixture; missing inputs skip."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
sys.path.append(str(Path(__file__).resolve().parents[2] / "tools"))
from sglang_commit import SGLANG_COMMIT  # noqa: E402

package=Path(os.environ.get("QVAC_GRID_TEST_DEEPSEEK_PACKAGE",""))
fixture=Path(os.environ.get("QVAC_GRID_TEST_V41_DRAFT_HC_FIXTURE",""))
if not (package/"manifest.json").is_file() or not (fixture/"receipt.json").is_file():
    raise SystemExit(77)
records=json.loads((package/"manifest.json").read_text()).get("data_files",[])
policy=next((x for x in records if x.get("name")=="mhc_stream_policy"),None)
if policy is None or not (package/policy["file"]).is_file():
    raise SystemExit(77)
receipt=json.loads((fixture/"receipt.json").read_text())
assert receipt["passed"] and receipt["pin"]==SGLANG_COMMIT
assert hashlib.sha256((fixture/"model.safetensors").read_bytes()).hexdigest()==receipt["fixture_sha256"]
raise SystemExit(subprocess.run([sys.argv[1],str(fixture),str(package/"manifest.json"),str(package)]).returncode)
