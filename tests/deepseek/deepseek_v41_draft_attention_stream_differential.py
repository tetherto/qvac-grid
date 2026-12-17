"""Replay frozen pinned-operator inputs; no reference generation or GPU claims."""
import json
import os
from pathlib import Path
import subprocess
import sys

package=Path(os.environ.get("QVAC_GRID_TEST_DEEPSEEK_PACKAGE",""))
fixture=Path(os.environ.get("QVAC_GRID_TEST_V41_DRAFT_QKV_FIXTURE",""))
if not (package/"manifest.json").is_file() or not (fixture/"model.safetensors").is_file():
    raise SystemExit(77)
records=json.loads((package/"manifest.json").read_text()).get("data_files",[])
policy=next((x for x in records if x.get("name")=="dspark_stream_policy"),None)
if policy is None or not (package/policy["file"]).is_file():
    raise SystemExit(77)
raise SystemExit(subprocess.run([sys.argv[1],str(fixture),str(package/"manifest.json"),str(package)]).returncode)
