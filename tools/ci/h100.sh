#!/usr/bin/env bash
# Run after sourcing the versioned native toolchain's env.sh.
set -euo pipefail

evidence=build-ci-results/h100
mkdir -p "$evidence"
git rev-parse HEAD > "$evidence/revision.txt"
nvidia-smi --query-gpu=uuid,name,driver_version,memory.total --format=csv > "$evidence/gpus.csv"

# This workflow assumes an exclusively allocated four-H100 host. Never evict
# another workload. GitHub concurrency alone cannot reserve physical GPUs.
check_gpu_occupancy() {
  local processes
  processes=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)
  if [[ -n "$processes" ]]; then
    echo 'GPU compute processes are already present; require an idle allocation.' >&2
    return 1
  fi
}
cmake --preset release-sm90 2>&1 | tee "$evidence/configure.log"
# Build only executable targets used by these profiles, plus the full package
# closure. Every executable and package comes from this checkout/toolchain.
python3 - <<'PY' 2>&1 | tee "$evidence/build.log"
import json
import subprocess
from pathlib import Path
profiles = json.loads(Path('tools/ci/profiles.json').read_text())
targets = sorted({name for profile in ('full-cpu-core', 'sm90-components')
                  for name in profiles[profile]['tests']})
subprocess.run(['cmake', '--build', '--preset', 'release-sm90', '--parallel', '4',
                '--target', 'qvac_grid_packages', *targets], check=True)
PY
export QVAC_GRID_TEST_ARTIFACTS="$PWD/build-release-sm90/artifacts"
python3 tools/ci/run_profile.py --profile full-cpu-core \
  --build-dir build-release-sm90 --output "$evidence/cpu-core"
check_gpu_occupancy
python3 - <<'PY'
import torch
if torch.cuda.device_count() != 4:
    raise SystemExit('The H100 workflow requires four visible GPUs')
for index in range(4):
    if torch.cuda.get_device_capability(index) != (9, 0):
        raise SystemExit(f'GPU {index} does not match the SM90 build')
PY
python3 tools/ci/run_profile.py --profile sm90-components \
  --build-dir build-release-sm90 --output "$evidence/components"
