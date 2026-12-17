"""Checkpoint policy reaches every rank; the default is 2."""
import json
import subprocess
import sys

command = [sys.argv[1], "--model-path", "dummy", "--artifacts", "dummy"]
for flags, expected in (([], 2), (["--hybrid-cache-checkpoints-level", "2"], 2),
                        (["--hybrid-cache-checkpoints-level=3"], 3)):
    # The probe also round-trips the complete rank wire and scheduler projection.
    data = json.loads(subprocess.check_output(command + flags, text=True))
    assert data["hybrid_cache_checkpoints_level"] == expected, data
for value in ("0", "1", "4", "-1", "auto"):
    result = subprocess.run(command + ["--hybrid-cache-checkpoints-level", value],
                            capture_output=True, text=True)
    assert result.returncode != 0 and "--hybrid-cache-checkpoints-level" in result.stderr
result = subprocess.run(command + ["--enable-unified-memory"], capture_output=True, text=True)
assert result.returncode != 0 and "--enable-unified-memory" in result.stderr, result.stderr
# The ReplaySSM flags parse; resolution applies their guards and the native
# refusals (qvac_grid_replayssm_spec_smoke).
for flag in ("--enable-linear-replayssm", "--enable-linear-replayssm-spec"):
    data = json.loads(subprocess.check_output(command + [flag], text=True))
    assert data[flag[2:].replace("-", "_")] is True, (flag, data)
print("checkpoint level 2/3 parse and rank wire pass; default 2; unsupported modes rejected")
