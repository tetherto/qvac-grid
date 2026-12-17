#!/usr/bin/env bash
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
for arg in "$@"; do
  if [[ "$arg" == --placements || "$arg" == --placements=* ]]; then exec python3 "$HERE/parallel.py" "$@"; fi
done
exec python3 "$HERE/gate.py" "$@"
