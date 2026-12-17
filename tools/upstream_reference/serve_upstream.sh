#!/usr/bin/env bash
# Launch the SGLang server for a checkpoint and record what it compiles.
# Development/CI tool: the QVAC Grid server never runs this.
#
#   serve_upstream.sh <venv> <model> <port> <out-dir> [launch_server args...]
#
# <out-dir> receives:
#   server.log            server stdout/stderr
#   triton-cache/         the Triton cache the run populated
#   flashinfer-cache/     FlashInfer JIT workspace (the modules it built)
#   environment.txt       package versions and the checkout's commit
#
# The server's defaults are used unless extra arguments are given, so the
# resolved server arguments are the ones it picks for this checkpoint and GPU.
set -euo pipefail

if [ "$#" -lt 4 ]; then
  sed -n '2,14p' "$0"
  exit 2
fi
venv=$1 model=$2 port=$3 out=$4
shift 4

repo=$(cd "$(dirname "$0")/../.." && pwd)
mkdir -p "$out"/triton-cache "$out"/flashinfer-cache
out=$(cd "$out" && pwd)

# shellcheck disable=SC1091
source "$venv/bin/activate"
export PATH="$venv/bin:/usr/local/cuda/bin:$PATH"

{
  echo "date: $(date -u +%FT%TZ)"
  echo "host: $(hostname)"
  python - <<'EOF'
import importlib.metadata as md, os, subprocess
import sglang
root = os.path.dirname(os.path.dirname(os.path.dirname(sglang.__file__)))
try:
    commit = subprocess.check_output(["git", "-C", root, "rev-parse", "HEAD"], text=True).strip()
except Exception:
    commit = "unknown"
print("sglang_commit:", commit)
for name in ("sglang", "torch", "triton", "flashinfer-python", "sglang-kernel",
             "apache-tvm-ffi", "nvidia-cutlass-dsl", "tilelang", "transformers"):
    try:
        print(f"{name}: {md.version(name)}")
    except md.PackageNotFoundError:
        print(f"{name}: missing")
EOF
  nvidia-smi --query-gpu=name,driver_version,compute_cap --format=csv,noheader
} > "$out/environment.txt"

# FlashInfer JIT-compiles CUTLASS kernels on first use. Default ninja
# parallelism is OOM-killed on a 121 GB unified-memory Spark while the model
# weights are resident.
export MAX_JOBS=${MAX_JOBS:-3}
# Reuse an earlier run's JIT caches by exporting these beforehand.
export FLASHINFER_WORKSPACE_BASE="${FLASHINFER_WORKSPACE_BASE:-$out/flashinfer-cache}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$out/triton-cache}"
for arg in "$@"; do
  # Tensor-dump runs need the dumper patched (dump_site/sitecustomize.py
  # explains why).
  if [ "$arg" = "--debug-tensor-dump-output-folder" ]; then
    export PYTHONPATH="$repo/tools/upstream_reference/dump_site${PYTHONPATH:+:$PYTHONPATH}"
    break
  fi
done

exec python -m sglang.launch_server \
  --model-path "$model" \
  --host 127.0.0.1 --port "$port" \
  "$@" > "$out/server.log" 2>&1
