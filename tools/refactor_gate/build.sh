#!/usr/bin/env bash
# Configure and build the candidate tree with its CMake preset; the toolchain
# is read-only.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/build-env.sh"
S=$1 T=$2
PRESET=${3:-release-sm90}
BUILD_VENV=${5:-$T/venv}
HERE=$(cd "$(dirname "$0")" && pwd)
SP=$("$BUILD_VENV/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
CUDA_ROOT=${4:-$SP/nvidia/cu13}
BUILD=$("$BUILD_VENV/bin/python" "$HERE/build_config.py" "$S" "$PRESET" directory)
ARCH=$("$BUILD_VENV/bin/python" "$HERE/build_config.py" "$S" "$PRESET" torch_arch)
export PATH=$BUILD_VENV/bin:$CUDA_ROOT/bin:$PATH TMPDIR=$S/scratch
# Split CUDA wheels keep cuBLAS/cuSPARSELt outside the compiler root.
for LIBDIR in "$SP"/nvidia/*/lib; do
  if [[ -d "$LIBDIR" ]]; then
    export CMAKE_LIBRARY_PATH=$LIBDIR${CMAKE_LIBRARY_PATH:+:$CMAKE_LIBRARY_PATH}
  fi
done
export QVAC_GRID_CUDA_ROOT=$CUDA_ROOT CUDA_HOME=$CUDA_ROOT CUDA_PATH=$CUDA_ROOT \
 QVAC_GRID_LIBTORCH_ROOT=$SP/torch QVAC_GRID_TVM_FFI_ROOT=$SP/tvm_ffi QVAC_GRID_NCCL_ROOT=$SP/nvidia/nccl \
 QVAC_GRID_FLASHINFER_ROOT=$SP/flashinfer QVAC_GRID_DEEP_GEMM_ROOT=$SP/deep_gemm \
 QVAC_GRID_XGRAMMAR_ROOT=$T/xgrammar TORCH_CUDA_ARCH_LIST=$ARCH CUDA_DISABLE_PTX_JIT=1 \
 OMP_NUM_THREADS=16 PYTHONDONTWRITEBYTECODE=1 CMAKE_BUILD_PARALLEL_LEVEL=32 MAX_JOBS=32
mkdir -p "$TMPDIR"
cd "$S"
cmake --preset "$PRESET" -DPython3_EXECUTABLE="$BUILD_VENV/bin/python" -DCUDA_TOOLKIT_ROOT_DIR="$CUDA_HOME"
cmake --build "$BUILD" --parallel 32 --target all -- -k 0
