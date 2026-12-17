#!/usr/bin/env bash
# Native Ubuntu 22.04 x86_64 runner provisioning. See docs/BUILD.md.
# Run system phase as root, toolchain phase as the eventual job user.
set -euo pipefail

usage() {
  echo "Usage: $0 system|toolchain --prefix ABSOLUTE_PATH [--cuda-root PATH] [--torch-arch ARCH] [--apt-lock FILE]"
}
phase=${1:-}
[[ "$phase" == system || "$phase" == toolchain ]] || { usage >&2; exit 2; }
shift
prefix='' cuda_root=/usr/local/cuda torch_arch=9.0a apt_lock=''
while (($#)); do
  case "$1" in
    --prefix) prefix=${2:?}; shift 2 ;;
    --cuda-root) cuda_root=${2:?}; shift 2 ;;
    --torch-arch) torch_arch=${2:?}; shift 2 ;;
    --apt-lock) apt_lock=${2:?}; shift 2 ;;
    *) usage >&2; exit 2 ;;
  esac
done
[[ "$prefix" == /* && "$prefix" != / && "$prefix" != *$'\n'* ]] || { echo 'An absolute installation prefix is required' >&2; exit 2; }
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$repo"
# shellcheck disable=SC1091
source /etc/os-release
[[ "$ID" == ubuntu && "$VERSION_ID" == 22.04 && "$(uname -m)" == x86_64 ]] || {
  echo 'This provisioning recipe is qualified only for Ubuntu 22.04 x86_64' >&2; exit 1;
}

packages=(build-essential cmake ninja-build git patch curl ca-certificates tar gzip
  unzip pkg-config shellcheck gnupg clang-22 libclang-rt-22-dev
  python3-venv python3-pip libzmq3-dev libmsgpack-dev libunistring-dev libpcre2-dev
  libpng-dev libjpeg-turbo8-dev)
if [[ "$phase" == system ]]; then
  [[ $EUID == 0 ]] || { echo 'The system phase requires root' >&2; exit 1; }
  mkdir -p "$prefix/provenance"
  apt-get update
  DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends curl ca-certificates gnupg
  curl -fsSL https://apt.llvm.org/llvm-snapshot.gpg.key -o "$prefix/provenance/llvm-key.asc"
  fingerprint=$(gpg --show-keys --with-colons "$prefix/provenance/llvm-key.asc" 2>/dev/null |
    awk -F: '$1 == "fpr" {print $10; exit}')
  [[ "$fingerprint" == 6084F3CF814B57C1CF12EFD515CF4D18AF4F7421 ]] || {
    echo 'LLVM signing-key fingerprint differs from the pinned value' >&2; exit 1;
  }
  install -m 0644 "$prefix/provenance/llvm-key.asc" /usr/share/keyrings/qvac-grid-llvm.asc
  printf 'deb [signed-by=/usr/share/keyrings/qvac-grid-llvm.asc] https://apt.llvm.org/jammy/ llvm-toolchain-jammy-22 main\n' \
    > /etc/apt/sources.list.d/qvac-grid-llvm22.list
  apt-get update
  if [[ -n "$apt_lock" ]]; then
    mapfile -t packages < "$apt_lock"
    for package in "${packages[@]}"; do
      [[ "$package" =~ ^[a-z0-9][a-z0-9+.:_-]*=[a-zA-Z0-9.+:~_-]+$ ]] || {
        echo 'Invalid package/version in apt lock' >&2; exit 2;
      }
    done
  fi
  DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends "${packages[@]}"
  # Capture the complete resulting system package set for exact-version replay.
  # The original package repositories must retain those versions for replay.
  dpkg-query -W -f='${db:Status-Status} ${binary:Package}=${Version}\n' |
    awk '$1 == "installed" {print $2}' | LC_ALL=C sort > "$prefix/provenance/apt-packages.lock"
  cp /etc/os-release "$prefix/provenance/os-release"
  sha256sum "$0" > "$prefix/provenance/system-script.sha256"
  exit 0
fi

[[ $EUID != 0 ]] || { echo 'Run the toolchain phase as the GitHub job user, not root' >&2; exit 1; }
[[ -x "$cuda_root/bin/nvcc" && -x "$cuda_root/bin/ptxas" ]] || { echo 'CUDA toolkit not found' >&2; exit 1; }
mkdir -p "$prefix" "$prefix/bin" "$prefix/downloads" "$prefix/provenance"
[[ -x /usr/bin/clang++-22 ]] || { echo 'Run the system phase to install LLVM22 first' >&2; exit 1; }
ln -sfn /usr/bin/clang++-22 "$prefix/bin/clang++"
ln -sfn /usr/bin/clang-22 "$prefix/bin/clang"
lock="$repo/docker/requirements-build.lock"
lock_hash=$(sha256sum "$lock" | cut -d' ' -f1)
if [[ -f "$prefix/provenance/requirements.sha256" ]] && [[ "$(cat "$prefix/provenance/requirements.sha256")" != "$lock_hash" ]]; then
  echo 'This prefix belongs to another requirements lock; select a new prefix' >&2; exit 1
fi

download() {
  local url=$1 sha=$2 destination=$3
  if [[ ! -f "$destination" ]] || ! printf '%s  %s\n' "$sha" "$destination" | sha256sum -c - >/dev/null 2>&1; then
    curl --fail --location --retry 3 --output "$destination.part" "$url"
    printf '%s  %s\n' "$sha" "$destination.part" | sha256sum -c -
    mv "$destination.part" "$destination"
  fi
}
uv_version=0.13.10
download "https://github.com/astral-sh/uv/releases/download/$uv_version/uv-x86_64-unknown-linux-gnu.tar.gz" \
  bf65ac1a0af10f92c522d91ac096c7c0a39657647b155577e7836c2cbbb4526c "$prefix/downloads/uv.tar.gz"
tar -xzf "$prefix/downloads/uv.tar.gz" -C "$prefix/bin" --strip-components=1 uv-x86_64-unknown-linux-gnu/uv
download https://github.com/rhysd/actionlint/releases/download/v1.7.12/actionlint_1.7.12_linux_amd64.tar.gz \
  8aca8db96f1b94770f1b0d72b6dddcb1ebb8123cb3712530b08cc387b349a3d8 "$prefix/downloads/actionlint.tar.gz"
tar -xzf "$prefix/downloads/actionlint.tar.gz" -C "$prefix/bin" actionlint
export UV_NO_CONFIG=1 UV_PYTHON_INSTALL_DIR="$prefix/python" UV_PYTHON_BIN_DIR="$prefix/bin" UV_CACHE_DIR="$prefix/download-cache"
uv="$prefix/bin/uv"
"$uv" python install 3.12.15
python=$("$uv" python find --managed-python 3.12.15)
if [[ ! -x "$prefix/venv/bin/python" ]]; then
  "$uv" venv --python "$python" "$prefix/venv"
fi
# Reinstall FlashInfer on every run so the patches below always apply to the
# released sources, including when this phase is repeated on an existing prefix.
"$uv" pip sync --python "$prefix/venv/bin/python" --require-hashes --only-binary :all: \
  --index-strategy unsafe-best-match --reinstall-package flashinfer-python "$lock"
"$uv" pip check --python "$prefix/venv/bin/python"
site=$("$prefix/venv/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
# The sidecar compiles the TRT-LLM MoE modules from these sources at run time;
# docker/build.Dockerfile applies the same patches.
for patch_file in "$repo"/patches/flashinfer-python/*.patch; do
  patch -d "$site/flashinfer" -p1 --forward < "$patch_file"
done
(cd "$repo/patches/flashinfer-python" && sha256sum -- *.patch) > "$prefix/provenance/flashinfer-patches.sha256"

xgrammar_version=0.2.7
download https://files.pythonhosted.org/packages/81/e8/21a1661542d541c3c11e56062a213f6405824845a7fc8d3874447d5c6775/xgrammar-0.2.7.tar.gz \
  7674afeee5e6eff9672627b62d5ab0aa2347ea51674f4d78a5c160029f92bc3e "$prefix/downloads/xgrammar.tar.gz"
mkdir -p "$prefix/xgrammar"
tar -xzf "$prefix/downloads/xgrammar.tar.gz" -C "$prefix/xgrammar" --strip-components=1 "xgrammar-$xgrammar_version/include"
ln -sfn "$site/xgrammar/libxgrammar_bindings.so" "$prefix/xgrammar/libxgrammar_bindings.so"

# Generate a sourceable environment rather than editing shell startup files or
# the runner service. Workflows explicitly source the selected versioned prefix.
{
  # shellcheck disable=SC2016
  printf 'export PATH=%q:%q:%q:"$PATH"\n' "$prefix/venv/bin" "$prefix/bin" "$cuda_root/bin"
  for pair in "QVAC_GRID_CUDA_ROOT=$cuda_root" "QVAC_GRID_LIBTORCH_ROOT=$site/torch" \
    "QVAC_GRID_TVM_FFI_ROOT=$site/tvm_ffi" "QVAC_GRID_NCCL_ROOT=$site/nvidia/nccl" \
    "QVAC_GRID_FLASHINFER_ROOT=$site/flashinfer" "QVAC_GRID_DEEP_GEMM_ROOT=$site/deep_gemm" \
    "QVAC_GRID_XGRAMMAR_ROOT=$prefix/xgrammar" "TORCH_CUDA_ARCH_LIST=$torch_arch" \
    'CUDA_DISABLE_PTX_JIT=1' "QVAC_GRID_TRITON_COMPILE_CACHE_DIR=$prefix/kernel-cache"; do
    printf 'export %s=%q\n' "${pair%%=*}" "${pair#*=}"
  done
} > "$prefix/env.sh"

"$prefix/venv/bin/python" -B - <<'PY'
import importlib,sysconfig
from pathlib import Path
assert (Path(sysconfig.get_path('include'))/'Python.h').is_file()
# Load libraries on this OS without touching a GPU. This catches missing shared
# libraries and glibc incompatibilities before any inference build is claimed.
for name in ('torch','tvm_ffi','xgrammar','triton','flashinfer','tilelang'):
    module=importlib.import_module(name)
    print('import passed:',name,getattr(module,'__version__',''))
PY
cp "$lock" "$prefix/provenance/requirements-build.lock"
printf '%s\n' "$lock_hash" > "$prefix/provenance/requirements.sha256"
cp "$0" "$prefix/provenance/provision-native.sh"
sha256sum "$0" > "$prefix/provenance/toolchain-script.sha256"
"$uv" pip freeze --python "$prefix/venv/bin/python" > "$prefix/provenance/python-packages.txt"
{
  "$prefix/venv/bin/python" --version
  "$uv" --version
  "$prefix/bin/actionlint" --version
  "$prefix/bin/clang++" --version
  cmake --version
  "$cuda_root/bin/nvcc" --version
} > "$prefix/provenance/tool-versions.txt"
printf 'Native toolchain ready. Source %s/env.sh before configuring/building.\n' "$prefix"
