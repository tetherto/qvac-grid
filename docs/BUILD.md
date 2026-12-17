# Build guide

Use the [Docker quick start](#quick-start-h100-with-docker) to serve a
model on H100. For another GPU, choose a [build preset](#2-kernels-and-server)
and check its toolchain requirements first. You can build on a host without
a GPU or [reuse existing packages](#build-with-packages-from-another-build).

For tests without CUDA or a checkpoint, skip to [local CI](#local-ci-and-parser-safety).

## Quick start: H100 with Docker

This example runs BF16 Qwen3.8-27B on two H100s. You need x86_64 Linux,
Docker, the NVIDIA Container Toolkit, a CUDA 13.0-compatible driver and
network access. Replace the checkpoint path with a directory containing
the config, tokenizer and safetensors.

Run these commands on the host.

```bash
git clone https://github.com/tetherto/qvac-grid.git
cd qvac-grid
docker build -f docker/build.Dockerfile -t qvac-grid-build .
docker run --rm -it --gpus all -p 127.0.0.1:30000:30000 \
  -v "$PWD:/src" -v "/absolute/path/to/Qwen3.8-27B:/model:ro" \
  -v qvac-grid-cache:/root/.cache -w /src qvac-grid-build bash
```

In the container, build the packages and server, then launch it.

```bash
cmake --preset release-sm90
cmake --build --preset release-sm90 --target qvac_grid_server
CUDA_VISIBLE_DEVICES=0,1 \
./build-release-sm90/qvac_grid_server \
  --model /model --artifacts ./build-release-sm90/artifacts \
  --tp-size 2 --host 0.0.0.0 --port 30000
```

The first start can take several minutes while the sidecar fills the
persistent cache. Once you see `QVAC Grid server listening`, send a request
from a second terminal on the host.

```bash
curl http://127.0.0.1:30000/generate \
  -H 'Content-Type: application/json' \
  -d '{"text":"Hello!","sampling_params":{"temperature":0,"max_new_tokens":32}}'
```

## Build

### 1. Toolchain

[`docker/build.Dockerfile`](../docker/build.Dockerfile) and its requirements
lock define the reference toolchain. Source dependencies fetched by CMake
are pinned in `cmake/QvacGridDependencies.cmake`.

| Needed | Where it comes from |
|---|---|
| CMake 3.22 or newer, Ninja, a C++20 compiler, git, patch | System packages |
| ZeroMQ with cppzmq, msgpack (C++), libunistring, PCRE2 | System packages: `libzmq3-dev cppzmq-dev libmsgpack-cxx-dev libunistring-dev libpcre2-dev` on Ubuntu 24.04; on 22.04 `libzmq3-dev` ships `zmq.hpp` and `libmsgpack-dev` the C++ headers |
| PNG and JPEG | System packages `libpng-dev libjpeg-turbo8-dev`; CMake's standard package-root overrides apply |
| BLAKE3 C library 1.8.2 | Fetched by CMake from the SHA-256-pinned BLAKE3 release archive |
| CUDA 13.0 toolkit | The image's base, or NVIDIA's installer |
| LibTorch, NCCL, TVM-FFI, XGrammar, and the kernel compilers the run-time sidecar uses (Triton, TileLang, CuTe DSL, FlashInfer, DeepGEMM) | A Python 3.12 virtual environment installed from `docker/requirements-build.lock` |
| XGrammar C++ headers | The xgrammar 0.2.7 source archive (the wheel ships only the library) |

CMake downloads the pinned source archives at configure time. For offline
builds, set `QVAC_GRID_DEP_MIRROR` to a mirror of the release archives, or
point CMake's `FETCHCONTENT_SOURCE_DIR_<NAME>` (for example
`FETCHCONTENT_SOURCE_DIR_BLAKE3`) at an extracted copy.

Use a fresh build directory when `QVAC_GRID_DEP_SGLANG_COMMIT` changes.
The registry, package manifests and kernel sources must match that revision.
Clear any overrides that still point to older specs, templates or sources.

#### Docker image

For a build without GPU access, omit `--gpus` and run only the build steps.

```bash
docker build -f docker/build.Dockerfile -t qvac-grid-build .
docker run --rm -v "$PWD:/src" -w /src qvac-grid-build \
  sh -c 'cmake --preset release-sm90 && cmake --build --preset release-sm90 --target qvac_grid_server'
```

The image defaults to H100. Set `--build-arg QVAC_GRID_TORCH_CUDA_ARCH_LIST=12.0a`
for RTX 5090. For B300, FlashMLA requires nvcc 13.1 or later. Use both
build arguments below and follow the [SM103 preparation steps](../kernels/BUILD.md#revision-records).

```bash
docker build -f docker/build.Dockerfile -t qvac-grid-build-sm103 \
  --build-arg QVAC_GRID_TORCH_CUDA_ARCH_LIST=10.3a \
  --build-arg CUDA_IMAGE=nvidia/cuda:13.2.1-devel-ubuntu24.04@sha256:44a9504c6dfb50b1241464241b02a93871928f373de6f5a644cf5fe9f080aa63 .
```

The locked wheels target x86_64. DGX Spark needs a native ARM64 toolchain
and compatible libraries. For serving, keep the checkout at `/src` in the
image or [override the recorded paths](RUNNING.md#compile-sidecar).

#### Native setup

On x86_64 Linux, install the development packages above. Set `CUDA_RUNFILE`
to the path of the downloaded CUDA 13.0 toolkit installer. Run the following
from the repository root in Bash.

```bash
TOOLCHAIN="$HOME/qvac-grid-toolchain"
mkdir -p "$TOOLCHAIN"
sh "${CUDA_RUNFILE:?Set CUDA_RUNFILE to the installer path}" --silent --toolkit \
  --toolkitpath="$TOOLCHAIN/cuda" --no-man-page

python3.12 -m venv "$TOOLCHAIN/venv"
"$TOOLCHAIN/venv/bin/pip" install --require-hashes --no-deps \
  --index-url https://download.pytorch.org/whl/cu130 \
  --extra-index-url https://pypi.org/simple \
  -r docker/requirements-build.lock

SP=$TOOLCHAIN/venv/lib/python3.12/site-packages
for patch_file in patches/flashinfer-python/*.patch; do
  patch -d "$SP/flashinfer" -p1 --forward < "$patch_file"
done
```

The wheel omits the XGrammar headers. Read the matching source URL and
digest from the Dockerfile and extract the headers beside the library.

```bash
xgrammar_arg() {
  sed -n "s/^ARG XGRAMMAR_$1=//p" docker/build.Dockerfile
}
version=$(xgrammar_arg VERSION)
archive="$TOOLCHAIN/xgrammar.tar.gz"
python3.12 -c 'import sys, urllib.request; urllib.request.urlretrieve(*sys.argv[1:])' \
  "$(xgrammar_arg SDIST_URL)" "$archive"
echo "$(xgrammar_arg SDIST_SHA256)  $archive" | sha256sum -c - &&
  mkdir -p "$TOOLCHAIN/xgrammar" &&
  tar -xzf "$archive" -C "$TOOLCHAIN/xgrammar" --strip-components=1 \
    "xgrammar-$version/include" &&
  ln -s "$SP/xgrammar/libxgrammar_bindings.so" "$TOOLCHAIN/xgrammar/"
```

Set these paths in the same shell.

```bash
export PATH=$TOOLCHAIN/venv/bin:$TOOLCHAIN/cuda/bin:$PATH \
  QVAC_GRID_CUDA_ROOT=$TOOLCHAIN/cuda \
  QVAC_GRID_LIBTORCH_ROOT=$SP/torch \
  QVAC_GRID_TVM_FFI_ROOT=$SP/tvm_ffi \
  QVAC_GRID_NCCL_ROOT=$SP/nvidia/nccl \
  QVAC_GRID_FLASHINFER_ROOT=$SP/flashinfer \
  QVAC_GRID_DEEP_GEMM_ROOT=$SP/deep_gemm \
  QVAC_GRID_XGRAMMAR_ROOT=$TOOLCHAIN/xgrammar \
  TORCH_CUDA_ARCH_LIST=9.0a CUDA_DISABLE_PTX_JIT=1
export LD_LIBRARY_PATH="$SP/torch/lib:$SP/nvidia/nccl/lib:$SP/tvm_ffi/lib:$TOOLCHAIN/xgrammar:$TOOLCHAIN/cuda/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

Hosts that cannot install the system development packages can extract
hash-pinned Ubuntu packages into a prefix with
`tools/refactor_gate/provision_build_deps.py`; see
[shared build inputs](../tools/refactor_gate/README.md#shared-h100-build-inputs).

An Ubuntu 22.04 x86_64 host without Docker, root access or Python 3.12 can
skip the steps above when clang 22 (`/usr/bin/clang++-22`), a CUDA 13.0
toolkit, CMake, Ninja and the ZeroMQ, msgpack and libunistring development
packages are already installed. The `toolchain` phase of
[`tools/ci/provision-native.sh`](#native-runner-provisioning) needs no root.
It installs Python 3.12, the locked environment, the FlashInfer patches and
the XGrammar headers into a prefix and writes the paths to `env.sh`.
`provision_build_deps.py` supplies PCRE2, PNG and JPEG.

```bash
NATIVE="$HOME/qvac-grid-native"
python3 tools/refactor_gate/provision_build_deps.py \
  --destination "$NATIVE/deps" --cache "$NATIVE/deps-cache"
bash tools/ci/provision-native.sh toolchain --prefix "$NATIVE/toolchain" \
  --cuda-root /usr/local/cuda --torch-arch 9.0a
source "$NATIVE/toolchain/env.sh"
export QVAC_GRID_BUILD_DEPS_PREFIX="$NATIVE/deps/usr"
source tools/refactor_gate/build-env.sh
```

The build-tree binaries record the library directories as their run path, so
this route sets no further `LD_LIBRARY_PATH`.

### 2. Kernels and server

Match `TORCH_CUDA_ARCH_LIST` to the release preset. Each preset enables
`QVAC_GRID_BUILD_AOT_KERNELS` and builds into `build-<preset>`.

| GPU | Preset | Torch architecture | Build requirement |
|---|---|---|---|
| H100 | `release-sm90` | `9.0a` | Reference image |
| B300 | `release-sm103` | `10.3a` | [Newer CUDA image](#docker-image) and [prepared package templates](../kernels/BUILD.md#revision-records) |
| RTX 5090 | `release-sm120` | `12.0a` | Override the image's architecture |
| DGX Spark (GB10) | `release-sm121` | `12.1a` | Native ARM64 toolchain |

For example, build the H100 server and rank worker with these commands.

```bash
cmake --preset release-sm90
cmake --build --preset release-sm90 --target qvac_grid_server
```

The server target compiles kernels into `<build>/aot/<target>/`, then
assembles packages in `<build>/artifacts/<target>/`. A missing library
fails the build. A [hash difference](../kernels/BUILD.md#reproducible-builds)
from the template produces a warning. Use `cmake --build --preset artifacts-sm90`
after configuration to build only the H100 AOT kernels.

Pass `<build>/artifacts` to [the server](RUNNING.md#launching). It contains
the packages, registry and model defaults. To deploy elsewhere, follow the
[install instructions](DISTRIBUTION.md#install-the-server).

**If nvcc runs out of host memory**, lower both the thread count per
compiler (default 8) and the number of parallel builds.

```bash
cmake --preset release-sm90 -DQVAC_GRID_KERNEL_COMPILE_THREADS=2
CMAKE_BUILD_PARALLEL_LEVEL=8 cmake --build --preset release-sm90 -j 8 --target qvac_grid_server
```

### Build with packages from another build

Use packages built for the same GPU architecture and SGLang revision.
Disable AOT builds explicitly or CMake ignores `QVAC_GRID_PACKAGE_DIR`.
Use a separate output directory so the build cannot overwrite the source
packages.

```bash
cmake --preset release-sm90 -B build-reuse \
  -DQVAC_GRID_BUILD_AOT_KERNELS=OFF \
  -DQVAC_GRID_PACKAGE_DIR=/path/to/build-release-sm90/artifacts/sm90
cmake --build build-reuse --target qvac_grid_server
```

Each build mirrors the source into `build-reuse/artifacts/sm90/`, removing
stale files. Keep nvcc and headers for directly linked TVM-FFI modules and
the [sidecar toolchain](RUNNING.md#runtime-requirements) for serving.

<a id="native-video-decoder-foundation"></a>

### Video decoder library

For video, point CMake at the torchcodec 0.17.0 core and matching FFmpeg
development files. This example uses FFmpeg 8.

```bash
cmake --preset release-sm90 \
  -DQVAC_GRID_TORCHCODEC_CORE_LIBRARY=/path/to/libtorchcodec_core8.so \
  -DQVAC_GRID_FFMPEG_ROOT=/path/to/ffmpeg
cmake --build build-release-sm90 --target qvac_grid_video_decoder_probe
```

CMake builds `qvac_grid_torchcodec_ops` without linking Python. Supply
the library paths and SHA-256 hashes in the [video manifest](RUNNING.md#images-and-video).

### Tests

Build the default target to include all test executables. The CPU suite
needs no GPU. Tests with missing external inputs report a skip. See
[tests/README.md](../tests/README.md) for labels and fixtures.

```bash
cmake --build --preset release-sm90
ctest --test-dir build-release-sm90 -L cpu --output-on-failure
```

## Local CI and parser safety

The dependency-free CPU subset needs CMake 3.22 or newer, Ninja, a C++20
compiler and Python 3.10 or newer. The ASan/UBSan and fuzzing stages need
Clang with compiler-rt and libFuzzer. These stages need no checkpoint, CUDA,
Torch or network download.

```bash
python3 tools/ci/run.py
# Individual stages; repeated --stage selections always run in this order:
python3 tools/ci/run.py --stage fast --stage cpu
python3 tools/ci/run.py --stage safety --stage fuzz --fuzz-seconds 60
```

| Stage | Preset | What it runs |
|---|---|---|
| `fast` | `ci-cpu` | Python policy and evidence checks, packaging regressions and runner failure-contract tests |
| `cpu` | `ci-cpu` | Socket, event, intake, topology, process-exit and configuration checks |
| `safety` | `ci-safety` | HTTP framing, JSON/UTF-8 and registered reasoning and tool-stream regressions under ASan/UBSan |
| `fuzz` | `ci-safety` | Seed-corpus replay and three libFuzzer targets: HTTP framing, JSON helpers, and the registered reasoning and tool-call parsers |

The runner stops at the first failure, including skipped, disabled,
missing or unexpected tests. It checks the CTest inventory and JUnit
results and saves logs, commands and `summary.json` under
`build-ci-results/<UTC timestamp>/`. Use `--output` for a new destination
and `--jobs` for CPU parallelism (default 4). Concurrent runs need separate
build and source trees.

Fuzz inputs and crashes go to `build-ci-safety/fuzz-corpus` and
`build-ci-safety/fuzz-artifacts`. Run with socket and LeakSanitizer
permissions enabled. ASan checks host memory only. The full inference
suite and GPU checks run separately.

### Inference-build profiles

Build the test executables first. [Profiles](../tools/ci/profiles.json)
require all selected tests to pass. For GPU tests, reserve the device
and supply the model and package paths.

```bash
python3 tools/ci/run_profile.py --profile full-cpu-core \
  --build-dir /path/to/build --output /path/to/new-cpu-results
# With QVAC_GRID_TEST_ARTIFACTS and QVAC_GRID_TEST_QWEN3_5_MODEL set:
python3 tools/ci/run_profile.py --profile sm120-components \
  --build-dir /path/to/build --output /path/to/new-component-results
python3 tools/ci/run_profile.py --profile sm120-serving \
  --build-dir /path/to/build --output /path/to/new-serving-results
```

| Profile | What it runs |
|---|---|
| `full-cpu-core` | Inference-linked CPU checks without external models or recorded reference fixtures; not every CPU test |
| `sm90-components` | SM90 package loading and KV-index graph replay, without a checkpoint |
| `sm120-components` | SM120 package loading and KV-index graph replay |
| `sm120-greedy` | TP1 eager and graph greedy replay against the recorded SM120 reference |
| `sm120-serving` | TP1 HTTP generation, SSE, validation, overload, disconnects and worker cleanup |

These profiles check functionality. Measure [parity and performance](ARCHITECTURE.md#completion-benchmark-gate)
separately.

Before a GPU or serving run, check the deployment's inputs:

```bash
python3 tools/ci/preflight.py --build-dir /path/to/build --model /path/to/checkpoint \
  --package /path/to/artifacts/sm120/qwen3_5 \
  --server /path/to/build/qvac_grid_server --output /path/to/new-preflight.json
```

Preflight checks CUDA initialization, model files, package hashes, source
revisions and linked libraries. It neither reserves GPUs nor starts a server.

### GitHub Actions

[Grid tests](../.github/workflows/tests.yml) runs the four local stages
on pull requests, pushes to `main` and manual dispatch. Fork pull requests
need `fork-ci` approval before reaching the self-hosted runner. The extended
[fuzz and H100 workflows](../tools/ci/workflows) are drafts.

Set `QVAC_GRID_CI_ENV` to the provisioned `env.sh` path. For forks without
that variable, the workflow uses the lock-derived prefix below. To check
the workflows and reproduce the smoke run locally, run

```bash
actionlint -config-file .github/actionlint.yaml .github/workflows/*.yml tools/ci/workflows/*.yml
bash -n tools/ci/h100.sh
python3 tools/ci/run.py --jobs 4 --fuzz-seconds 10
```

### Native runner provisioning

On Ubuntu 22.04 x86_64, run the `system` phase as root for development
packages and LLVM 22, then the `toolchain` phase as the runner user for
Python, pinned dependencies, the FlashInfer patches and actionlint. Supply an
existing CUDA toolkit and a checkout the runner user can read.

```bash
RUNNER_USER=actions-runner
LOCK_HASH=$(sha256sum < docker/requirements-build.lock)
PROVISION_PREFIX=/opt/qvac-grid-toolchains/${LOCK_HASH:0:16}

sudo bash tools/ci/provision-native.sh system --prefix "$PROVISION_PREFIX"
sudo chown -R "$RUNNER_USER:$RUNNER_USER" "$PROVISION_PREFIX"
sudo -u "$RUNNER_USER" bash tools/ci/provision-native.sh toolchain \
  --prefix "$PROVISION_PREFIX" --cuda-root /usr/local/cuda --torch-arch 9.0a
source "$PROVISION_PREFIX/env.sh"
```

Use a new prefix when the lock changes. Jobs source `env.sh` explicitly.
Repeating the `toolchain` phase on an existing prefix reinstalls FlashInfer
and applies the current patches; `provenance/flashinfer-patches.sha256`
records them.
Keep the `provenance/` records with the deployment backup. To replay package
versions, pass `--apt-lock /path/to/apt-packages.lock` to `system` and
provide repositories that still carry those versions.

## Runtime boundary

The server loads AOT kernels. A separate [compile sidecar](RUNNING.md#compile-sidecar)
handles runtime compilation. See [kernel families](DISTRIBUTION.md#kernel-families)
for what ships with each build.

<a id="prebuilt-cache-bundle-prototype"></a>

## Prebuilt cache bundle

For fixed workloads, [record, export and validate a bundle](DISTRIBUTION.md#record-and-export-a-bundle)
on matching hardware. Check the supported kernel families before recording.

## Model registry

The build stages `registry/models.json` into
`<build>/artifacts/registry`. The CMake cache variable
`QVAC_GRID_MODEL_REGISTRY_FILE` selects another registry file regenerated
for the same revision.
