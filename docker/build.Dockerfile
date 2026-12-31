# Hermetic build image for qvac-grid and its AOT kernel packages.
#
# The image holds the version-pinned toolchain only; the repository is mounted
# at /src:
#
#   docker build -f docker/build.Dockerfile -t qvac-grid-build .
#   docker run --rm -v "$PWD:/src" -w /src qvac-grid-build \
#     sh -c 'cmake --preset release-sm90 && cmake --build --preset release-sm90 --target qvac_grid_server'
#
# No build step needs a GPU: every AOT kernel compiles for a fixed
# architecture and never queries the device. Configure downloads the kernel
# source archives (cmake/QvacGridDependencies.cmake), so it needs network
# access or QVAC_GRID_DEP_MIRROR.
#
# The same environment is the serving host's: the server's compile sidecar
# compiles FlashInfer, DeepGEMM, Triton, TileLang and CuTe DSL kernels with
# this venv and toolkit at run time (CuTe DSL recipes on the serving GPU).
# The build records the image's paths (venv interpreter, /src tree, ptxas) as
# the sidecar's defaults, so serve from this image with the repository at
# /src, or override them (docs/RUNNING.md, Runtime requirements).
#
# Limits:
# - linux/amd64 only. requirements-build.lock holds x86_64 wheels, and the
#   server accepts TileLang's TVM runtime only with its x86_64 SHA-256.
# - LibTorch's architecture list defaults to SM90 (9.0a); other GPUs need
#   --build-arg QVAC_GRID_TORCH_CUDA_ARCH_LIST and -DQVAC_GRID_CUDA_ARCH.
#
# Every input is pinned so that rebuilding the image gives the same toolchain:
# - the base image by digest (bump CUDA by changing tag and digest together;
#   the digest is the multi-arch manifest list of that tag);
# - Ubuntu packages through snapshot.ubuntu.com at UBUNTU_SNAPSHOT, so apt
#   installs the versions published at that moment (NVIDIA's apt source is
#   left out of that step; CUDA itself comes from the base image);
# - Python packages through the hash-locked requirements-build.lock.
#
# snapshot.ubuntu.com intermittently answers 5xx or stalls. apt only warns
# when an index fails and then cannot find the packages, so apt retries each
# download with backoff and a bounded timeout.
ARG CUDA_IMAGE=nvidia/cuda:13.2.1-devel-ubuntu24.04@sha256:44a9504c6dfb50b1241464241b02a93871928f373de6f5a644cf5fe9f080aa63
FROM ${CUDA_IMAGE}

ARG UBUNTU_SNAPSHOT=20260926T000000Z
ENV DEBIAN_FRONTEND=noninteractive
RUN printf '%s\n' \
      'Acquire::Retries "20";' \
      'Acquire::Retries::Delay::Maximum "30";' \
      'Acquire::http::Timeout "60";' \
      'Acquire::https::Timeout "60";' \
      > /etc/apt/apt.conf.d/80-qvac-grid-retries
RUN mkdir /tmp/apt-nvidia \
 && mv /etc/apt/sources.list.d/cuda-*.list /tmp/apt-nvidia/ \
 && apt-get update --error-on=any --snapshot "${UBUNTU_SNAPSHOT}" \
 && apt-get install -y --no-install-recommends --snapshot "${UBUNTU_SNAPSHOT}" \
      build-essential cmake ninja-build git \
      python3.12 python3.12-venv python3.12-dev \
      libzmq3-dev cppzmq-dev libmsgpack-cxx-dev libunistring-dev libpcre2-dev \
      libpng-dev libjpeg-turbo8-dev \
 && rm -rf /var/lib/apt/lists/* \
 && mv /tmp/apt-nvidia/* /etc/apt/sources.list.d/ && rmdir /tmp/apt-nvidia

# Python environment: the LibTorch, tvm-ffi, NCCL and XGrammar libraries the
# server links, and the kernel compilers the run-time sidecar uses.
COPY docker/requirements-build.lock /opt/qvac-grid-build/requirements-build.lock
RUN python3.12 -m venv /opt/qvac-grid-build/venv \
 && /opt/qvac-grid-build/venv/bin/pip install --no-cache-dir --require-hashes --no-deps \
      --index-url https://download.pytorch.org/whl/cu132 \
      --extra-index-url https://pypi.org/simple \
      -r /opt/qvac-grid-build/requirements-build.lock

# Source patches to the installed FlashInfer package: the run-time compile
# reads its csrc, and its cache key hashes every installed source file.
COPY patches/flashinfer-python /opt/qvac-grid-build/patches/flashinfer-python
RUN cd /opt/qvac-grid-build/venv/lib/python3.12/site-packages/flashinfer \
 && for p in /opt/qvac-grid-build/patches/flashinfer-python/*.patch; do patch -p1 --forward < "$p"; done

# XGrammar's C++ API for structured output: the xgrammar wheel ships
# libxgrammar_bindings.so but no headers, so they come from the same release's
# source archive, checked by SHA-256.
ARG XGRAMMAR_VERSION=0.2.7
ARG XGRAMMAR_SDIST_URL=https://files.pythonhosted.org/packages/81/e8/21a1661542d541c3c11e56062a213f6405824845a7fc8d3874447d5c6775/xgrammar-0.2.7.tar.gz
ARG XGRAMMAR_SDIST_SHA256=7674afeee5e6eff9672627b62d5ab0aa2347ea51674f4d78a5c160029f92bc3e
RUN mkdir -p /opt/qvac-grid-build/xgrammar && cd /tmp \
 && python3.12 -c "import sys, urllib.request; urllib.request.urlretrieve(sys.argv[1], 'xgrammar.tar.gz')" "${XGRAMMAR_SDIST_URL}" \
 && echo "${XGRAMMAR_SDIST_SHA256}  xgrammar.tar.gz" | sha256sum -c - \
 && tar -xzf xgrammar.tar.gz "xgrammar-${XGRAMMAR_VERSION}/include" \
 && mv "xgrammar-${XGRAMMAR_VERSION}/include" /opt/qvac-grid-build/xgrammar/ \
 && rm -rf xgrammar.tar.gz "xgrammar-${XGRAMMAR_VERSION}" \
 && ln -s /opt/qvac-grid-build/venv/lib/python3.12/site-packages/xgrammar/libxgrammar_bindings.so \
      /opt/qvac-grid-build/xgrammar/libxgrammar_bindings.so

# TORCH_CUDA_ARCH_LIST pins LibTorch's architecture list instead of probing the
# local GPU. Override the build argument for the package target (for example
# 12.0a for RTX 5090); reference runtimes inherit this value for auxiliary Torch
# extensions, including FlashInfer autotuning timers. CUDA_DISABLE_PTX_JIT
# makes a kernel without machine code for the GPU fail instead of being
# compiled by the driver.
ARG QVAC_GRID_TORCH_CUDA_ARCH_LIST=9.0a
ENV PATH=/opt/qvac-grid-build/venv/bin:${PATH} \
    QVAC_GRID_CUDA_ROOT=/usr/local/cuda \
    QVAC_GRID_LIBTORCH_ROOT=/opt/qvac-grid-build/venv/lib/python3.12/site-packages/torch \
    QVAC_GRID_TVM_FFI_ROOT=/opt/qvac-grid-build/venv/lib/python3.12/site-packages/tvm_ffi \
    QVAC_GRID_NCCL_ROOT=/opt/qvac-grid-build/venv/lib/python3.12/site-packages/nvidia/nccl \
    QVAC_GRID_FLASHINFER_ROOT=/opt/qvac-grid-build/venv/lib/python3.12/site-packages/flashinfer \
    QVAC_GRID_DEEP_GEMM_ROOT=/opt/qvac-grid-build/venv/lib/python3.12/site-packages/deep_gemm \
    QVAC_GRID_XGRAMMAR_ROOT=/opt/qvac-grid-build/xgrammar \
    TORCH_CUDA_ARCH_LIST=${QVAC_GRID_TORCH_CUDA_ARCH_LIST} \
    CUDA_DISABLE_PTX_JIT=1

# The shared libraries the server links, so it starts from the image without
# further setup.
ENV LD_LIBRARY_PATH=${QVAC_GRID_LIBTORCH_ROOT}/lib:${QVAC_GRID_NCCL_ROOT}/lib:${QVAC_GRID_TVM_FFI_ROOT}/lib:${QVAC_GRID_XGRAMMAR_ROOT}:${QVAC_GRID_CUDA_ROOT}/lib64:${LD_LIBRARY_PATH}
