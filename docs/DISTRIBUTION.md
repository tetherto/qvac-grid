<a id="building-and-distributing-qvac-grid"></a>

# Distributing QVAC Grid

For a first deployment, ship the [install tree](#install-the-server) and
keep a writable compile cache on the serving host. The server loads
ahead-of-time (AOT) kernels from a package. A separate process, the
**compile sidecar**, builds other kernels as requests arrive.

<a id="which-mode-should-i-use"></a>

## Distribution modes

| Use case | What to deliver | What happens on the serving host |
|---|---|---|
| Developing the server or toolchain | Source checkout | Follow the [build guide](BUILD.md), then run in default mode. |
| First deployment or changing workloads | Install tree | The sidecar compiles on cache misses. Keep the cache across restarts. |
| Fixed workload with known shapes | Install tree and [prebuilt bundle](#record-and-export-a-bundle) | CuTe DSL still compiles locally. Other missing keys fail the request. |
| Avoiding duplicate vendor binaries | Bundle and install tree with a [rewritten package](#replace-package-files-with-wheel-references) | Install the exact wheels and bind their files before launch. |

**Using Humming or Inductor?** Keep the default mode. The [bundle exporter](../tools/aot/kernel_bundle.py)
and [loader](../src/kernels/kernel_bundle.cpp) support FlashInfer, DeepGEMM,
Triton and TileLang. They cannot replay Humming or Inductor plans.

<a id="build-and-deployment-pipeline"></a>

## Where you need a GPU

| Task | Hardware |
|---|---|
| Build the Linux image, cross-compile the server and AOT kernels, assemble packages, run CPU tests or install | A compatible build host without a GPU is sufficient. The reference image targets x86_64. |
| Export existing records, verify hashes or bind wheel references | No GPU required. Export needs access to the original files. |
| Run GPU tests | Match the test's GPU architecture and rank count. |
| Record a workload, tune kernels, validate results or measure performance | Match the production GPU type, parallel layout, model and workload. |

Two GPUs with the same CUDA architecture can select different kernels.
For example, DeepGEMM uses the number of streaming multiprocessors (SMs)
when choosing a template. A matching `sm90` directory alone cannot establish
that a recording covers another GPU.

<a id="glossary"></a>

## Install the server

After [building the server](BUILD.md#2-kernels-and-server), run these
commands from the repository root. This example uses the H100 build.

```bash
python3 tools/aot/license_inventory.py --check
cmake --install build-release-sm90 --prefix "$PWD/install"
```

Ship the entire prefix. Copying just `artifacts/` leaves out the sidecar,
notices and license texts.

| Path under the prefix | Contents |
|---|---|
| `bin/` | Server and rank worker |
| `lib/qvac-grid/` | Model registry, defaults and kernel packages grouped by GPU architecture |
| `lib/` | XGrammar bindings when configured |
| `share/qvac-grid/` | Sidecar tools, specs, first-party Python kernels, licenses, notices and binary inventory |

Each **package** contains a `manifest.json`, the listed AOT libraries and
data such as tuning tables. Libraries that several packages of a target
list are stored once, in `lib/qvac-grid/<target>/_shared/<sha256>/`, and the
manifests mark those records `"shared": true`. Copy a target's `_shared/`
with its packages; the layout uses no symlinks or hard links. The manifest identifies entry points, hashes,
provenance and recipes. The [templates](../kernels/packages) in the source
tree contain metadata and data. Package assembly supplies the binaries.

### Linked and loaded libraries

Provide the checkpoint, a compatible NVIDIA driver, CUDA runtime, cuBLAS,
LibTorch, NCCL, TVM-FFI and [system libraries](BUILD.md#1-toolchain).
Use the real driver on the host even if you linked against a stub in CI.
TileLang uses the installed `libtvm_runtime.so`, verified by hash.

Follow the [installed server instructions](RUNNING.md#installed-server)
to set the sidecar path and library search path. Keep the pinned Python
environment, compiler, toolkit and patched sources for local compilation.
The [build lock](../docker/requirements-build.lock) lists package versions.

<a id="kernel-families-what-is-compiled-and-shipped"></a>

## Kernel families

### AOT families

The [AOT rules](../cmake/QvacGridAotKernels.cmake) and
[TVM-FFI rules](../cmake/QvacGridTvmFfiModules.cmake) compile for explicit
targets. Each package includes only the modules in its manifest.

| Family | Build inputs |
|---|---|
| `common_ops` | sgl-kernel, FlashInfer, CUTLASS and LibTorch headers |
| FA3 `flash_ops` | FlashAttention and SGLang registration for SM90a |
| FlashMLA | SGLang's fork and CUTLASS helpers for SM90a and SM103a |
| TVM-FFI modules | SGLang JIT, KDA and first-party sources listed in `tvm_ffi_modules.json` |

### Sidecar families

| Family | What a bundle can supply |
|---|---|
| FlashInfer | Recorded outputs or references to matching JIT-cache and cubin wheels |
| DeepGEMM | Cubins for recorded template arguments |
| Triton | Cubins and launch metadata |
| TileLang | Shared libraries or cubins, plus a reference to the installed TVM runtime |
| CuTe DSL | Neither generated modules nor `libcute_dsl_runtime.so`. Install the [NVIDIA runtime](RUNNING.md#cute-dsl-runtime) locally. |
| Humming and Inductor | Unsupported in bundle mode |

For file-level licenses and attribution, see the
[binary inventory](../kernels/LICENSE_INVENTORY.md),
[third-party notices](../kernels/THIRD_PARTY_NOTICES.md) and
[license inventory tool](../tools/aot/license_inventory.py). Preserve
the notices for external dependencies as well as shipped files.

## Record and export a bundle

A **bundle** is a versioned export of observed compile requests. It
supplements the kernel package. A warm cache alone lacks the bundle's
manifest, provenance and license inventory.

### 1. Record on a production GPU type

Add these flags to the [server command](RUNNING.md#launching). Use a new
record directory after a source or toolchain change.

```text
--kernel-bundle-record-dir /path/to/records
--triton-compile-cache-dir /path/to/external-cache
```

Let warmup finish, exercise representative traffic, then stop the server.
Cover the shapes, batch sizes, graph buckets, backends, speculative modes
and media inputs used in production. Keep the cache files unchanged until
export finishes.

### 2. Export and verify

For FlashInfer, install the pinned JIT-cache provider for the target SM
and CUDA version and `flashinfer-cubin`. Pass their wheel roots with
`--install-root` so the exporter can reference matching files.

Replace `PACKAGE` with the package directory name and `PACKAGE_SHA256`
with the manifest digest from the export. For other GPUs, change both the
architecture number and directory name.

```bash
python3 tools/aot/kernel_bundle.py --records /path/to/records \
  --package-manifest /path/to/artifacts/sm90/PACKAGE/manifest.json \
  --arch 90 --output /path/to/bundles \
  --install-root /path/to/venv/lib/python3.12/site-packages
python3 tools/aot/license_inventory.py \
  --bundle /path/to/bundles/PACKAGE_SHA256/sm90 --check
```

### Replace package files with wheel references

Skip this step if you ship the full AOT package. Otherwise, add
`--package-output /path/to/new-package` and one
`--package-reference PACKAGED_FILENAME=/installed/wheel/file.so` per
replacement **to the export command**. The new manifest hash identifies
the bundle. Deploy the rewritten package in the original registry layout.

Bind the replacement files on each destination. Keep the resulting
symlinks local to that host.

```bash
python3 tools/aot/kernel_bundle.py \
  --bind-package /path/to/new-package/manifest.json \
  --install-root /path/to/venv/lib/python3.12/site-packages
```

Verify numerical parity on the target hardware for each substitution.
Wheel metadata, file hashes and exported symbols establish file identity
and ABI compatibility only.

### 3. Launch and validate

Copy the entire bundle root. Remove `--kernel-bundle-record-dir` and add
the following flags to the launch command. Repeat the install-root flag
for each wheel directory.

```text
--kernel-bundle /path/to/bundles
--kernel-bundle-install-root /path/to/venv/lib/python3.12/site-packages
```

## Known limits

Recording and replay are mutually exclusive and apply to every rank.
Replay checks the package manifest hash, architecture and request identity.
Device ordinals can change, but device-dependent parameters remain part
of the key.

Run the production workload again. Startup checks only the keys it uses.
If a later request hits a missing key, use the reported request details
to extend coverage and export again. See the
[bundle lookup rules](ARCHITECTURE.md#optional-prebuilt-cache-bundle).
