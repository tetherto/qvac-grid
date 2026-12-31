# How the kernel packages are built

C++/CUDA kernels other than FlashInfer's are compiled ahead of time (AOT)
from pinned sources. FlashInfer, DeepGEMM and Python-DSL kernels (Triton,
TileLang, CuTe DSL) are compiled on demand by a separate compile sidecar.
The serving process loads finished machine code and runs no Python,
compiler or driver PTX JIT. See
[FlashInfer runtime compilation](#flashinfer-runtime-compilation) for its
recipes, cache, dependencies and startup behavior.

```
pinned sources ──configure──▶ patched sources
                                        │
                                  `artifacts` build
                                        ▼
                  build-release-sm90/aot/sm90/<file> + <file>.provenance.json
                                        │
   kernels/packages/sm90/<model>/ ──`qvac_grid_packages`
   (manifest.json template,             │  (tools/aot/build_package.py)
    tuning.json, serving.json)          ▼
                  build-release-sm90/artifacts/sm90/<model>/<file> + manifest.json (SHA-256)
                                        │
                                   server startup
                                        ▼
                   verify AOT hashes; sidecar compiles runtime recipes; load native code
```

No kernel binary is committed. A package template,
`packages/<target>/<model>/`, is the definition of a package: its
`manifest.json` lists every kernel file with its ABI and selection metadata
and the SHA-256 and size of the validated build, and the data files recorded
on the target GPU (for example `tuning.json` and `serving.json`) sit next
to it. `custom_all_reduce_v2.json` is not committed: the build generates it
from the downloaded SGLang source.

## Pinned inputs

| Input | Pinned by | Defined in |
|---|---|---|
| SGLang kernel sources | commit (`QVAC_GRID_DEP_SGLANG_COMMIT`), SHA-256 | `cmake/QvacGridDependencies.cmake` |
| FlashInfer sources for `common_ops` | the commit the SGLang kernel sources build against, SHA-256 | `cmake/QvacGridDependencies.cmake` |
| FlashMLA and its CUTLASS | sgl-project/FlashMLA tag `v1.0.5` (`85b5264b`, the source of `sgl-flash-mla==1.0.5` and its `_C_legacy` extension) and the CUTLASS commit it pins as a submodule, SHA-256 | `cmake/QvacGridDependencies.cmake` |
| CUTLASS for `common_ops` | release `v4.2.0`, SHA-256 | `cmake/QvacGridDependencies.cmake` |
| FA3 (`sgl_fa3`) | sgl-project/sgl-flash-attn commit `4d03021a`, SHA-256 | `cmake/QvacGridDependencies.cmake` |
| Compilers and libraries (Triton, TileLang, CuTe DSL, FlashInfer, DeepGEMM, LibTorch, …) | package versions, plus a hash lock of every transitive dependency | `docker/requirements-build.txt`, `docker/requirements-build.lock` |
| CUDA toolkit and system packages | base image digest, dated Ubuntu snapshot | `docker/build.Dockerfile` |

Source archives are downloaded when CMake configures; none of them is copied
into this repository. The few changes they need are patch files in
`patches/<project>/`, applied with `patch --fuzz=0`, so a source that drifts
makes the build fail instead of patching the wrong place. See
[`README.md`](README.md) for the patches and for bumping a source.
`cmake/QvacGridDependencies.cmake` holds the production dependency closure;
`-DQVAC_GRID_DEPENDENCY_PROFILE=<file>` includes an experimental profile on
top of it, for a separate build tree.

### Revision records

Every record that depends on the SGLang commit names it:

- Each spec in `kernels/specs/` records `recipe_source_revision` (the
  revision its recipes follow) and `reference_revision` (the revision its
  entries were recorded or checked at). While the two differ the spec is
  marked `preparation_only`. `compiler_releases.json` pins releases only
  and records neither.
- Each package manifest records `upstream_sglang_commit`.
  `tools/aot/build_package.py` refuses a template whose revision differs from
  the build's SGLang commit, and a kernel whose provenance names another
  SGLang revision, before writing any output. The server refuses a manifest
  whose `upstream_sglang_commit` is not the revision it was built for.

The SM90, SM103, SM120 and SM121 templates record the build's SGLang
commit. When the pin moves, a target's templates require preparation until
they are qualified again. To build such a target, prepare a template for the
build's commit with `tools/aot/target_profile.py` and configure the build to
use it (shown for SM103):

```bash
python3 tools/aot/target_profile.py \
  --profile kernels/specs/targets/production.json \
  --output build-sm103-preparation/specs --package-target sm103 \
  --packages-output build-sm103-preparation/packages/sm103
cmake -S . -B /path/to/sm103-build -DQVAC_GRID_CUDA_ARCH=103a \
  -DQVAC_GRID_BUILD_AOT_KERNELS=ON \
  -DQVAC_GRID_PACKAGE_TEMPLATE_DIR="$PWD/build-sm103-preparation/packages/sm103"
cmake --build /path/to/sm103-build --target qvac_grid_packages
```

`target_profile.py` writes the specs for the build's commit to `--output`
and copies the target's templates to `--packages-output`, stamped with that
commit and `preparation_only`. It regenerates the FlashInfer recipe records
and ABI metadata. Every TVM-FFI module the specs assign to the package and
target that the template does not list gets a record with placeholder hashes,
which `build_package.py` replaces from the actual build output and its
provenance.
The outputs must be separate from `kernels/specs` and `kernels/packages`.
The tool does not re-record autotune tables or reference data: record them
again on the target GPU at the build's commit
([Per-GPU autotune tables](#per-gpu-autotune-tables)) before promoting the
template. Never edit a stamp by hand. `--registry-output <file> --upstream-source <tree>`
also writes a matching model registry.

#### SM90 references at the current revision

The SM90 references were recorded again at the current revision on H100,
with reference servers running the SM90 packages' configurations. A spec
takes the current revision as `reference_revision`, without
`preparation_only`, only when every entry in it was recorded or derived
again; an old entry whose id the new run reproduces is evidence, not a new
record.

- `c10_libraries.json` and `flashinfer_globaltimer.json` carry the current
  revision.
- `tvm_ffi_modules.json`, `cute_dsl_kernels.json` and
  `flashinfer_jit_modules.json` hold SM10x, SM12x or TP8 entries, and
  `python_kernel_modules.json` holds values evaluated on DGX Spark; they
  keep the previous revision. The SM90 CuTe DSL entries compile at the
  current revision.
- Package data recorded at the current revision: the Qwen4Exp FlashInfer
  tuning section (serving runs no FlashInfer autotune), GLM-5.3-Flash's
  unquantized MoE section (no tuned configuration for any packaged key) and
  Qwen3.5's vision attention reference. GLM-5.3-Flash's KDA `provenance`
  section keeps the previous revision: autotuning again picks other
  near-equal tactics for some keys, and two runs disagree with each other.
  The SM90 manifests keep the previous revision as `reference_revision`,
  because specs their kernels come from keep it too.

The SM120 `qwen3_5` FlashInfer and Triton tables were recorded again at the
current revision on the RTX 5090 ([SM120](#sm120-rtx-5090)), and its
manifest keeps the previous `reference_revision` for the same reason as
SM90's. `fp4_gemm_policy.json` carries the current revision without a new
recording: the one kernel source it lists,
`kda_kernels/qwen3x_nvfp4_gemm_sm120.py`, is the same file at both
revisions.

## Running a build

Inside the build image (see the [build guide](../docs/BUILD.md)); no build
step needs a GPU:

```bash
cmake --preset release-sm90                     # 1. configure (QVAC_GRID_BUILD_AOT_KERNELS=ON)
cmake --build --preset release-sm90             # 2. and 3. kernels, packages, server
```

1. **Configure** downloads and patches the sources. Configuring fails if a
   library root that enables a kernel family is missing, so a build can
   never silently skip part of a package. The Triton and TileLang kernel
   package (`qvac_grid_triton_kernels`) is generated by the compile sidecar
   on its first start, not by the build; see
   [runtime requirements](../docs/RUNNING.md#runtime-requirements).
2. **`artifacts`** compiles the AOT families below into
   `build-release-sm90/aot/sm90/` (`cmake --build --preset artifacts-sm90`
   runs only this step). Each output gets a `.provenance.json` with its
   compilers, dependency versions and a digest of its sources.
3. **`qvac_grid_packages`** (part of `all`, and a dependency of
   `qvac_grid_server`) runs `tools/aot/build_package.py` for every template
   in `packages/sm90/`: it copies each kernel file the template lists from
   `aot/sm90/` into `build-release-sm90/artifacts/sm90/<model>/`, rewrites
   its record (SHA-256, size, provenance, source and instantiation
   digests), copies the recorded data files and generates
   `custom_all_reduce_v2.json`. A file the template lists that the build did
   not produce fails the step, naming it. Spec entries the template does not
   list are built but not packaged. A rebuilt file whose SHA-256 differs
   from the template's validated one is reported as a warning: the package
   serves it, but it has not been validated on hardware. Run the tool with
   `--require-identical` to make that an error. The output manifest names
   its template (`package_template`).

The presets read the dependency roots from the environment
(`QVAC_GRID_LIBTORCH_ROOT`, `QVAC_GRID_CUDA_ROOT`, `QVAC_GRID_NCCL_ROOT`,
`QVAC_GRID_TVM_FFI_ROOT`, `QVAC_GRID_XGRAMMAR_ROOT`,
`QVAC_GRID_FLASHINFER_ROOT`, `QVAC_GRID_DEEP_GEMM_ROOT`).
`QVAC_GRID_PACKAGE_TEMPLATE_DIR` selects another template directory.

Without `QVAC_GRID_BUILD_AOT_KERNELS`, `qvac_grid_packages` stages the
prebuilt packages named by `-DQVAC_GRID_PACKAGE_DIR=<dir>` (for example
`<build>/artifacts/sm90` of another build) instead; with neither, the build
has no packages and configure says so.

After validating a build on the target GPU, record its hashes in the
templates with `cmake --build build-release-sm90 --target
qvac_grid_refresh_packages` (`tools/aot/refresh_package.py --records-only
--data-from`): it rewrites only the affected template records (and those of
generated data files) and copies no binaries. It then regenerates
`kernels/LICENSE_INVENTORY.md`. The CTest test `qvac_grid_license_inventory`
(label `cpu`) fails if the committed inventory no longer matches the
templates, and `qvac_grid_package_templates` fails if the template a build
packages from (the committed one at the pinned commit, otherwise the one
`target_profile.py` prepares) lists a file no spec builds or leaves out a
spec entry of its package and target.

## Kernel families

| Family | Outputs | Built by | Spec | GPU needed |
|---|---|---|---|---|
| sgl-kernel `common_ops` (LibTorch operators) | 1 `.so` | nvcc, CMake project `build/common_ops` | source list in its `CMakeLists.txt` | no |
| SGLang JIT kernels as tvm-ffi modules | one `.so` per spec entry and target, from the SGLang JIT kernel headers | nvcc, `cmake/QvacGridTvmFfiModules.cmake` | `specs/tvm_ffi_modules.json` | no |
| FlashMLA (SM90, sgl-flash-mla `_C_legacy`) | 1 `.so` | nvcc, CMake project `build/flashmla` | `csrc_legacy/` source list in its `CMakeLists.txt` | no |
| FA3 (`sgl_fa3`, SM90) | 1 `.so` | nvcc, CMake project `build/flash_ops` (`qvac_grid_flash_ops_build`) | forward specializations listed in its `CMakeLists.txt` | no |
| FlashInfer modules, including `trtllm_comm` | runtime cache only | FlashInfer's own JitSpec in the sidecar | `specs/flashinfer_jit_modules.json` | compilation generally no; tuning yes |
| DeepGEMM | none shipped: compiled at run time | nvcc on the instantiation the server derives, `tools/aot/deep_gemm_kernels.py compile-one` | `specs/compiler_releases.json` (the sgl-deep-gemm release) | no |
| Humming MoE GEMMs | none shipped: compiled at run time | the pinned `humming-kernels` release, `tools/aot/humming_kernels.py` | `specs/humming_kernels.json` | yes |
| TileLang | none shipped: compiled at run time | TileLang code generation + nvcc, `tools/aot/tilelang_kernels.py compile-one` | `specs/compiler_releases.json` (the TileLang release) | no |
| Triton | none shipped: compiled at run time | Triton compiler, `tools/aot/triton_compile_sidecar.py` | `specs/compiler_releases.json` (the Triton release) | no |
| CuTe DSL | none shipped: compiled at run time | CuTe DSL compiler, `tools/aot/cute_dsl_kernels.py compile-one` | `specs/cute_dsl_kernels.json` (recipes) | some recipes |

The specs list exactly what to build, so the build never decides anything
by itself: there is no autotuning and no GPU detection, and the target is
always the package's architecture. Kernels whose compiler is Python
(Triton, TileLang, CuTe DSL) are not built ahead of time: the server
compiles them on first use in a sidecar process, with the pinned releases,
for the parameters derived from the checkpoint, the flags and the device
([`ARCHITECTURE.md`](../docs/ARCHITECTURE.md#python-dsl-kernels-compiled-at-run-time)).
Some CuTe DSL recipes need the GPU: FA4 and FlashInfer compile those
kernels on first launch, so the recipe runs the kernel once and exports the
result, on the GPU that requested the module. Details per spec are in
[`specs/README.md`](specs/README.md).

## Triton: specializations compiled at run time

A Triton cubin is determined by its source and by the exact settings it was
compiled with: argument types, constant values, pointer alignment, warps
and stages. They are known only when a kernel first runs, so each launch
computes its specialization key from the real arguments, and the sidecar
compiles a key the first time it is seen, with the Triton release
`specs/compiler_releases.json` pins. The server launches the cubin with Triton's own kernel parameter list (the
arguments, then null global and profile scratch pointers); the sidecar
rejects kernels that would need anything else, such as scratch memory or
clusters ([details](specs/README.md#runtime-compile-packages)).

## Reproducible builds

Two builds of the same commit at the same path produce byte-identical
files, provenance included. The inputs are pinned:

- source archives by SHA-256 (`cmake/QvacGridDependencies.cmake`), patches
  applied with `--fuzz=0`;
- the build image by digest, Ubuntu packages through a dated
  snapshot.ubuntu.com snapshot, and Python packages through the hash-locked
  `docker/requirements-build.lock` (`docker/build.Dockerfile`).

The steps that would otherwise vary between runs or hosts are fixed:

- nvcc gets a `--frandom-seed` per source file (CUDA 13 and later), so the
  symbol names it generates do not depend on its process id; nvcc-built
  libraries are linked with `--strip-all`, which drops the local symbol
  table where the host compiler records nvcc's process-id based file names
  (exports stay in the dynamic symbol table); `-ffile-prefix-map` keeps
  source paths out of host code;
- ptxas drops the debug sections (`-suppress-debug-info`) of Triton and
  TileLang kernels in their run-time compiles, because they record absolute
  paths and temporary directory names; line info stays on during
  compilation, as turning it off changes register allocation for some
  Triton kernels;
- compiler caches live in the build tree (TileLang's is disabled), and the
  generated kernel sources get a fixed modification time;
- configuring with `QVAC_GRID_BUILD_AOT_KERNELS=ON` fails if a library root
  that enables a kernel family is missing, instead of building an
  incomplete package.

One limit remains: builds are identical only at the same path. nvcc derives
the `_INTERNAL_<hash>` names of internal-linkage device symbols from the
absolute source path, and some modules (the `kvcache_*` TVM-FFI modules)
embed the absolute path of a header from the fetched SGLang source. The
build image fixes the path (the repository is mounted at `/src`); native
builds in different directories differ in those names and paths, and
`build_package.py` reports those files as differing from the validated
package.

## At runtime

At startup the server:

1. finds the package's `manifest.json`, checks that its
   `upstream_sglang_commit` is the build's SGLang commit and checks the
   SHA-256 and size of every file it lists;
2. loads `.so` modules through LibTorch or tvm-ffi and `.cubin` files
   through the CUDA driver API. `CUDA_DISABLE_PTX_JIT=1` turns any kernel
   that would need compiling by the driver into an error;
3. starts the compile sidecar on the first compile request; it compiles
   FlashInfer, DeepGEMM, Triton, TileLang and CuTe DSL kernels on first use
   (cached on disk). Before loading a CuTe DSL module the server checks
   NVIDIA's CuTe DSL runtime against its pinned SHA-256 and loads it. Its
   license does not allow redistribution, so it comes from
   `QVAC_GRID_CUTE_DSL_RUNTIME` (optional) or the installed
   `nvidia-cutlass-dsl` release. Before loading a TileLang TVM-FFI module
   (DeepSeek's mHC) it likewise checks and loads the installed tilelang
   release's `libtvm_runtime.so`. Settings, cache layout and failure
   handling are in
   [`ARCHITECTURE.md`](../docs/ARCHITECTURE.md#python-dsl-kernels-compiled-at-run-time).

`tools/deepseek_parity/deepseek_runtime_purity.py` traces a serving run and
fails if the server or a rank worker executes Python or a compiler, if
NVRTC is called, or if a PTX file is opened; the process tree of the
configured sidecar script (`--sidecar-script`) is exempt.

## Packages

Every package is built from the pinned sources by the user's build (each
record's provenance names its CMake producer); the repository holds only
the templates, whose hashes are those of the validated build. FlashInfer
modules are runtime recipes (`flashinfer_modules`), and DeepGEMM, Triton,
TileLang and CuTe DSL kernels are compiled at run time, so none of them has
a record; a package that lists a FlashInfer binary or a DeepGEMM or Triton
cubin is refused.

| Package | Serves | Contents |
|---|---|---|
| `sm90/deepseek_v4_tp4` | DeepSeek V4 (and its DSpark draft), TP4 | tvm-ffi modules (first-party included), `common_ops`, FlashMLA; FlashInfer `sampling`, `trtllm_comm`, globaltimer and `fused_moe_mxfp4` recipes |
| `sm90/deepseek_v41_tp8` | DeepSeek V4.1, TP8 | tvm-ffi modules (first-party included), `common_ops`, FA3, FlashMLA; FlashInfer `sampling`, `trtllm_comm` and globaltimer recipes |
| `sm90/qwen4_exp` | Qwen3.8-Flash-Next (Qwen4Exp), FP8 and ModelOpt mixed NVFP4 | tvm-ffi modules (first-party included, Marlin W4A16 MoE for NVFP4 experts, `moe_permute_prepare` and `route_permute_prepare` for grouped Humming experts), `common_ops`, FA3 (DFLASH draft attention); FlashInfer `sampling`, `trtllm_comm`, globaltimer and `topk` recipes; Humming experts compiled at run time |
| `sm90/qwen3_5` | Qwen3.5, any valid TP | tvm-ffi modules, `common_ops`, FA3; FlashInfer prefill, `sampling`, `quantization`, `trtllm_comm`, globaltimer, `topk` and `cascade` recipes |
| `sm90/glm5_next` | GLM-5.3-Flash | tvm-ffi modules including grouped expert routing, `common_ops`, FA3, Humming sidecar plans for NVFP4 experts, FlashInfer `sampling` and `topk` recipes |
| `sm103/glm5_next` | GLM-5.3-Flash, NVFP4 and block FP8, TP2, TP4 and TP8 (B300) | tvm-ffi modules (including row transport, planar causal convolution and the 288x4096 router GEMM), `common_ops`; FlashInfer `sampling`, `trtllm_fmha` and `trtllm_fused_moe` recipes |
| `sm103/deepseek_v41_tp4` | DeepSeek V4.1, TP4 (B300) | tvm-ffi modules, `common_ops`, FlashMLA; FlashInfer `sampling`, `trtllm_comm`, globaltimer and `trtllm_fused_moe` recipes |
| `sm103/deepseek_v41_tp8` | DeepSeek V4.1, TP8 (B300) | as `sm103/deepseek_v41_tp4`, with the world-size 8 collectives |
| `sm103/glm_moe_dsa` | GLM-5.3, block FP8 and NVFP4 experts, TP4 and TP8 (B300) | tvm-ffi modules (RoPE MLA writer, V3.2 DSA indexer, top-k v2, packed-UE8M0 activation quantizers, 256x6144 router GEMM, row transport), `common_ops`; FlashInfer `rope`, `gemm`, `sampling`, `trtllm_comm`, `trtllm_mnnvl_comm`, globaltimer, `trtllm_fmha` and `trtllm_fused_moe` recipes |
| `sm120/qwen3_5` | Qwen3.5 NVFP4, TP1 and TP2 | tvm-ffi modules; FlashInfer prefill, FP4 GEMM and quantization, `gemm`, `sampling`, `quantization`, `trtllm_comm`, globaltimer, `topk` and `cascade` recipes |
| `sm121/qwen3_5` | Qwen3.5 NVFP4, TP1 | as `sm120/qwen3_5`, without the SM120-only KDA kernels |

Every `sm90/qwen4_exp` record is TP-independent (no rank count in its ABI),
so the package serves any TP size whose rank-local GDN KKT key its
`tuning.json` holds: TP1, TP2 and TP4, and the attention-TP sizes of their
data-parallel layouts. The manifest ID (`qwen4-exp-fp8-nvfp4-sm90-tp2-v1`) keeps
`tp2` in its name. Preserve the source cache provenance when refreshing the
package's tuning data and its manifest hash.

`sm90/glm5_next`'s `tuning.json` records the H100 KDA Triton autotuner
choices per rank-local head layout, the unquantized MoE configurations and
the hashes of the source fixtures. The shared dispatcher looks choices up by
rank-local key; a key the table does not hold is an error naming the kernel.

The SM90 packages share the build's single sm90a
`libsgl_kernel_common_ops_sm90a.so`. Speculative tree build/verify and
sampled verify use the `speculative_tree` and
`speculative_sampling_<vec>_<deterministic>` JIT modules. HiCache adds
`common_ops` (direct and MLA C10 transfers) and the `transfer_mamba` and
`hicache_*` transfer modules to every SM90 package through the specs and
templates. The DeepSeek V4 and V4.1 templates also list their
compressed-cache staged row sizes (`hicache_staged_<bytes>`), and V4 lists
`hicache_compressed_token`; row sizes are spec data, selected by
`element_bytes` at attach time. V4 lists the checkpoint rows of both ring
sizes (speculative decoding doubles them);
`qvac_grid_deepseek_v4_kv_pool_smoke` checks the package covers every row
the pool exports. GLM NEXTN uses the same TP-independent greedy and
target-only sampled acceptance modules, selected through the shared specs.
Top-k/top-p renormalization uses the pinned FlashInfer `sampling` recipe;
its compiled library stays in the external sidecar cache.

The DeepSeek top-k v2 module (`dpsk_v4_topk_v2_true`) is compiled with the
device's persistent-cluster limits, the values
`cudaOccupancyMaxActiveClusters` reports (`-DSGL_TOPK_V2_MAX_C8_OCC2` and
`-DSGL_TOPK_V2_MAX_C16_OCC1`, per target in `extra_cuda_cflags_by_target`).
Its record names the values as selectors (`max_active_clusters_c8_occ2`,
`max_active_clusters_c16_occ1`), and the runtime runs the
`occupancy_cluster_probe` module on the device before loading it: a device
that reports other values is rejected, naming them.

## GLM SM103 package

`cmake --preset release-sm103` and `cmake --build --preset release-sm103
--target qvac_grid_packages` build `artifacts/sm103/glm5_next` from the same
tooling. Set the dependency-root
environment variables as for SM90. For split CUDA installations, include
the pip CUDA library directory in `CMAKE_LIBRARY_PATH` so the `common_ops`
sub-build finds cuBLAS and cuBLASLt.

The package covers TP2, TP4 and TP8: precise-math SM10x
`common_ops`, pooled DSA top-k, Hadamard, routing and projection
specializations, activation and topology-selected custom collectives.
FlashInfer's TRT-LLM sparse MLA and NVFP4 MoE are hashed runtime recipes,
never packaged binaries. The shared NEXTN tree/greedy verify and
deterministic sampled-verify modules also target SM103a; FlashInfer
sampling stays a runtime recipe. SM10x NVFP4 linear quantization and GEMM
and KDA prefill use FlashInfer's CuTe DSL runtime recipes. No Hopper Marlin,
FA3 or FlashMLA binaries or H100 tuning records are part of it.
`kernel_dispatch.json` is a package data file.

The shared BF16 linear dispatcher uses the `sglang_bf16_gemm` CuTe DSL
recipe, which compiles the CuTe DSL BF16 GEMM of the SGLang source tree. It
evaluates the source's direct/Split-K selector before the shape and tactic
selection and exports the selected runner with its original tensor layout.
The source's imports are adapted to the compile process's CUDA properties
and to unused logging and op-registration hooks; kernel bodies and
selection tables are unchanged, and the SGLang serving package is not
imported. The source hash is part of the cache key, together with the
unquantized-linear selector and the installed FlashInfer direct/Split-K
sources. Shapes the selector assigns to ATen build no module; the serving
process uses LibTorch for them.

`sglang_kda_mtp_verify` compiles `kda_decode_mtp.py`
(`fused_kda_decode_mtp_dspark`) from the SGLang source tree at run time for
SM10x KDA verify (`--linear-attn-verify-backend nv_cutedsl`); only its
JIT-cache import is adapted. One module is built per exact layout and batch
size, exporting `__tvm_ffi_kda_mtp_verify`.

`sglang_bf16_gemm` and `flashinfer_mm_fp4` are keyed per call: M stays a
runtime argument. The sidecar's resolver child
(`cute_dsl_kernels.py resolve-server`, no GPU visible) runs the recipe's
selection for each call's (M, N, K) from the device's SM version and SM
count and returns the identity the compiled kernel is cached by (BF16:
backend and tactic, plus N and K for direct and warp Split-K; FP4:
FlashInfer's module cache key). One library is built per identity, calls
with the same identity share it, and a compile whose selection differs from
the resolver's is rejected. A new prefill M therefore costs a host
selection, not a compile.

Image preparation uses `vision_fa4_varlen` in `specs/cute_dsl_kernels.json`.
The `sglang_fa4_varlen` recipe compiles the FA4 copy vendored in the SGLang
source tree, with its SM10x dispatch (including SM103 TMEM row-max
selection). The sidecar hashes the vendored attention tree and JIT helpers.
Parameters are FA4's SM10x compile key for the call (dtype, Q and KV heads,
head dims, `q_stage`/`tile_m`), checked against FA4's own choice; Q/K/V
layouts and sequence lengths stay dynamic. It exports native TVM-FFI into
the external cache, never a packaged binary. The shared vision selector
binds it for SM10x encoders.

## DeepSeek V4.1 package

`sm90/deepseek_v41_tp8` adds to the V4 kernel set:

- `block_amax_fp32`, `dsv4_store_flashmla_p128` and
  `dsv4_store_flashmla_p256`: block-max and V4-layout cache-store kernels;
  the store is selected by manifest page-size and layout fields;
- `dsv4_compress_c1_*`, `dsv4_compress_c2_*` and `dsv4_index_k_*`: the
  low-ratio compressor and index-key writers, whose selectors bind ratio,
  head and RoPE dimensions, page size and KV layout;
- `nvlink_comm_push_*` and `nvlink_comm_pull_*`: the `NVLinkComm` all-gather
  push and pull specializations for vocabulary gathering, over the generic
  CustomAllReduceV2 communicator; only the pull path needs its multicast
  workspace. Dtype, world size
  and unroll are manifest selectors; the shared gather resolver never
  selects a module by model name;
- the first-party `dp_reduce_scatter_*`, `dp_ring_reduce_scatter_*` and
  `route_permute_prepare` modules
  (see [`README.md`](README.md));
- Marlin MoE (`moe_wna16_marlin_*`, `gptq_marlin_repack`), `route_warp_*`,
  `tiny_gemm_*` and `moe_permute_prepare`.

The Humming compile recipe supports NVFP4 experts with group-16 E4M3
scales, a per-expert global scale and BF16 activations. It builds indexed
GEMMs for the tensor-parallel layout and grouped GEMMs for expert parallelism.

Paged FP4 score and writeback, index quantization, store and gather, and C2
decode pooling are Triton kernels registered in `python_kernel_modules.json`
for the compile sidecar. The package's `fused_indexer_prefill.json` data
file declares the first-party dense BF16 prefill index scorer
(`fused_indexer_prefill._score_32_heads` in `build/python_kernels/`): 32
heads of dimension 128, four query rows and 128 keys per tile, compiled at
run time. `--enable-fused-indexer-prefill` selects it. Records whose ABI has no rank count are validated
through `supports_tensor_parallel_size`, keeping architecture and GPU
checks.

## DeepSeek V4.1 SM103 package

`sm103/deepseek_v41_tp4` serves DeepSeek V4.1 Flash on SM100/SM103 at TP4.
It holds the tvm-ffi modules of the target-only and DSpark paths, recorded
into the specs from an SGLang server's B300 JIT cache with
`tools/upstream_reference/jit_specs_from_cache.py`; FlashMLA's `_C_legacy`
for sm_103a, which the V4 KV layout uses; `common_ops`; and the TRT-LLM
fused MoE, sampling and communication runtime recipes. FlashMLA needs nvcc
13.1 or newer, which the build image's CUDA 13.2 toolkit provides
([build guide](../docs/BUILD.md)). The CuTe DSL MXFP8 linears and the
TRT-LLM MXFP4 experts compile at run time; `tuning.json` carries B300
autotune winners for both, recorded with FlashInfer 0.7.4 at the build's
SGLang commit (see the table's `provenance`). It also carries the expert
winners of a checkpoint with NVFP4 experts, recorded in that checkpoint's
own reference run. No Hopper Marlin, FA3 or H100 tuning records are copied. The DSpark,
mHC and low-ratio stream policies carry SM100's row limits: the side streams
run at every decode and verify row count, and the DSpark draft captures its
separate QKV stream up to 128 rows.
`mhc_projection_policy.json` records the SM100 mHC projection dispatch
(bf16x3 with 64 K slices and BLOCK_M 64 for 32 to 256 rows, DeepGEMM TF32
`hc_prenorm` for 257 to 4095, bf16x3 for 4096 to 65536, then TF32) and that
the fused HC combine and RMSNorm runs at every row count.
The attention uses the fused Q RoPE, inverse RoPE + WO-A, c1/c2 compressor
and index-K store kernels from the package.

`sm103/deepseek_v41_tp8` serves the same model at TP8 with the same module
set, policies and data, except for what depends on the world size: the
fused MoE and attention post collectives
(`moe_finalize_all_reduce_mhc_post_8_*`) and `custom_all_reduce_bf16_t_8_true`,
`kernel_dispatch.json` preferring the custom all-reduce at world size 8, and
a `tuning.json` recorded at TP8 (per-rank GEMM and MoE shapes, for both
expert formats). The NVLink
vocabulary gather has a world-size 8 push module; at eight ranks it needs
multicast and, without it, uses NCCL. Both packages can share one artifact
root: startup takes the one whose records serve the launch's TP size.

## Qwen3.5 packages

There is one Qwen3.5 package per GPU architecture. Each serves
`Qwen3_5ForConditionalGeneration` (text path) and `Qwen3_5ForCausalLM`; the
server refuses a package built for another architecture, and a missing
specialization is an error. How to run them is in the
[running guide](../docs/RUNNING.md#qwen35).

| Package | Manifest ID | Checkpoints | TP sizes |
|---|---|---|---|
| `sm90/qwen3_5` (H100) | `qwen3-5-sm90-anytp-v1` | BF16 `Qwen/Qwen3.8-27B`, `nvidia/Qwen3.8-27B-NVFP4` | any valid (BF16), 1 (NVFP4) |
| `sm120/qwen3_5` (RTX 5090) | `qwen3-5-nvfp4-sm120-tp1-tp2-v1` | `nvidia/Qwen3.8-27B-NVFP4`, `RadixArk/Qwen3.8-27B-NVFP4` | 1, 2 |
| `sm121/qwen3_5` · DGX Spark (GB10) | `qwen3-5-nvfp4-sm121-tp1-v1` | `nvidia/Qwen3.8-27B-NVFP4`, `RadixArk/Qwen3.8-27B-NVFP4` | 1 |

Every package is built the same way: configure a tree with
`-DQVAC_GRID_BUILD_AOT_KERNELS=ON` and `-DQVAC_GRID_CUDA_ARCH` set to the
package's architecture (`90a`, `120a` or `121a`) and build it;
`qvac_grid_packages` writes `<build>/artifacts/sm<NNN>/qwen3_5` from
`packages/sm<NNN>/qwen3_5`. FlashInfer, Triton and CuTe DSL kernels are not
built; the package carries FlashInfer recipes, and the sidecar compiles all
three at run time.

TP-independent AOT entries record `tp_independent` in their specs and
manifest selectors; their compiled ABI has no rank count. This does not
waive shape coverage. The CustomAllReduceV2 modules
(`custom_all_reduce_bf16_t_<world>_true`) are selected by the TP group's
world size, like a shape-specific entry, so they too are not tied to the
package's TP size. Their dispatch table is the package data file
`custom_all_reduce_v2`, written by `tools/aot/custom_all_reduce_v2_config.py`
for the package target from `configs/custom_all_reduce_v2.py` in the SGLang
source tree. Rank-local GDN KKT choices and Triton full-attention launch
geometry are recorded by `tools/upstream_reference/tune_qwen3_5_tp.py`,
which autotunes the SGLang kernels at the checkpoint dimensions.

### Creating or changing a template

1. Record the data files from an SGLang reference run on the **target
   GPU**; never copy another GPU's. `tuning.json` holds the FlashInfer GEMM
   and Triton autotune winners (normalized with
   `tools/upstream_reference/normalize_autotune.py`), and `serving.json`
   the run's chunked-prefill and maximum prefill sizes, its server
   arguments and, where they differ from those arguments, its default
   backends (`upstream_defaults`). A table recorded from several runs
   lists each run's arguments under `reference_runs`; `server_args` then
   holds the arguments the package's tests add. The any-TP packages add
   `custom_all_reduce_v2.json`, generated by the build. The normalizer
   keeps the runner and tactic of each entry; measurement metadata is not a
   launch argument. Keep the raw cache as provenance.
2. Build `artifacts` (or only the spec targets that changed) and assemble
   into a scratch directory, for example for the DGX Spark (GB10) package (reusing
   its data files):

   ```bash
   python3 tools/aot/assemble_package.py --package qwen3_5 --target sm121 \
     --manifest-id qwen3-5-nvfp4-sm121-tp1-v1 \
     --architecture Qwen3_5ForConditionalGeneration --architecture Qwen3_5ForCausalLM \
     --tensor-parallel-size 1 --built build-aot/aot/sm121 --output build-aot/assembled/qwen3_5 \
     --data tuning.json=kernels/packages/sm121/qwen3_5/tuning.json \
     --data serving.json=kernels/packages/sm121/qwen3_5/serving.json \
     --data triton_call_abis.json=kernels/packages/sm121/qwen3_5/triton_call_abis.json
   ```

   Assembly records each binary's SHA-256, size, compiler provenance,
   source digest and exported ABI. It collects every spec entry of the
   package, so drop records the package should not ship (the SM121 512-byte
   KV store above). To add spec entries to an existing package without
   rebuilding the rest, build only their targets (`qvac_grid_aot_<id>`, for
   example `qvac_grid_aot_communicator`) and pass `--only OPERATION` for
   each; the other records are kept.
3. Copy the assembled `manifest.json` and the recorded data files (not the
   binaries, not `custom_all_reduce_v2.json`) into
   `kernels/packages/sm121/qwen3_5/`, validate the built package on the
   target GPU, and run `python3 tools/aot/license_inventory.py`.

Adding a target to a FlashInfer recipe entry changes that recipe's hash,
so every manifest listing the recipe is refreshed
(`tests/runtime/flashinfer_runtime_test.py` checks them).

### SM90 (H100)

`sm90/qwen3_5` serves BF16 checkpoints at any valid TP size and the
ModelOpt mixed NVFP4 checkpoint `nvidia/Qwen3.8-27B-NVFP4`. It holds the
sm90 builds of the TVM-FFI modules the BF16 path needs (SiLU-and-mul, the
512/1024/2048-byte BF16 KV stores, CustomAllReduceV2's communicator and
world-2/4/8 kernels, sampling argmax, RoPE and the HiCache transfers), the
EAGLE tree build/verify and sampled-verify modules (`speculative_tree`,
`speculative_sampling_4_True`), FA3, and recipes for the BF16-KV
head-dim-256 and sliding-window head-dim-128 FlashInfer prefill, sampling,
quantization (including `segment_packbits`), `trtllm_comm`, top-k, cascade
and the globaltimer. For the mixed NVFP4 checkpoint it adds what the pinned
SGLang runs on SM90 by default: the Marlin W4A16 repack and BF16 GEMM
(`gptq_marlin_repack`, `gptq_marlin_bf16_t`; `--fp4-gemm-backend auto`
selects Marlin below SM100) for the NVFP4 MLP and LM head, the static FP8
requantization module (`per_tensor_quant_fp8_true_fp16_t`) and the
FlashInfer `gemm` recipe (`bmm_fp8`, cuBLASLt) for the FP8 attention and
linear-attention projections. FP8 KV runs on FA3 with the 1024-byte KV
store. Its data files are the CustomAllReduceV2 table for sm90,
`tuning.json`, and `serving.json`. `tuning.json` holds the H100 GDN KKT
autotune winners for every valid TP layout (`tune_qwen3_5_tp.py`) as root
`triton` rows, valid on every SM90 GPU, and one H100 80GB HBM3 table with
the `bmm_fp8` tactics of the NVFP4 reference run (`reference_runs` in
`serving.json`): the post-startup FlashInfer cache of the pinned SGLang
server, target and draft caches merged, imported with
`clone_autotune_package.py --runner fp8_gemm=CublasFp8GemmRunner`. The BF16
path reads no FlashInfer tactic, so it runs on any SM90 GPU; the NVFP4 path
needs a table for the GPU and refuses to start without one. A block-FP8
checkpoint has no QVAC Grid linear on any package.

Build it with `QVAC_GRID_CUDA_ARCH=90a`. Its template was assembled with
`--target sm90 --manifest-id qwen3-5-sm90-anytp-v1 --tensor-parallel-size 1`
and `--data` for `tuning.json`, `custom_all_reduce_v2.json`
(`tools/aot/custom_all_reduce_v2_config.py --target sm90`) and
`serving.json`.

`serving.json` records the server arguments of the SGLang reference run
(`--attention-backend flashinfer --linear-attn-prefill-backend triton`)
and, as `upstream_defaults`, the reference's SM90 defaults (FlashAttention
3 for full attention, FlashInfer's SM90 GDN prefill). The reference needs a
CUDA 13 toolkit (`CUDA_HOME`) for its JIT modules with the cu132 LibTorch:
with an older toolkit its CustomAllReduceV2 IPC module fails to compile and
it falls back to NCCL.

### SM120 (RTX 5090)

`sm120/qwen3_5` holds the SGLang TVM-FFI modules, FlashInfer runtime recipes
and the `tuning`, `serving`, `fp4_gemm_policy` and `triton_call_abis` data
files. Configure with `-DQVAC_GRID_CUDA_ARCH=120a`. It serves TP1 and TP2:
every record is TP-independent, the TP2 rank-local FP8 GEMV shapes and the
512-byte KV store are built from the pinned sources, and shape selection
rejects an absent specialization.

`tuning.json` holds the RTX 5090 table. It was recorded at the pinned
revision from SGLang reference servers on one and on two RTX 5090s with
`RadixArk/Qwen3.8-27B-NVFP4`, NEXTN and FP8 KV (`reference_runs` in
`serving.json` lists their arguments). Their post-startup FlashInfer caches (TP1 and TP2, target and
draft, every rank) were merged with `merge_flashinfer_caches.py`
([Per-GPU autotune tables](#per-gpu-autotune-tables)) and imported with the
Triton results. Choices are keyed by GEMM shape and Triton key, so the TP1
and TP2 rows do not collide, and `nvidia/Qwen3.8-27B-NVFP4` (same tensor
shapes, other scales) tunes the same keys.

The reference runs record no FlashInfer entries above the decode buckets, so
prefill-sized FP8 and NVFP4 GEMMs would run the fallback tactic -1, as the
reference runs do, and the autotuner times tactics eagerly, so some of its
decode picks are slower inside a CUDA graph (the CUTLASS StreamK tactics zero
a workspace before every launch). The rows marked `"recorded_by":
"tools/aot/tune_identical_tactics.py"` replace the tactic the server would
otherwise run (the reference run's, kept as `"reference_tactic"`, or the
fallback) with a faster one whose output equals it bit for bit at every M of
the bucket (an `fp8_gemm` tactic indexes the cuBLASLt heuristic list of the
exact M, so the tool checks each M). It compares Gaussian operands and
wide-range ones (each value, or each NVFP4 block, scaled by 2^U(-8, 8)) whose
K sums cancel: BF16 rounding of Gaussian outputs hides most differences in
accumulation order (split-K, StreamK), and the wide operands expose them.
The rows change speed, never outputs.

The same tool records the `bf16_gemm_modules` rows: the exact (M, N, K) of
unquantized BF16 linears for which a package module
(`kernels/csrc/qvac_grid/gemm/bf16_sequential_k_gemm.cuh`, the small-M
`in_proj_ba` GEMM) is bit-identical to F.linear's cuBLAS kernel on this GPU
and cuBLAS release, and faster. UnquantizedLinearMethod runs the module for
those shapes under `--bf16-gemm-backend auto`; `torch` keeps F.linear.
Re-record both with the table on the target GPU, after building the module
(`qvac_grid_aot_bf16_sequential_k_gemm_6_512`). Each shape and bucket is
tuned on its own, so the sweep can be split. Above bucket 1792 the
248320-wide LM head needs more than a 32 GB RTX 5090 holds (the tool keeps
six operand sets and their reference outputs), so it is swept to 1792; the
LM head's M is the number of running sequences.

```bash
T=kernels/packages/sm120/qwen3_5/tuning.json
python3 tools/aot/tune_identical_tactics.py --tuning "$T" --buckets 1-4096 \
  --fp8 16384:5120,14336:5120,5120:6144,8192:5120,7168:5120,5120:3072 \
  --fp4 34816:5120,5120:17408,17408:5120,5120:8704,124160:5120 \
  --bf16 96:5120,48:5120 --bf16-module \
  bf16_sequential_k_gemm_6_512=build/aot/sm120/libqvac_grid_bf16_sequential_k_gemm_s6_kb512_sm120a.so
python3 tools/aot/tune_identical_tactics.py --tuning "$T" --buckets 1-1792 --fp4 248320:5120
```

The tool rewrites the `tuning` record (SHA-256 and size) of the
`manifest.json` next to the table; `qvac_grid_refresh_packages` only
refreshes data files the package directory does not hold.

- SGLang JIT and FlashInfer modules compile for `sm_120f` on compute
  capability 12.0 (SM121 gets `sm_121a`).
- The table keeps the observed `kkt_solve` winners per head key. A run
  whose first chunked delta rule is small (a tensor dump with prefill
  graphs off, or a standalone capture) autotunes to a different block size,
  so fixtures come from a dump run that reuses the serving run's Triton
  cache.
- When recording, merge and import the caches, build `artifacts` for
  `120a`, and assemble with
  `--target sm120 --manifest-id qwen3-5-nvfp4-sm120-tp1-tp2-v1` (see
  [Creating or changing a template](#creating-or-changing-a-template)).

Two Kernel Design Agents kernels target compute capability (12, 0) only,
and the QVAC Grid linears use them when the package ships them, which only
this package does:

- `kda_sm120_fp8_skinny_gemm` (CUTLASS, `kda_kernels/sm120_fp8.py`), an AOT
  record: static per-tensor FP8 linears for the small-M shapes
  `kda_skinny_gemm_shape` accepts.
- `kda_qwen3x_nvfp4_gemm` (CuTe DSL,
  `kda_kernels/qwen3x_nvfp4_gemm_sm120.py`): NVFP4 linears at the shapes
  the kernel supports, compiled at run time when the layer is built, with
  the kernel source's choices (scale-factor tiles, direct scheduler when
  N < K, the M = 1 epilogue, the cache policy). `fp4_gemm_policy.json`
  lists the shapes, one recipe each;
  `qvac_grid_moe_method_selection_differential` checks them against the
  kernel source's supported shapes.

### DGX Spark (GB10), SM121

`sm121/qwen3_5` holds SGLang TVM-FFI modules, FlashInfer runtime recipes and
the Triton call ABIs. The GB10 tuning table records FlashInfer GEMM and
Triton GDN choices from pinned SGLang on `RadixArk/Qwen3.8-27B-NVFP4`. SM120 and
SM121 include the speculative tree and sampling modules, select the Triton
vision backend, and declare the MMA-sync BF16 runtime recipe in package
data. Triton and DeepGEMM compilation stays in the sidecar. Configure with
`-DQVAC_GRID_CUDA_ARCH=121a`; the assembly command is the example above.

## FA3 (SM90)

`qvac_grid_flash_ops_build` builds the separate `sgl_fa3` dispatcher library
(`libsgl_fa3_sm90a.so`) from sgl-flash-attn `4d03021a` with its forward
specializations and compile definitions. No Python entry point is emitted.
`kernels/specs/c10_libraries.json` assigns it as TP-independent
`sgl_fa3_fwd`, including `get_scheduler_metadata`, to the SM90 `qwen3_5`,
`qwen4_exp` (DFLASH draft attention) and `glm5_next` packages; the
`deepseek_v41_tp8` template lists it too. Use
`assemble_package.py --only sgl_fa3_fwd` to add the validated artifact to an
existing package; it records the binary hash and source and toolchain
provenance. Listing FA3 in a package does not change what
`--attention-backend auto` resolves to.

The QSA valid-column packing correction
(`patches/sglang/0003-qsa-compact-valid-columns.patch`) and the GDN tuple
verify (`patches/sglang/0005-gdn-lossless-tuple-verify.patch`) apply to the
kernel sources the build and the sidecar use, and the module specs record
their digests. A build tree extracted with another patch set must have its
SGLang dependency re-extracted (`qvac_grid_apply_patches` fails on a
mismatched marker); never modify a read-only reference checkout.

## Architecture of auxiliary PyTorch extensions

Set `--build-arg QVAC_GRID_TORCH_CUDA_ARCH_LIST=<target>` when building the
container, and set the same `TORCH_CUDA_ARCH_LIST` in any reference runtime
derived from another image (for example `12.0a` for the RTX 5090 package).
`FLASHINFER_CUDA_ARCH_LIST` controls FlashInfer generators but does not
control Torch `load_inline` extensions such as FlashInfer's global timer. A
mismatched timer can report invalid times or surface a delayed CUDA error
during the next tensor initialization. Use a fresh `TORCH_EXTENSIONS_DIR`
after changing the target; verify the timer cubin with
`cuobjdump --list-elf` and require positive, finite tactic timings before
accepting autotuning. Do not remove candidates or disable autotuning to
work around an architecture mismatch.

## Forward observation timer

Diagnostic forward traces use the unchanged FlashInfer globaltimer device
function (the `flashinfer_globaltimer` recipe) through the compile sidecar.
No diagnostic cubin is packaged.

## Per-GPU autotune tables

Packages target an SM architecture, but FlashInfer tactics also depend on
the GPU model and libraries. `tuning.json` may contain `tables`, each
holding `_metadata`, `_source`, `flashinfer`, `flashinfer_trtllm_moe` and
`triton`. Device-independent geometry and provenance stay outside
`tables`; so do `triton` rows that hold for every GPU of the target, which
apply together with the selected table's rows (a key both list must have
the same config). A single table at the root is also supported. An
unstamped table that holds only Triton launch parameters needs no CUDA
environment probe.

`AutotuneTable` selects exactly one table that matches every local GPU. It
compares the GPU name, the LibTorch CUDA runtime version, the loaded
cuBLASLt version and the build's pinned FlashInfer release; a saved `"*"`
matches anything, and a field the stamp does not record is not compared
(except the GPU name). An ambiguous table, FlashInfer tactics without a
stamp, and mixed GPU models across local ranks fail before replay, with a
message that lists the devices and the rejected tables. So does a missing
table, unless the file has root `triton` rows: then the GPU keeps those, and
the first FlashInfer tactic lookup fails with that message instead, so a
path that replays no FlashInfer tactic (the BF16 path of `sm90/qwen3_5`)
runs on every GPU of the target.

A `flashinfer_trtllm_moe` row applies to one operation, expert shape, output
width, row bucket and pair of activation and weight formats; the row's
`extras` record the formats. One operation serves NVFP4 and MXFP4 experts,
whose config indices are not interchangeable, so a package that serves
checkpoints of both formats needs rows recorded with each. A layer without a
row for its formats uses the kernel's default config.

Record the tuning cache from an SGLang reference run on the target GPU, at
the build's commit and with the build's toolchain, then normalize the cache
and import it into a package. FlashInfer stamps `cublas_version` from the
unversioned `libcublas.so` the dynamic linker finds, not from the library
LibTorch loaded. The lock's cuBLAS wheel ships only `libcublas.so.13`, so on
a host with a system CUDA toolkit the stamp names the host's cuBLAS and the
server rejects the table. Put links named `libcublas.so` and
`libcublasLt.so` to the wheel's libraries first on `LD_LIBRARY_PATH`, and
check that the stamp matches the lock's `nvidia-cublas`:

```bash
python3 tools/upstream_reference/normalize_autotune.py \
  --flashinfer "$CACHE" --output normalized.json
python3 tools/aot/clone_autotune_package.py --package "$PACKAGE" \
  --flashinfer "$CACHE" --triton "$TRITON_CACHE" --output "$NEW_PACKAGE"
```

SGLang keeps a separate cache per TP size and per worker (the draft worker's
directory key adds its quantization) and one file per rank. For a package
that serves several TP sizes or a speculative draft, merge the post-startup
files of all reference runs into one cache first:

```bash
python3 tools/upstream_reference/merge_flashinfer_caches.py \
  --flashinfer "$TP1_TARGET" "$TP1_DRAFT" "$TP2_TARGET_RANK0" ... \
  --output "$CACHE"
```

The inputs must carry the same `_metadata` stamp, and an entry present in
several inputs must select the same runner and tactic; otherwise the merge
fails and names the key. Separately tuned runs of one model (other layouts,
or a run that tunes shapes the reference servers do not reach) can time a
shape again and pick another winner. `--first-wins` merges such runs in the
given order: a shape keeps the first input's winner, compared without the
winning runner, and `--conflicts FILE` lists the dropped winners. The SM103
tables were merged this way, with `--compact` (one-line output), in the order
of their `provenance.flashinfer_autotune.sources`, which reproduces the cache
SHA-256 each table records. The merged file is an ordinary FlashInfer cache:
import it as above, and seed it into a reference server's cache directories
to record references that bind to its SHA-256.

Normalization keeps the complete FlashInfer `_metadata` and records the
input cache SHA-256 in `_source.flashinfer_cache_sha256`, also with `--moe`.
Import rejects another FlashInfer release, keeps the selected runners and
all device-local MoE operation keys, and updates the manifest hash and
size. It never borrows another GPU's MoE plan indices. A cache without an
MoE operation the package selects is rejected;
`--allow-missing-moe-tactics` imports it anyway, and that operation runs
its default tactic. Omit `--output` for
an in-place update. `--legacy-gpu NAME` identifies the GPU of a table that
does not record one; it cannot supply missing library provenance. Without
it, an unstamped table that holds only Triton launch parameters becomes the
root `triton` rows, shared by every GPU, and an observed Triton result that
contradicts one is rejected. `--runner OP=RUNNER` selects the runner of an
operation the package has no FlashInfer rows for yet.

A checkpoint with other expert formats is tuned in its own reference run.
`--add-moe-formats` imports that run's cache: it keeps the GPU's table and
adds only the cache's TRT-LLM MoE rows the table has no row for (operation,
expert shape, activation and weight formats, output width and bucket), and
appends the cache's SHA-256 and the formats of those rows to
`_source.added_moe`. The same call extends a format the table already holds
with further buckets or another layout's shapes. The cache must carry the
table's GPU, CUDA, cuBLAS and FlashInfer versions. The rows the table holds
do not change, also when the cache tuned one of them again, so neither do
the references bound to `_source.flashinfer_cache_sha256`. Every MoE row
records the runner's formats in `extras`; the server rejects a table with a
row that has none.

When importing a shared tuning cache, the existing package's `op`/`runner`
records select the backend. A cache can hold several runners for the same
matrix dimensions, including tuple-valued CuTe tactics alongside scalar
CUTLASS tactics. The importer keeps the selected runners (one operation
may select several, such as the CuTe DSL MXFP8 GEMM and its warp split-K
variant, which upstream tunes against each other), records unused
cache runners in provenance and leaves the input cache unchanged. It rejects
absent runners, ambiguous keys and tactic representations the package ABI
does not support. This does not filter the tuning candidates.

Record references with `probe_upstream.py --autotune-cache "$CACHE"`.
Stamped greedy references live under `<target>/<GPU>/probe-greedy.json`,
with spaces in GPU names replaced by underscores. Explicit probe file paths
also work; a missing per-GPU reference skips the smoke test. Tables and
references recorded at another commit or with another toolchain do not
validate a package.

Check the stamp's `cublas_version` before importing. FlashInfer reads it by
opening the unversioned `libcublas.so`, which on a host with another CUDA
toolkit in the `ldconfig` cache is that toolkit's library, not the one
LibTorch loads; the server then rejects the table. Record with a directory
of unversioned links to the venv's `nvidia/cu13/lib/libcublas{,Lt}.so.13`
first on `LD_LIBRARY_PATH`. Retuning on the same GPU can change winners
between near-equal tactics, so record the greedy reference from the imported
cache. Speculative warmup can add larger target buckets and draft LM-head
rows to the process-wide tuner: freeze and import the complete cache before
recording ordinary and speculative references. The reference server can also
add a `_generation` marker when it first loads a merged cache. Record and
import the actual post-startup file, compare all normalized choices with the
seed, and bind the reference to that file's SHA-256.

The SM103 ModelOpt CuTe path replays `CuteDSLFp4GemmRunner` tuple winners
from `tuning.json`, using the shared hybrid M buckets and the actual N and
K. The sidecar restores JSON lists to nested tuples and asks the
FlashInfer runner to validate and select the kernel. Its resolved kernel
cache identity includes the selected tactic; a missing bucket uses the
runner's untuned default. No tuning runs in the serving process.

DeepSeek V4's `fused_moe_mxfp4` recipe compiles the pinned FlashInfer
CUTLASS W4A16 module in the compile sidecar; no binary ships in the
package. `mxfp4_tuning.json` records both GEMM tactics with the full shape
and options key, source-cache hash and environment provenance; regenerate
it with `normalize_autotune.py --moe` from a reference tuning capture.
Missing signatures keep the untuned default. Dimension alignment is 128
for hidden and TP-local intermediate sizes; no padding is added.

### Inductor operations

`specs/inductor_kernels.json` pins shape-only compiled tensor operations
(`speculative_retained_mass`) by source SHA-256. The sidecar records the
original dynamic Inductor kernels, CUDA arguments and storage aliases
(`tools/aot/inductor_kernels.py`) and keeps binaries and provenance in its
external cache. `PackageKernels` verifies the cubins and launches them on
the caller's stream; shapes must be warmed before graph capture. Replayed
shape history keeps the compiler's first-shape reduction choices. No
generated code or binaries are packaged.

The Inductor recording drivers `regenerate_scaling_penalties_inductor.py`
and `regenerate_hc_mix_inductor.py` accept `--upstream-source <tree>`. They
compile the selected source's function body and write `reference.json`
under a fresh `TORCHINDUCTOR_CACHE_DIR`, with the source SHA-256, shapes and
device and library identity.

### Staging reference data

`tools/aot/stage_reference_data.py` attaches hashed Triton tuning
recordings (each recording directory's `triton_tuning.json` and its
receipt) to a separate preparation package (`--package`, `--output`,
`--revision`, repeatable `--recording`). It verifies the input and output
manifests, copies files independently of mutable build outputs, and stamps
only the new attachment. Attachments do not select runtime specializations
or tuning winners.

`tools/aot/prepare_v41_engram_metadata.py` takes `--upstream`,
`--checkpoint` and `--output`, plus an explicit `--upstream-revision`
(default: the build's SGLang commit), an optional `--upstream-tree-manifest`
for verified archives and `--identity-output` for the source receipt. The
generated metadata binds the selected revision and the checkpoint hashes.

DSpark's cost policy measures speculative round costs from its captured
rounds at startup; no static cost table is packaged.

## FlashInfer runtime compilation

FlashInfer binaries are not built by CMake or packaged.
`assemble_package.py` emits `flashinfer_modules` recipe records. Recipe
hashes include the package membership list, so deploy the recipe spec and
all affected package manifests together: adding a consumer regenerates the
records for every target and existing consumer, which
`qvac_grid_flashinfer_runtime_policy` checks. Deploy a server binary
together with the packages it was built with. The serving process requests
a module from its compile sidecar on first use, typically during model
loading or warmup. Compilation and module loading must finish before graph
capture; a later unseen operation can compile outside capture. Sidecars that
share a cache directory, such as the ranks of one server, build each entry
once: the entry's `.lock` file beside it serializes its lookup and build.

The sidecar flags apply to every sidecar family:

| Flag | Meaning |
|---|---|
| `--triton-compile-python` | Python interpreter of the compile environment |
| `--triton-compile-cache-dir` | Compile cache; keep it outside the repository and the artifact tree, on a persistent volume |
| `--triton-compile-sglang-source` | SGLang source tree the kernels are extracted from |

Install the sidecar scripts and `kernels/specs/` together; `cmake
--install` does this (`<prefix>/share/qvac-grid/tools/aot/` and
`<prefix>/share/qvac-grid/kernels/specs`). For an installed layout, point
`QVAC_GRID_TRITON_COMPILE_SCRIPT` at
`<prefix>/share/qvac-grid/tools/aot/triton_compile_sidecar.py`.

The sidecar environment needs the pinned FlashInfer Python release
(`flashinfer_python`), PyTorch, apache-tvm-ffi, nvidia-cutlass-dsl, Ninja,
the CUDA toolkit with nvcc and ptxas, a compatible C++ compiler, and
binutils (`nm`). `docker/requirements-build.lock` and
`docker/build.Dockerfile` give the complete pinned environment. The wheel
supplies FlashInfer's CUDA sources and vendored headers.
`QVAC_GRID_FLASHINFER_ROOT` is a build input because SGLang AOT modules use
the CUTLASS headers bundled in that wheel; it enables no FlashInfer binary
build target. sgl-kernel stays AOT with its vendored dependencies. CUDA
source compilation usually needs no GPU; CuTe compilation and autotuning
can. The running server requires a GPU and runs with
`CUDA_DISABLE_PTX_JIT=1`.

The cache stores `flashinfer/<key>/module.so` (or `module.cubin`) and
`module.json`, recording source hashes, compiler path, hash and version,
dependency versions, build command and Ninja file, exported symbols, binary
hash and cold build duration. The key includes the architecture and
recipe; changing a source (generator templates included) or the toolchain
creates a new entry. A cache volume can be remounted at another path: the
loader resolves the binary under the current cache root and verifies its
hash rather than using an absolute path stored by another container. Rank
count and topology enter recipes only when the kernel specializes on them;
collective workspace sizing and eligibility are runtime decisions. File
locks serialize concurrent builds, and publication is atomic. A corrupt
cache entry is an error with a removal instruction, never a silent
fallback.

Compilation and autotuning are separate: compilation creates runnable
machine code; autotuning runs candidate kernels on the GPU to select a
winner. Recipes keep FlashInfer's candidate set and selection behavior.
Report cold compilation separately from steady-state performance.

## Related

- [`README.md`](README.md): source archives, patches, first-party kernel
  sources, bumping a source.
- [`specs/README.md`](specs/README.md): what each spec drives, recording
  Triton settings, CuTe DSL recipes, values fixed by the build target.
- [`LICENSE_INVENTORY.md`](LICENSE_INVENTORY.md) and
  [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md): licenses of every
  packaged binary.

An SM90 V4.1 package can share Engram metadata across checkpoint configurations.
Generate the metadata independently for each checkpoint with
`tools/aot/prepare_v41_engram_metadata.py`. Compare the complete JSON objects
after removing only `input_sha256["config.json"]`. For identical objects, add
the additional configuration digest to `engram_config_bindings.json` and bind
that file to the primary metadata digest. Register the bindings as a hashed
package data file. Tokenizer and special-token hashes are checked on each launch.
