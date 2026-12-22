# Kernel build inputs

Third-party kernel sources are not kept in this repository. The build
downloads them at configure time from pinned archives
(`cmake/QvacGridDependencies.cmake`) and
applies the patches in `patches/<project>/` that the Python-free build
needs. This directory holds what describes the packages, plus the few
first-party kernels (`csrc/`, `build/python_kernels/`). For how the build
works end to end, see [`BUILD.md`](BUILD.md).

- `packages/<target>/<package>/`: the package templates. Each holds the
  package's `manifest.json` (every kernel file with its ABI and selection
  metadata and the SHA-256 of the validated build) and the data files
  recorded on the target GPU (for example `tuning.json` and
  `serving.json`). The build writes the packages, binaries included, to
  `<build>/artifacts/<target>/`; no kernel binary is committed. A kernel
  file that several packages of the target list is written once, to
  `<build>/artifacts/<target>/_shared/<sha256>/<file>`, and those packages'
  records say `"shared": true`. The server reads and verifies such a file
  there, against the same size and SHA-256
  ([`tools/aot/package_layout.py`](../tools/aot/package_layout.py)). Ship
  `_shared/` along with the package directories.
- `specs/`: the specializations each package ships (which kernel, which
  template or constexpr arguments, which exported entry points), the
  Triton/TileLang kernels to extract, and the references and recipes of the
  kernels compiled at run time. See [`specs/README.md`](specs/README.md).
- `csrc/qvac_grid/`: first-party CUDA kernels, built as tvm-ffi modules
  against the SGLang JIT kernel headers (`specs/tvm_ffi_modules.json`
  entries with `"source_root": "qvac_grid:kernels/csrc/qvac_grid"`). A
  first-party source may include the SGLang JIT kernel (`jit/csrc`) it
  builds on, and each has a bitwise test in `tests/` against the kernels it
  replaces. The sources are
  `elementwise/hc_combine_norm.cuh` (Qwen4Exp, SM90; its row-wide entry
  for batches above 512 rows with `--enable-fused-hc-combine-gate` also
  stores the next combine's gate sums),
  `gemm/per_token_group_quant_ue8m0_mn_major.cuh` (DeepSeek V4 and V4.1,
  SM90), `distributed/dp_reduce_scatter.cuh` and
  `distributed/dp_ring_reduce_scatter.cuh` (DeepSeek V4.1, SM90),
  `moe/route_permute_prepare.cuh` (grouped MoE dispatch of DeepSeek V4.1
  and of Humming experts with up to 256 local experts, with an entry that
  also gathers the local expert IDs and scales the route weights, SM90) and
  `gemm/bf16_sequential_k_gemm.cuh` (Qwen3.5 small-M BF16 linears, SM120,
  selected per shape by the tuning table's `bf16_gemm_modules` rows).
- `build/`: the CMake projects for `common_ops`, FA3 (`flash_ops`) and
  FlashMLA, and the first-party Python kernels (`build/python_kernels/`).
  Among them, `qsa_sparse_decode.py` (Qwen4Exp, `--enable-split-k-qsa-decode`)
  replaces the compacting gather, FlashAttention-4 and the gate multiply of
  QSA decode; its test compares with that path within BF16 rounding and
  checks that repeated runs are bit-identical. `hyperconnection_up_mix.py`
  (Qwen4Exp, `--enable-fused-hc-up-mix`) replaces the hyperconnection mix's
  up-projection GEMM and mean kernel above 16 rows; its test checks that the
  mixed rows are bit-identical to theirs.
- `THIRD_PARTY_NOTICES.md` and `licenses/`: the projects the shipped kernel
  binaries are built from, and their licenses.

## Selecting an alternative kernel

The kernel a package already uses stays the default. Measure a promising
first-party or compatibly licensed alternative end to end on the target
workload. Adoption requires a recorded gain, a bit-identical CTest on
captured operands or an explicitly approved numerics change, and documented
source and license notices. Keep the existing implementation selectable by
flag, and give the evidence and the decision in the pull request. The AOT
and compile-sidecar boundaries apply to both implementations.

## Source archives

| Archive | Pin | Built into |
|---|---|---|
| [SGLang](https://github.com/sgl-project/sglang) | the commit in `QVAC_GRID_DEP_SGLANG_COMMIT` | `common_ops` (`python/sglang/kernels/aot`), every tvm-ffi module (`python/sglang/kernels/jit`), the FlashMLA registration (`python/sglang/kernels/aot/csrc/flashmla_extension.cc`), and the Triton/TileLang kernel package |
| [FlashInfer](https://github.com/flashinfer-ai/flashinfer) | commit `bc29697b` | `common_ops` (`csrc/norm.cu`, `csrc/renorm.cu`, headers) |
| [sgl-project/FlashMLA](https://github.com/sgl-project/FlashMLA) | tag `v1.0.5`, commit `85b5264b` | `libqvac_grid_flashmla_sm90_aot.so` |
| [CUTLASS](https://github.com/NVIDIA/cutlass) | commit `2c85f497` (FlashMLA's submodule) | the same library |
| [CUTLASS](https://github.com/NVIDIA/cutlass) | release `v4.2.0` | `common_ops` |
| [sgl-flash-attn](https://github.com/sgl-project/sgl-flash-attn) | commit `4d03021a` | FA3 forward and scheduler kernels (`libsgl_fa3_sm90a.so`) |

SGLang, FlashInfer and FlashMLA's CUTLASS are fixed by commit, because no
release of those projects contains the code the build needs. The FlashInfer
commit is the one the SGLang kernel sources build against, and the CUTLASS
commit is FlashMLA's submodule. FlashMLA is the `v1.0.5` tag, the source of
the `sgl-flash-mla==1.0.5` package (its `csrc_legacy/` sources). For
`common_ops` the build uses CUTLASS `v4.2.0`: the trees it uses are
identical to those of commit `57e3cfb4`, the one the SGLang kernel sources
reference.

Released Python packages (`flashinfer_python`, `sgl-deep-gemm`,
`apache-tvm-ffi`, `triton`, `tilelang`, `nvidia-cutlass-dsl`,
`flash-attn-4`, `humming-kernels`) are pinned in
`docker/requirements-build.txt`. The run-time compile sidecar uses the same
environment (`sgl-deep-gemm` supplies the headers DeepGEMM kernels compile
against).

## Patches

Patches apply in order with `patch -p1 --fuzz=0` right after download; a
patch that no longer applies fails the configure step, so a version bump
surfaces every conflict. `cmake/QvacGridDependencies.cmake` names the patch
list for SGLang and FA3; other projects apply every patch in their
directory. The kernel source patches are:

- `sglang/0001`: `sgl_kernel_ops.h` drops `<Python.h>` and makes
  `REGISTER_EXTENSION` emit nothing (operators register through
  `TORCH_LIBRARY_FRAGMENT`). Also covers `flashmla_extension.cc`.
- `sglang/0003`: the QSA `_compact_kv` kernel packs valid columns across
  padding holes (see [`specs/README.md`](specs/README.md#coupled-runtime-changes)).
- `sglang/0004`: adds the DeepSeek V4.1 FP8 indexer query and key kernels
  (`_grid_pin_values_index_q`, `_grid_pin_values_index_k`) to
  `dsv4/fp4_indexer.py`.
- `sglang/0005`: GDN tuple verify, newer than the pinned sources: the outputs `u_states_buffer`, `k_states_buffer`,
  `g_states_buffer` and the constexpr `CACHE_U_TUPLES` of
  `fused_sigmoid_gating_delta_rule_update_kernel`, and `_recon_kernel` in
  `hybrid_linear_attn_backend.py` (see
  [`specs/README.md`](specs/README.md#coupled-runtime-changes)).
- `sgl_fa3/0001`: registers the FA3 dispatcher without a Python module
  entry point.
- `flashinfer/0001`: `pytorch_extension_utils.h` drops `<Python.h>` and the
  `FLASHINFER_EXT_MODULE_INIT` Python entry point, which carried the wheel's
  undefined `PyModule_Create2`.

`sglang/0002` (the combined `flash_ops` registration) is not in the
production patch list: FA3 builds as the separate `sgl_fa3` library.

## Triton and TileLang kernels

`tools/aot/extract_python_kernels.py` generates the standalone
`qvac_grid_triton_kernels` package from the downloaded SGLang sources: each
kernel listed in `specs/python_kernel_modules.json` is kept verbatim with the
helpers, constants and imports it references. Values SGLang picks at import
time from the environment or the local GPU are pinned by that spec's
`overrides`. First-party kernels live in `build/python_kernels/`. The build
does not run the tool: the compile sidecar generates the package into its
cache on first start (`python_kernels-<digest>/`, see
[`ARCHITECTURE.md`](../docs/ARCHITECTURE.md#python-dsl-kernels-compiled-at-run-time)).

## Bumping a source

Change the version (or commit) and SHA-256 in
`cmake/QvacGridDependencies.cmake`, reconfigure, fix any patch that no longer
applies, and check each spec still matches the new sources. Then rebuild the
packages and validate their outputs on the target GPU.

`QVAC_GRID_DEP_SGLANG_COMMIT` is the only place the SGLang commit is written.
The server's manifest check takes it from the build, and Python tools and
tests read it with `tools/sglang_commit.py`. What changes with it is
recorded data: `registry/models.json` (`tools/generate_model_registry.py`),
the specs and package templates (`tools/aot/target_profile.py` with
`kernels/specs/targets/production.json`), and the references and package
data files that record the commit they were made from.

## Reproducible builds

The pinned inputs, the steps fixed so two builds of the same commit produce
the same files, and the one limit (builds match only at the same path) are
in [`BUILD.md`](BUILD.md#reproducible-builds).
