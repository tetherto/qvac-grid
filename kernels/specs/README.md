# Kernel specifications

Each file lists the specializations the packages ship and what the build
needs to reproduce them, or, for the kernels compiled at run time (Triton,
TileLang, CuTe DSL, DeepGEMM, Humming), their recipes and pinned releases.
The `artifacts` CMake target builds from these files; `qvac_grid_packages`
packages the outputs a package template
(`../packages/<target>/<package>/manifest.json`) lists into
`<build>/artifacts/<target>/`. A template record must name a file built
from these specs, and a template must list every spec entry of its package
and target (`qvac_grid_package_templates` checks both, for every target). `cmake --install` also
copies the JSON files to `<prefix>/share/qvac-grid/kernels/specs`, where an
installed compile sidecar reads them.

| File | Built by | Inputs |
|---|---|---|
| `tvm_ffi_modules.json` | `cmake/QvacGridTvmFfiModules.cmake` | the SGLang source's `python/sglang/kernels/jit`, apache-tvm-ffi; an entry with `"source_root": "qvac_grid:<dir>"` compiles first-party sources from `<dir>` of this repository against the same headers, with the SGLang `jit/csrc` on the include path |
| `c10_libraries.json` | `tools/aot/assemble_package.py` (records only; the libraries are the `common_ops` and FA3 build outputs) | sgl-kernel `common_ops`, `sgl_fa3` |
| `python_kernel_modules.json` | `tools/aot/extract_python_kernels.py`, run by the compile sidecar | SGLang Python kernels → generated `qvac_grid_triton_kernels` |
| `cute_dsl_kernels.json` | nothing (pinned releases per recipe; the sidecar runs `tools/aot/cute_dsl_kernels.py compile-one` at run time) | flashinfer, flash-attn-4, nvidia-cutlass-dsl |
| `flashinfer_jit_modules.json` | `tools/aot/flashinfer_runtime.py` (sidecar only) | flashinfer (its own JitSpec generators) |
| `flashinfer_globaltimer.json` | `tools/aot/flashinfer_runtime.py` (sidecar only; part of the `flashinfer_globaltimer` recipe's identity) | flashinfer's unmodified `_get_globaltimer_timestamp` device function (`flashinfer/utils.py` `_GLOBALTIMER_KERNEL_CU`), without its Python/Torch host binding |
| `compiler_releases.json` | nothing (read by the compile sidecar, which refuses any other installed release) | the releases of the run-time compilers that need no recipe spec: sgl-deep-gemm (`sgl_deep_gemm_version`; its headers for `tools/aot/deep_gemm_kernels.py compile-one`), Triton (`triton_version`; `tools/aot/triton_kernels.py`) and TileLang (`tilelang_version`; `tools/aot/tilelang_kernels.py compile-one`). The server derives each kernel's parameters from the call and the device |
| `humming_kernels.json` | nothing (the sidecar runs `tools/aot/humming_kernels.py` on the requesting GPU) | the pinned `humming-kernels` release (`humming_kernels_version`), its supported expert layouts, padding and tile overrides |
| `inductor_kernels.json` | nothing (the sidecar runs `tools/aot/inductor_kernels.py`) | source-hashed shape-only Torch Inductor operations |
| `ngram_corpus_sources.json` | `cmake/QvacGridNgramCorpus.cmake` (verified, then compiled into `qvac_grid_ngram_corpus`) | SHA-256 of the SGLang n-gram corpus C++ sources |
| `targets/production.json` | `tools/aot/target_profile.py` | the profile that prepares specs and templates for the build's SGLang commit |

sgl-kernel `common_ops`, FlashMLA and FA3 have a fixed source list in
their CMake files and need no spec. Every source archive is downloaded and
patched at configure time ([`kernels/README.md`](../README.md)).

A FlashInfer recipe's identity digests its whole `flashinfer_jit_modules.json`
entry, including `packages`: adding a package to a recipe changes the
`recipe_sha256` every template records for it. Run
`tools/aot/refresh_flashinfer_recipes.py` after such an edit or merge
(`--check` only reports).

## Revision fields

Most specs record `recipe_source_revision`, the SGLang commit their recipes
follow, and `reference_revision`, the commit their entries were recorded or
checked at. When the two differ the spec is marked `preparation_only`.
Package manifests record their own revision; see
[Revision records](../BUILD.md#revision-records).

`c10_libraries.json` and `flashinfer_globaltimer.json` carry the current
revision; `compiler_releases.json` pins releases only and records none. The
other specs keep the previous revision because some of their entries were
not recorded again: SM10x, SM12x or TP8 entries and values evaluated on DGX
Spark. [SM90 references at the current
revision](../BUILD.md#sm90-references-at-the-current-revision) lists what
was recorded again and why each spec keeps its stamp.

## TVM-FFI modules

An entry of `tvm_ffi_modules.json` names its `id`, `output` file stem,
`targets`, `packages`, CUDA sources (`cuda_files`) and the exported entry
points. `deferred_modules` lists module IDs whose entry point is replaced
at the build's SGLang commit; nothing builds them.

`include_dirs` lists further include directories inside the module's source
root, added after it and before the dependencies, in the listed order (the
DeepSelect top-k modules need `deep_select/vendor` and its Kerutils include
directory). They are part of the module's source digest.

`wrappers` lists `[export, kernel]` pairs that the generated wrapper
exports. A source that exports its own functions (for example
`moe/moe_permute_prepare.cu`) leaves `wrappers` empty and names them in
`source_exports`; the package record lists them as its symbols.

`include_dependencies` names external header sets, appended in sorted
order: `cutlass` adds FlashInfer's CUTLASS copy and DeepGEMM's headers,
`flashinfer` the installed FlashInfer's `data/include`, `data/csrc`,
CUTLASS and spdlog header trees (the speculative sampling module needs
it).

### Math flags per target

Modules may append architecture-dependent flags with
`extra_cuda_cflags_by_target`, keyed by package target. If this map is
present, the selected target must have an entry (an empty list is an
explicit precise policy). The resolved flags feed both nvcc and the
provenance and instantiation digest; no serving-time hardware branch is
introduced. The ordinary BF16 activation module
(`activation_bf16_t_true`) is built with `--use_fast_math` on every CUDA
target, so it needs no per-target map. Rounded activations use the precise
variant, the separate `rounded_activation_bf16_t_true` entry (Marlin MoE in
the DeepSeek and GLM packages).

### Flags derived from the device

A module whose compile flags come from the device rather than the call
(`dpsk_v4_topk_v2_true`: `-DSGL_TOPK_V2_MAX_C{8,16}_OCC{2,1}`, the device's
`cudaOccupancyMaxActiveClusters`) is built for recorded values, per target
through `extra_cuda_cflags_by_target` (SM90 30/7, SM103 33/7). Its package
record carries them as selectors and the runtime checks them on the device
with the `occupancy_cluster_probe` module before loading it. Both targets
use the same shared loader and kernel sources.

### DSA top-k

DSA pooled top-k binds the default top-k v2 module through the shared
loader and occupancy check. Its unaligned-layout path uses
`dsa_kpool_topk_{128,160,192,224,256,512}`, the `SGL_GROUP_TOPK`
instantiations of `dsa/kpool_topk_transform.cuh`. These are
TP-independent; pool expansion and optional tails, page and offset mapping
stay inside the kernels. Query quantization uses
`quantization.act_quant_triton._act_quant_kernel` through the sidecar.
Unaligned group top-k 2048 uses the sgl-kernel `fast_topk` operator, ATen
group expansion and an extracted Triton tail append; that layout rejects
`page_table_row_index`. Short paged extend uses `fast_topk_transform_fused`
from the same verified `common_ops` library after compression, without
projecting queries or computing logits. Both C10 entry points are declared
in `c10_libraries.json`.

DSA query rotation uses the `hadamard_{bf16,fp16,fp32}` TVM-FFI modules,
built unchanged from the Hadamard JIT header. DSA key LayerNorm uses the
`flashinfer_layernorm` CuTe DSL recipe: input and affine dtypes, hidden
size and the PDL choice specialize the compiled kernel; rows, strides and
epsilon stay runtime inputs. The installed FlashInfer sources are hashed
into the cache key, and its libraries stay in the external sidecar cache.

## Triton specializations

A Triton cubin is determined by the kernel source plus Triton's
specialization: argument types, constexpr values, divisibility attributes
and compile options. No package ships Triton cubins: on the first launch of
a specialization the server sends the kernel's name and Triton's key to the
compile sidecar, which rebuilds Triton's serialized specialization from
them (`triton_kernels.specialization_from_key`) and compiles it with
`triton.compile(ASTSource(...), target=GPUTarget(...))`, without a GPU (see
[Runtime-compile packages](#runtime-compile-packages)). The Triton release
is pinned in `compiler_releases.json` (`triton_version`); the sidecar
compiles from the downloaded source tree and never imports it.

### Runtime-compile packages

No package ships Triton cubins, CuTe DSL modules or TileLang modules: the
server compiles Triton kernels on first use from the live launch's key,
and CuTe DSL and TileLang modules when a layer is built, from parameters
derived from the config and the device
([`ARCHITECTURE.md`](../../docs/ARCHITECTURE.md#python-dsl-kernels-compiled-at-run-time)).
`tools/aot/assemble_package.py` writes no Triton, CuTe DSL or TileLang
records and sets `triton_runtime_compile` in every manifest.

`cute_dsl_kernels.json` entries stay as references to the recipes and the
pinned releases. A Triton kernel is named
by its qualified module path in the downloaded source tree (the sidecar
qualifies a bare name from `python_kernel_modules.json`); when a kernel
moves to another module there, `python_kernel_modules.json` and the launch
sites move with it. The extracted GDN `gdn_prefill_qkv_prepare_kernel`
materializes strided Q/K/V at FlashInfer dispatch; its runtime key derives
from the actual strides, heads and dimensions.

The server launches the sidecar's cubins itself (`TritonCubin`,
`src/kernels/triton_cubin.cpp`) with the parameter list Triton's CUDA
launcher builds (`triton/backends/nvidia/driver.c`): the kernel's
non-constexpr arguments, then two pointers Triton appends to every kernel
for global and profile scratch memory, which `TritonCubin` passes as null,
with the PDL launch attribute when `launch_pdl` is set. The sidecar
therefore rejects, with the kernel's name, any compiled kernel whose
metadata asks for more (`triton_kernels.check_native_launch`): global or
profile scratch memory (`global_scratch_size`, `profile_scratch_size`),
multi-CTA clusters (`num_ctas` above 1), cooperative launch
(`launch_cooperative_grid`), or host tensor-descriptor arguments, which
Triton's launcher expands into several parameters.

## Values fixed by the build target

- TileLang mHC kernels are compiled for the checkpoint's parameters:
  hidden size, `hc_mult`, `rms_norm_eps`, `hc_eps`, `hc_sinkhorn_iters`,
  and the post-mix multiplier constant 2.0 (`DeepseekAotOps`,
  `deepseek_aot_ops.cpp`).
- `python_kernel_modules.json` pins import-time choices in `overrides`,
  for example `exp = tl.exp` (`FLA_USE_FAST_OPS` unset),
  `is_arch_support_pdl() == True` (SM90), and the real `tilelang` modules
  in place of SGLang's lazy proxy. Launches from C++ pass PDL options and
  constexprs per device instead (compute capability major at least 9).

## Coupled runtime changes

A cubin and the runtime that launches it must agree on the argument list,
because Triton appends its scratch pointers after the last argument.

- SGLang's `_compact_kv` (Qwen QSA decode) takes a runtime argument
  `pad_cols` and the constexprs `ZERO_FILL` and `BLOCK_INDICES`. It is
  compiled with `ZERO_FILL=False` (which ignores `pad_cols`), and
  `src/models/qwen4_exp/qwen_qsa_attention_decode.cpp` passes `pad_cols`
  (= top-k) after `out_v` and `BLOCK_INDICES = next_power_of_2(topk)`. The
  QSA valid-column packing correction
  (`patches/sglang/0003-qsa-compact-valid-columns.patch`) applies to the
  kernel QVAC Grid compiles and to the reference it is compared with:
  valid columns are packed across padding holes, and `BLOCK_INDICES` sizes
  the scan. The module spec records the patch SHA-256
  (`upstream_patch_sha256`), so a generated kernel package cannot reuse the
  unpatched kernel.
  `qvac_grid_qsa_compact_cubin_smoke` replays contiguous and padded-tail
  selections into distinct sentinels.
- The GDN `fused_sigmoid_gating_delta_rule_update_kernel` takes three
  trailing pointer arguments (`u_states_buffer`, `k_states_buffer`,
  `g_states_buffer`) and the constexpr `CACHE_U_TUPLES` after
  `ROUND_STATE_TO_BF16`, from
  `patches/sglang/0005-gdn-lossless-tuple-verify.patch`. Every launch passes all four: the GDN dispatcher passes
  the per-layer tuple buffers in [tuple verify](../../docs/ARCHITECTURE.md#tuple-verify)
  and `None` otherwise, and the KDA dispatcher passes `None` and `False`.
  The call ABI is `tuple_ring_v1` in `targets/production.json` and in each
  package's `triton_call_abis.json`; the dispatchers refuse a package with
  another ABI. The patch also adds `_recon_kernel`, listed as its own module
  in `python_kernel_modules.json`; both entries record the patch SHA-256.
  `qvac_grid_gdn_tuple_verify_replay` checks the verify outputs and every
  replayed step bit for bit against the snapshot path.
- These kernels take arguments that only some configurations use, and their
  C++ launch sites pass these values for the served configurations:
  `_causal_conv1d_fwd_kernel` (`block_table` None, `USE_BLOCK_TABLE` off),
  `_layer_norm_fwd_1pass_kernel` and `_fused_sigmoid_mul_kernel` (no FP8
  `Q`/`S` output), the GDN `fused_sigmoid_gating_delta_rule_update_kernel`
  (BV and warps from `_select_recurrent_launch_config`,
  `select_recurrent_launch_config` in `gated_delta_net.h`),
  `_fused_mamba_state_scatter_with_mask_kernel` (`src_indices_raw` = row i),
  `_fused_qk_rmsnorm_rope_gate_kernel` (`WEIGHT_SHIFT` 1.0),
  `_fused_gate_sigmoid_mul_add_kernel` (`GATE_ONLY` off),
  `_router_triton_kernel` (no token bias, padding bound or packed ids),
  `fused_moe_kernel` (one A output slice), `_moe_align_small_numel_kernel`
  (one-word count), `get_num_kv_splits_triton` and the decode stage-1
  kernels (`uneven_batch`, `ROTATE_BATCH` off), `_sparse_gqa_chunk_prefill`
  (`SLOT_INDICES` off), `_dequantize_k_cache_paged_kernel` (four tokens per
  program), `_causal_swa_page_indices_kernel` (no SWA replay floor),
  `speculative_sampling_classic_kernel` (no block verification) and
  `_combine_topk_swa_indices_kernel` (per-row `query_pos`, `BLOCK_T` 2).
- `_qsa_graph_row_metadata_kernel` builds the DECODE and TARGET_VERIFY row
  layout itself; `_qsa_graph_layout_kernel` runs only for draft extend.

## CuTe DSL recipes

Every CuTe DSL artifact has a recipe in `tools/aot/cute_dsl_kernels.py`.
The main ones:

| Artifact | Recipe | Needs a GPU |
|---|---|---|
| `libcute_dsl_runtime.so` | link-time input only: taken from the installed `nvidia-cutlass-dsl` release (SHA-256 checked against the pinned release) and kept per pinned build under the cache's `cute_dsl/runtime-<sha256 prefix>/`; never packaged. The server loads that copy, or the one `QVAC_GRID_CUTE_DSL_RUNTIME` names (optional) | no |
| `flashinfer_rmsnorm` (DeepSeek) | FlashInfer RMSNorm for (dtype, H, weight bias, PDL, SM, contiguity), `cute.compile` + `export_to_c`; one module per input contiguity, picked per call; FlashInfer sizes its cluster from the current GPU | at run time |
| `qsa_fa4_decode` (Qwen4Exp) | `fa4_varlen_decode`: two FA4 varlen launches compile it, one at most `BIN_BATCH_SEARCH_THRESH` rows (exported as `func`) and one above it, which also compiles FA4's tile cumsum (`func_tile_cumsum`, `tile_cumsum`); the caller picks the variant per batch as FA4 does. The launches check FA4's tile height and PackGQA choice against the `tile_m`/`pack_gqa` parameters the caller sizes the kernel's per-CTA tensormap workspace with, and `max_batch_without_tile_cumsum` against `BIN_BATCH_SEARCH_THRESH` | at run time |
| `flashinfer_gemma_{rmsnorm,fused_add_rmsnorm}` (Qwen3.5, SM120 and SM121) | `flashinfer_norm`: FlashInfer's CuTe DSL norm for (dtype, H, weight bias, PDL, SM, contiguous) | at run time |
| `kda_qwen3x_nvfp4_gemm` (Qwen3.5, SM 12.0) | `kda_qwen3x_nvfp4_gemm`: SGLang's `_compile_decode_kernel` for one call shape | at run time (SM 12.0) |
| `flashinfer_gdn_cp` (Qwen4Exp) | one FlashInfer SM90 CP run (`cp_delta_rule_dsl_sm90`, initial and final state, two 512-token chunks) compiles its four kernels, and a second run with state checkpoints its checkpointing prefill variant; they are exported as `gdn_cp_{t_precompute,mn_precompute,fixup,prefill,prefill_checkpoints}` and linked into one library, built for the rank's head layout | at run time (SM90) |
| `flashinfer_gdn_prefill` (Qwen4Exp) | one FlashInfer SM90 non-CP run (`delta_rule_prefill_dsl_sm90`, alpha, beta and an initial state) without and one with state checkpoints compile its two kernel variants (FlashInfer compiles them with the TVM-FFI host ABI itself), exported as `gdn_prefill` and `gdn_prefill_checkpoints`, built for the rank's head layout | at run time (SM90) |
| `sglang_bf16_gemm`, `flashinfer_mm_fp4` (SM10x) | per-call identities from the sidecar's resolver child; see [GLM SM103 package](../BUILD.md#glm-sm103-package) | at run time |
| `sglang_kda_mtp_verify`, `flashinfer_kda_prefill`, `flashinfer_nvfp4_quantize` (SM10x) | SGLang's KDA verify, FlashInfer's KDA prefill and NVFP4 quantization | at run time |
| `vision_fa4_varlen` (GLM, SM100/SM103) | `sglang_fa4_varlen`: the FA4 copy vendored in the SGLang source, keyed like FA4's SM10x compile cache (dtype, heads, head dims, `q_stage`), source-tree hashes, external cache only; the shared vision selector binds it on SM10x | at run time |
| `flashinfer_layernorm` (GLM DSA key LayerNorm) | FlashInfer's CuTe DSL LayerNorm (see [DSA top-k](#dsa-top-k)) | no |

The sidecar runs every recipe in a child process on the requesting GPU
(`CUDA_VISIBLE_DEVICES` set to that device alone).

## Targets and tensor parallelism

An entry's `targets` lists the package targets that build it; output file
names use `{arch_tag}`. The `trtllm_comm` and `flashinfer_globaltimer`
recipes, and `cuda_architectures`, also name targets without a package
(`sm100`).

An entry ships in each of its `packages` on each of its `targets`.
`package_targets` narrows the targets of the packages it names.

`tp_independent: true` says the compiled ABI does not contain a TP count;
shape-specific operation records stay shape-specific. Qwen3.5 checkpoint
sharding is runtime data. Tuned GDN keys include the rank-local value and
key head counts and dimensions. Triton full-attention definitions are
extracted from the SGLang source and compiled at run time through the
sidecar; package tuning data supplies their launch geometry.

FlashInfer entries are runtime recipes, not artifact outputs. Manifests
carry `flashinfer_modules`; its SHA-256 binds each entry to its pinned
version and target architecture. Executable FlashInfer outputs belong only
in the external sidecar cache. See
[runtime compilation](../BUILD.md#flashinfer-runtime-compilation).
