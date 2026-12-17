# Third-party notices for the packaged kernels

The default packages contain AOT binaries and runtime recipes as described
below. The optional prebuilt cache bundle exports observed FlashInfer,
DeepGEMM, Triton and TileLang outputs separately, with their source license
texts/notices and per-file SHA-256 inventory (`tools/aot/license_inventory.py
--bundle DIR`). The source-origin descriptions below apply equally to those
outputs. CuTe DSL outputs and `libcute_dsl_runtime.so` are always excluded.
Installable vendor binaries are distribution/version/SHA references, not bundle
payloads. This includes matching FlashInfer JIT-cache/cubin wheel files and
runtime dependencies; audited AOT substitutions use package `installed_files`.


The kernel binaries of the packages a build makes (`<build>/artifacts/`,
from the templates in `kernels/packages/`; none is committed) are compiled from, or
are, the third-party software below. Their sources are downloaded at build
time (see `README.md`); where the Python-free build changes a source, the
change is a patch in `patches/` that says what it changes. License texts are
in `licenses/`. `LICENSE_INVENTORY.md` lists the licenses of every single
`.so` and `.cubin` the templates list; `qvac_grid_refresh_packages`
regenerates it with `tools/aot/license_inventory.py`, and the CTest test
`qvac_grid_license_inventory` fails when it is out of date. The
repository-level `NOTICE` summarizes these projects together with the
libraries the server links.

## Binaries by origin

The package templates under `kernels/packages/` select binaries built from
the projects below. `LICENSE_INVENTORY.md` is the generated source of truth
for the current package names, GPU targets, binary counts and per-file licenses;
the table here describes the source families without duplicating those counts.

| Binaries (packages) | Built from | License | License text |
|---|---|---|---|
| `libsgl_kernel_common_ops_<arch>.so` | SGLang `python/sglang/kernels/aot`, FlashInfer `norm.cu`/`renorm.cu`, CUTLASS templates, LibTorch headers | Apache-2.0, Apache-2.0, BSD-3-Clause, BSD-3-Clause | `sglang.txt`, `sglang-kernel-THIRDPARTYNOTICES.txt`, `flashinfer.txt`, `flashinfer-NOTICE.txt`, `cutlass.txt`, `pytorch.txt` |
| `libsgl_fa3_<arch>.so` (historical P: `libsgl_kernel_flash_ops_<arch>.so`) | sgl-flash-attn `4d03021a` (historical P: sgl-attn `141fa063`), SGLang registration, CUTLASS, LibTorch headers | BSD-3-Clause, Apache-2.0, BSD-3-Clause, BSD-3-Clause | `flash-attention.txt`, `sglang.txt`, `cutlass.txt`, `pytorch.txt` |
| SGLang JIT tvm-ffi modules (including QSA indexer, hyperconnection, KV-cache store, per-token-group quantization, activation and speculative tree) | SGLang `python/sglang/kernels/jit`, Apache TVM FFI headers | Apache-2.0, Apache-2.0 | `sglang.txt`, `apache-tvm-ffi.txt`, `apache-tvm-ffi-NOTICE.txt` |
| CPU NGRAM trie, suffix automaton and asynchronous corpus | SGLang `python/sglang/kernels/jit/csrc/ngram_corpus`, compiled directly without its FFI binding | Apache-2.0 | `sglang.txt` |
| — of which the Marlin modules | IST-DASLab Marlin, modified by Neural Magic and SGLang | Apache-2.0 | `marlin.txt` |
| — of which `dpsk_v4_topk_v2` | also adapted from vLLM and FlashInfer top-k | Apache-2.0 | `vllm.txt`, `flashinfer.txt` |
| — of which `kda_sm120_fp8_skinny_gemm` (SM120 `qwen3_5`) | also CUTLASS | BSD-3-Clause | `cutlass.txt` |
| `libqvac_grid_flashmla_<arch>_aot.so` | sgl-project/FlashMLA (fork of deepseek-ai/FlashMLA), SGLang registration, CUTLASS, LibTorch headers | MIT, Apache-2.0, BSD-3-Clause, BSD-3-Clause | `flashmla.txt`, `sglang.txt`, `cutlass.txt`, `flash-attention.txt`, `pytorch.txt` |

FlashInfer modules, including `trtllm_comm` (TensorRT-LLM all-reduce), are
not in the default packages: each manifest lists them as `flashinfer_modules` recipes, and
the compile sidecar builds them into an external cache from the deployment's
flashinfer_python 0.7.4 (`flashinfer.txt`, `flashinfer-NOTICE.txt`,
`cutlass.txt`, `apache-tvm-ffi.txt`, and `sglang-kernel-THIRDPARTYNOTICES.txt`
for TensorRT-LLM). The build image modifies that installed release with the
patches in `patches/flashinfer-python`, so the TRT-LLM MoE modules compile
from patched sources: `0001` backports FlashInfer 0.7.6's warp-per-token
finalize kernel (`finalizeKernelWarpPerToken`), `0002` adds a warp-per-row
DeepSeek FP8 activation kernel and `0003` backports 0.7.6's persistent one
(`activationDeepSeekKernelPersistent128`), all in
`trtllm_fused_moe_dev_kernel.cu`. `0004` backports 0.7.6's routing
permutation and activation launch waits: `trtllm_fused_moe_dev_kernel.cu`,
the routing sources (`trtllm_fused_moe_routing_common.cu`, `_custom.cuh`,
`_deepseek.cu`, `_llama4.cu`) and the headers `RoutingKernel.cuh` and
`RoutingCustomPolicy.cuh`. All four keep FlashInfer's Apache-2.0 headers.

DeepGEMM kernels are absent from the default packages too: the compile sidecar builds each
instantiation the server needs at run time from the deployment's
sgl-deep-gemm 0.2.8 headers, a fork of deepseek-ai/DeepGEMM that bundles
CUTLASS/CuTe (`sgl-deep-gemm.txt`, `deepgemm.txt`, `cutlass.txt`).

Humming MoE kernels (`--moe-runner-backend humming`) are absent from the
default packages as well: the compile sidecar compiles them at run time with the
deployment's humming-kernels 0.1.18 release (vllm-project/humming, Apache-2.0,
`humming.txt`). The server's launcher (src/layers/moe/humming_launcher.cpp) is
ported from that release's csrc/launcher.

SGLang, FlashInfer, FlashMLA, DeepGEMM and the other projects are the work of
their respective authors. qvac-grid is not affiliated with or endorsed by
these projects or by NVIDIA.

No default package ships Triton, TileLang or CuTe DSL binaries. Optional
bundles include observed Triton/TileLang outputs, never CuTe DSL outputs. Those kernels
(SGLang Python kernels, including flash-linear-attention, causal-conv1d, vLLM
and xgrammar adaptations; FlashInfer and FlashAttention-4 CuTe DSL kernels;
SGLang TileLang kernels) ship as source in the deployment's environment, and
the server compiles them on first use (docs/ARCHITECTURE.md, "Python-DSL kernels
compiled at run time"). Their licenses (`sglang.txt`,
`flash-linear-attention.txt`, `causal-conv1d.txt`, `vllm.txt`,
`xgrammar.txt` with `xgrammar-NOTICE.txt`, `flashinfer.txt`,
`flash-attention.txt`; the compilers' `triton.txt`, `tilelang.txt`, and
Apache TVM's `apache-tvm.txt` with `apache-tvm-NOTICE.txt` for the TVM
runtime TileLang modules load) apply to the source tree and the releases the
deployment provides. That TVM runtime is the `libtvm_runtime.so` of the
deployment's tilelang 0.1.12 release; optional bundles reference that installation, and the server
accepts only that build (SHA-256 in `include/qvac_grid/kernels/tilelang_runtime.h`).

The grouped MoE finalize kernel adapts SGLang's post-reorder weighted sum,
licensed under Apache-2.0. It rounds the local routed partial to BF16 and
adds the shared expert shard before storing each child row.
[Source and modifications](licenses/sglang-moe-finalize-NOTICE.txt)

The V4.1 fused dense prefill scorer adapts SGLang's `_candidate_matmul`
and `_reduce_32_heads` at the pinned revision. QVAC Grid groups queries and
performs the reduction in registers. The sidecar compiles it with Triton.
[Source attribution](licenses/sglang-indexer-NOTICE.txt) and
[Apache-2.0 license](licenses/sglang.txt).

The Qwen4Exp split-K QSA sparse decode adapts the selected-column validity
rule of SGLang's `_fa2_valid_counts` and `_compact_kv` and the gated store of
`_fused_sigmoid_mul_kernel` at the pinned revision. QVAC Grid reads the
selected K/V in place, splits the selection and merges with the gate in one
pass. The sidecar compiles it with Triton.
[Source attribution](licenses/sglang-qsa-sparse-decode-NOTICE.txt) and
[Apache-2.0 license](licenses/sglang.txt).

## Code the SGLang kernels adapted from other projects

Individual SGLang sources name further origins in their headers. SGLang's
`THIRDPARTYNOTICES.txt` covers FlashInfer, TensorRT-LLM, DeepGEMM and
flash-attention; the others are:

| Project | License | License text | Where |
|---|---|---|---|
| [llama.cpp](https://github.com/ggml-org/llama.cpp) | MIT | `llama.cpp.txt` | `common_ops`: `csrc/quantization/gguf/` |
| [vLLM](https://github.com/vllm-project/vllm) | Apache-2.0 | `vllm.txt` | `common_ops`: `csrc/allreduce/`, `memory/weak_ref_tensor.cpp`; JIT `topk_v2`; Triton `causal_conv1d_triton` and its CUDA port `planar_causal_conv`, the v0.34.0 sparse-index logits upcast and the v0.35.0 hyperconnection up projection and gate mix (`hyperconnection_up_mix.py`) |
| [causal-conv1d](https://github.com/Dao-AILab/causal-conv1d) | BSD-3-Clause | `causal-conv1d.txt` | `common_ops`: `csrc/mamba/`; Triton `causal_conv1d_triton` and its CUDA port `planar_causal_conv` |
| [DeepEP](https://github.com/deepseek-ai/DeepEP) | MIT | `DeepEP.txt` | `common_ops`: `csrc/elementwise/utils.cuh`, `gemm/per_token_group_quant_8bit_v2.cu`; JIT `per_token_group_quant_8bit_v2` |
| [DeepSelect](https://github.com/deepseek-ai/DeepSelect) | MIT | `deepselect.txt` | JIT `deep_select_topk_*` (`jit/csrc/deep_select/vendor/`, with its Kerutils subset), `dpsk_v4_topk_bf16_small` (adapted) |
| [TileLang](https://github.com/tile-ai/tilelang) | MIT | `tilelang.txt` | `common_ops`: `csrc/elementwise/topk.cu` |
| [flash-attention](https://github.com/Dao-AILab/flash-attention) | BSD-3-Clause | `flash-attention.txt` | FlashMLA sm90 helpers and dense FP8 extension |
| [flash-linear-attention](https://github.com/fla-org/flash-linear-attention) | MIT | `flash-linear-attention.txt` | Triton `kernels/ops/attention/fla/` |
| [IST-DASLab Marlin](https://github.com/IST-DASLab/marlin) | Apache-2.0 | `marlin.txt` | JIT `gemm/marlin/` |
| [xgrammar](https://github.com/mlc-ai/xgrammar) | Apache-2.0 | `xgrammar.txt` | Triton `grammar/bitmask_ops` |

## NVIDIA CUTLASS DSL runtime: installed by the deployment, not shipped

`nvidia-cutlass-dsl` (the CuTe DSL compiler and its runtime) is licensed under
the NVIDIA Software License Agreement, not an open-source license. Its section
1.1(d) permits distributing only the package's Python files in source form, and
section 2.2 prohibits distributing any other portion. The packages therefore
contain no NVIDIA DSL binary code:

- `libcute_dsl_runtime.so` is not part of any package. Deployments install it
  from NVIDIA's `nvidia-cutlass-dsl-libs-cu13` 4.8.0 wheel (accepting NVIDIA's
  terms), either with the `nvidia-cutlass-dsl` release or at
  `QVAC_GRID_CUTE_DSL_RUNTIME`; the runtime accepts only that build (SHA-256
  in `include/qvac_grid/kernels/cute_dsl_runtime.h`). This is how SGLang, FlashInfer
  and FlashAttention-4 use it as well.
- No package ships a CuTe DSL module: the server builds them on the serving
  host with the deployment's own `nvidia-cutlass-dsl`, so no DSL-generated
  code is distributed.

## Build-only tools

The V4.1 CPU image processor mirrors Pillow 13.0.0's bicubic resampling
algorithm (`src/libImaging/Resample.c`), including its fixed-point rounding.
Pillow's MIT-CMU license is retained in `licenses/pillow.txt`.
Source: https://github.com/python-pillow/Pillow/tree/13.0.0.

The build also uses the CUDA toolkit, LibTorch and apache-tvm-ffi. Triton,
TileLang and nvidia-cutlass-dsl run in the server's compile sidecar on the
serving host, from the deployment's environment; none of them is part of the
packages. The runtime links
`libtvm_ffi.so` (apache-tvm-ffi, Apache-2.0) and the CUDA runtime from the
deployment environment.

## Server install attribution

The kernel inventory above does not cover every file in a server installation.
When `QVAC_GRID_XGRAMMAR_ROOT` is set, `cmake --install` also installs
`libxgrammar_bindings.so`. XGrammar 0.2.7 is Apache-2.0
(`licenses/xgrammar.txt`, `licenses/xgrammar-NOTICE.txt`); it embeds picojson
under BSD-2-Clause (`licenses/picojson.txt`). That copyright notice, license
and disclaimer must accompany redistribution of the shared library.
All `licenses/*.txt` files are installed under
`share/qvac-grid/kernels/licenses/`, alongside these notices. Consumers
packaging the server must retain that directory and the installed `NOTICE`.

The dependency versions in `NOTICE` describe the reference environment pinned
in `docker/requirements-build.txt` and `cmake/QvacGridDependencies.cmake`.
Host-provided libraries may differ; a distributor must inventory and include
the licenses of the libraries actually bundled in its final package.
