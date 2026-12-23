# Tests

QVAC Grid's tests are registered with CTest. They range from model-free unit
checks to kernel replays and differentials that compare QVAC Grid with
SGLang, and serving tests against a live server. A test that needs an input
(a checkpoint, a kernel package, a reference checkout, a recorded fixture or a
running server) reads it from the environment and reports itself skipped
when the input is missing.

## Layout

| Path | Contents |
|---|---|
| `runtime/` | Scheduler, request and memory pools, radix cache and HiCache, CUDA graphs, collectives and attention data parallelism, speculative decoding (EAGLE, NGRAM, DFLASH, DSpark), HTTP serving, server arguments, source policy checks |
| `kernels/` | AOT and runtime-compiled kernels (sgl-kernel, FlashInfer, DeepGEMM, Triton, CuTe DSL, QSA), package manifests, autotune tables |
| `layers/` | Linear, MoE, quantization, rotary, logits and sampling layers |
| `multimodal/` | Image and video processors, vision encoders and vision attention |
| `qwen4_exp/`, `qwen3_5/`, `deepseek/`, `glm5_next/` | Model-specific suites ([below](#model-suites)) |
| `integration/` | Python clients for a running `qvac_grid_server`; some run under CTest, others by hand |
| `common/` | Shared C++ helpers: multi-rank launcher, fixture reader (`upstream_fixture.h`), per-GPU reference lookup (`upstream_reference.h`) |
| `cpu/` | The model-free CI build (`QVAC_GRID_CPU_TESTS_ONLY`) |
| `safety/` | HTTP framing, JSON and reasoning/tool-call stream regressions, built with ASan/UBSan in CI |
| `fuzz/` | libFuzzer harnesses, dictionaries and the read-only seed corpus for the same parsers |
| `CMakeLists.txt` | Test executables (`qvac_grid_test`) and tests registered with plain `add_test` |
| `ctest_registration.cmake` | Most registrations, through `qvac_grid_ctest` |
| `run_test.cmake` | The input wrapper that runs every `qvac_grid_ctest` test |
| `*_test.cmake` | Script tests for the wrapper, package staging and TVM-FFI flags |

Tools that record reference outputs live in `tools/upstream_reference/`;
the CI runners live in `tools/ci/`.

Most test names carry a suffix that says what kind of test it is:

- `_smoke`: a self-contained check of one component.
- `_replay`: a QVAC Grid executable replays recorded inputs and compares
  with the recorded reference outputs.
- `_differential`: a Python driver runs reference code, or reads its fixture,
  and a QVAC Grid probe or replay executable on the same inputs, then
  compares the two.
- `_http`, `_serving`: a client that talks to a QVAC Grid server, either one
  the test starts or one given by URL.

### Model suites

Model suites also use the shared inputs (`QVAC_GRID_TEST_ARTIFACTS`,
`QVAC_GRID_TEST_DEVICE`, the `QVAC_GRID_TEST_UPSTREAM_*` variables).

| Directory | Model | Model labels | Main inputs |
|---|---|---|---|
| `qwen4_exp/` | Qwen3.8-Flash-Next (Qwen4Exp), package `sm90/qwen4_exp` | `qwen` | `QVAC_GRID_TEST_QWEN_MODEL`, `QVAC_GRID_TEST_COMMON_OPS` |
| `qwen3_5/` | Qwen3.5 architecture (Qwen3.8-27B), package `<target>/qwen3_5` | `qwen3_5` | `QVAC_GRID_TEST_QWEN3_5_MODEL`, `QVAC_GRID_TEST_QWEN3_5_FIXTURES`, `QVAC_GRID_TEST_QWEN3_5_TP{1,2}_PROBE`, server URLs |
| `deepseek/` | DeepSeek V4 Flash (package `sm90/deepseek_v4_tp4`) and V4.1 Flash | `deepseek`, `deepseek_v41` | `QVAC_GRID_TEST_DEEPSEEK_MODEL`, `QVAC_GRID_TEST_DEEPSEEK_V41_MODEL`, `QVAC_GRID_TEST_DEEPSEEK_PACKAGE`, `QVAC_GRID_TEST_DEEPSEEK_V41_PACKAGE` |
| `glm5_next/` | GLM-5.3-Flash | `glm5_next` | `QVAC_GRID_TEST_GLM5_NEXT_MODEL`, `QVAC_GRID_TEST_MARLIN_MANIFEST`, `QVAC_GRID_TEST_DSA_MANIFEST`, DSA/KDA/NEXTN fixtures, matching DFlash2 checkpoint in `QVAC_GRID_TEST_DFLASH_MODEL` for speculative DP/EP serving tests |

## Building

`QVAC_GRID_BUILD_TESTS` (default `ON`) adds `tests/` to the build. Test
executables are written to the build root, next to `qvac_grid_server`. Build
the default target; `--target qvac_grid_server` does not build them:

```bash
cmake --preset release-sm90
cmake --build --preset release-sm90
```

See [`docs/BUILD.md`](../docs/BUILD.md) for the toolchain. A test is
registered only when its executable target exists in the configuration: for
example, without `QVAC_GRID_TVM_FFI_ROOT` the server and the tests that need
TVM-FFI are not built, so their tests are absent from `ctest -N`.

Configure-time options for tests:

| CMake variable | Default | Meaning |
|---|---|---|
| `QVAC_GRID_TEST_PYTHON` | the Python 3 CMake finds | Interpreter for Python-driven `qvac_grid_ctest` tests |
| `QVAC_GRID_MOE_RETURN_FIXTURE_DIR`, `QVAC_GRID_MOE_RETURN_FIXTURE_WORLD_SIZE` | empty, `8` | Captured rank-local MoE partials for `qvac_grid_return_slot` and `qvac_grid_two_batch_moe_return` |
| `QVAC_GRID_FUZZ_SECONDS` | `10` | Run time of each fuzz smoke target (fuzzing builds only) |

## Running

```bash
cd build-release-sm90
ctest -N                                  # list tests
ctest --print-labels                      # list labels
ctest -L '^cpu$'                          # tests that need no GPU
ctest -L '^gpu$' -L '^deepseek$'          # several -L options combine as AND
ctest -LE '^slow$'                        # everything except multi-minute tests
ctest -R '^qvac_grid_qwen_router_smoke$' -V
```

`-L` takes a regular expression; anchor it, because `cpu` also matches
`ci_cpu`. `ctest -j N` is safe on a GPU host: tests registered with a GPU
count share the `gpu` resource lock and run one at a time.
`CUDA_VISIBLE_DEVICES` selects the GPUs tests may use. The wrapper runs each
test with `CUDA_DISABLE_PTX_JIT=1`, as the server runs, and a default timeout
of 600 seconds; longer tests set their own.

Policy checks also run without a configured build:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 tests/runtime/environment_policy_test.py
PYTHONDONTWRITEBYTECODE=1 python3 tests/runtime/shared_code_policy_test.py
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s tools/refactor_gate -p "test_*.py"
```

### Labels

Each test carries a resource label, usually a comparison label, and area
labels. `ctest --print-labels` lists every label in a build.

| Label | Meaning |
|---|---|
| `cpu` | Runs without a GPU. It may still need a checkpoint (`model`) or reference inputs (`upstream`) and skip without them |
| `gpu` | Needs at least one CUDA GPU |
| `multi_gpu` | Needs several GPUs; the exact count is the `GPUS` value of its registration |
| `model` | Needs a model checkpoint |
| `slow` | Takes minutes (full checkpoint loads, whole-model generation) |
| `cuda_graph` | Captures and replays CUDA graphs |
| `upstream` | Also runs the reference: its Python code, its kernels, or its server (which takes turns on the GPU with `qvac_grid_server`) |
| `reference` | Compares with a dependency-free reference formula or a recorded reference |
| `differential` | Compares QVAC Grid with reference output, run live or recorded in a fixture |
| `qwen`, `qwen3_5`, `deepseek`, `deepseek_v41`, `glm5_next` | The model or package the test exercises |
| `integration` | Talks HTTP to a running server |

Area labels include `runtime`, `scheduler`, `speculative`, `dflash`,
`memory`, `hicache`, `attention`, `kernels`, `layers`, `moe`,
`quantization`, `sampling`, `constrained`, `http`, `multimodal`, `video`,
`distributed`, `dp_attention`, `tensor_parallel`, `overlap` and
`prefix_cache`.

### CI

The model-free subset builds without LibTorch, CUDA or checkpoints. Its
presets (`CMakePresets.json`) are `ci-cpu` (`QVAC_GRID_CPU_TESTS_ONLY=ON`)
and `ci-safety` (adds Clang, `Debug`, `QVAC_GRID_SANITIZERS=ON` and
`QVAC_GRID_FUZZING=ON`). `tools/ci/run.py` runs four stages in order:

| Stage | Build | CTest label | Tests |
|---|---|---|---|
| `fast` | `ci-cpu` | `ci_fast` | Python policy, evidence and packaging tool tests, the kernel package template, autotune table and target profile tests, the TileLang compile server, package staging, the test runner's placeholder inputs and the CI runner's own test |
| `cpu` | `ci-cpu` | `ci_cpu` | HTTP socket, event and intake, parallel configuration, worker exit status, QSA and decode graph schedules, server environment, the SM103 DeepSeek V4.1 HC projection policies |
| `safety` | `ci-safety` | `ci_safety` | `qvac_grid_{http,json,stream}_safety` under ASan/UBSan |
| `fuzz` | `ci-safety` | `ci_fuzz` | `qvac_grid_fuzz_{http,json,stream}_corpus` (seed replay) and `_smoke` (bounded libFuzzer runs) |

```bash
python3 tools/ci/run.py                              # all stages
python3 tools/ci/run.py --stage fast --stage cpu
python3 tools/ci/run.py --stage safety --stage fuzz --fuzz-seconds 60
ctest --preset ci-fast                               # after cmake --preset ci-cpu and a build
```

The runner configures and builds each preset, checks that the stage selects
exactly the test names listed in `STAGES` in `tools/ci/run.py`, and fails on
a missing, extra, disabled, failed or skipped test. It writes inventories,
JUnit results, logs and `summary.json` to a new `build-ci-results/<UTC time>`
directory (`--output` chooses another new directory). Fuzz discoveries go to
`build-ci-safety/fuzz-corpus/`, crash inputs to
`build-ci-safety/fuzz-artifacts/`; the checked-in seeds stay unchanged. The
safety tests are also registered in full builds, without sanitizers.

`.github/workflows/tests.yml` runs on pull requests, pushes to `main` and
manual dispatch. On a self-hosted runner it sources the provisioned
toolchain (`QVAC_GRID_CI_ENV`), runs all stages with `--jobs 4` and
`--output build-ci-results/pr`, and uploads the evidence.

For an inference build, `tools/ci/run_profile.py` runs a named profile from
`tools/ci/profiles.json` with the same exact-inventory and no-skip rules:

| Profile | Required inputs | Tests |
|---|---|---|
| `full-cpu-core` | none | Inference-linked CPU checks of serving, scheduling and configuration |
| `sm90-components`, `sm120-components` | `QVAC_GRID_TEST_ARTIFACTS` | Package loading and KV-index graph replay |
| `sm120-greedy` | `QVAC_GRID_TEST_ARTIFACTS`, `QVAC_GRID_TEST_QWEN3_5_MODEL` | TP1 eager and graph greedy decoding against the recorded reference |
| `sm120-serving` | `QVAC_GRID_TEST_ARTIFACTS`, `QVAC_GRID_TEST_QWEN3_5_MODEL` | `qvac_grid_single_gpu_http_ci` (label `ci_serving`): a bounded TP1 HTTP scenario on a server it starts |

```bash
python3 tools/ci/run_profile.py --profile full-cpu-core \
  --build-dir build-release-sm90 --output /path/to/new-results
```

GPU profiles run serially and check that the build targets their
architecture. `tools/ci/preflight.py` checks GPU, checkpoint and package
inputs read-only before a GPU run. `tools/ci/workflows/` holds two
inactive workflows: `h100.yml` (runs `tools/ci/h100.sh`: a `release-sm90`
build, then the `full-cpu-core` and `sm90-components` profiles on four idle
H100s) and `fuzz.yml` (the safety and fuzz stages with long fuzz runs).

## Test inputs

Nothing is downloaded. Tests find their inputs in three ways:

- Placeholders in a `qvac_grid_ctest` argument list (`@NAME@`), which
  `run_test.cmake` fills from the environment.
- Variables a registration lists after `REQUIRES`; the wrapper skips the
  test when one is unset.
- Variables the test program reads itself.

Placeholders map to `QVAC_GRID_TEST_<NAME>`, except these:

| Placeholder | Value |
|---|---|
| `@ARTIFACTS@` | `QVAC_GRID_TEST_ARTIFACTS`, default `<build>/artifacts` |
| `@QWEN_PKG@` | `<artifacts>/sm90/qwen4_exp` |
| `@DS_PKG@` | `<artifacts>/sm90/deepseek_v4_tp4` |
| `@QWEN3_5_PKG@` | `<artifacts>/<target>/qwen3_5`, for the build's artifact target (for example `sm90`) |
| `@TARGET_PKGS@` | `<artifacts>/<target>`, every package of the build's artifact target |
| `@REGISTRY@` | The model registry JSON in `<artifacts>/registry/` |
| `@DS_MODEL@`, `@DS41_MODEL@` | `QVAC_GRID_TEST_DEEPSEEK_MODEL`, `QVAC_GRID_TEST_DEEPSEEK_V41_MODEL` |
| `@GDN_MTP_MANIFEST@` | `QVAC_GRID_TEST_QWEN_MANIFEST` |
| `@DEVICE@` | `QVAC_GRID_TEST_DEVICE`, default `0` |
| `@COMMON_OPS@` | `QVAC_GRID_TEST_COMMON_OPS`, default the `libsgl_kernel_common_ops_sm90a.so` the Qwen package's manifest records (every SM90 package lists it, so it is stored once in `<artifacts>/sm90/_shared/`), then the one in `<build>/aot/sm90/` |

### Checkpoints and packages

| Variable | Points to | Read by |
|---|---|---|
| `QVAC_GRID_TEST_ARTIFACTS` | Package root (`<target>/<package>/`, `registry/`). The default `<build>/artifacts` holds packages when the build makes them (`QVAC_GRID_BUILD_AOT_KERNELS=ON`) or stages them (`QVAC_GRID_PACKAGE_DIR`) | Package placeholders; `qvac_grid_target_*` layer differentials |
| `QVAC_GRID_TEST_DEVICE` | CUDA device index for single-GPU wrapper tests | `@DEVICE@` |
| `QVAC_GRID_TEST_COMMON_OPS` | `libsgl_kernel_common_ops_sm90a.so` | Qwen4Exp kernel smokes |
| `QVAC_GRID_TEST_QWEN_MODEL` | Qwen3.8-Flash-Next FP8 checkpoint | `qwen` model tests; with `QVAC_GRID_TEST_UPSTREAM_SOURCE` and `QVAC_GRID_TEST_UPSTREAM_VENV`, `qvac_grid_qwen4_exp_vision_tp2` (its vision tower against the reference tower) |
| `QVAC_GRID_TEST_QWEN3_5_MODEL` | Qwen3.5-architecture checkpoint matching the build's `qwen3_5` package (BF16 for SM90) | `qwen3_5` model, multimodal and GDN backend tests |
| `QVAC_GRID_TEST_DEEPSEEK_MODEL` | DeepSeek V4 Flash checkpoint | `deepseek` model tests, V4 data-parallel serving |
| `QVAC_GRID_TEST_DEEPSEEK_V41_MODEL` | DeepSeek V4.1 Flash checkpoint as released | V4.1 vision, processor, chat parity and data-parallel serving |
| `QVAC_GRID_TEST_DEEPSEEK_V41_CHECKPOINT` | DeepSeek V4.1 checkpoint | V4.1 DSpark, Engram and GEMM coverage tests, `qvac_grid_deepseek_v41_package_smoke` |
| `QVAC_GRID_TEST_V41_CHECKPOINT` | DeepSeek V4.1 checkpoint | V4.1 trace replays, two-batch MoE, `integration/deepseek_v41_tail_integration.py` |
| `QVAC_GRID_TEST_GLM5_NEXT_MODEL` | GLM-5.3-Flash checkpoint | `glm5_next` model tests |
| `QVAC_GRID_TEST_GLM_MOE_DSA_MODEL` | GLM-5.3 (GlmMoeDsaForCausalLM) checkpoint | `qvac_grid_glm_moe_dsa_checkpoint_audit` |
| `QVAC_GRID_TEST_GLM_MOE_DSA_URL` | Running GLM-5.3 attention-DP server | `qvac_grid_glm_moe_dsa_dp_http_smoke` |
| `QVAC_GRID_TEST_GLM53_MODEL` | GLM-5.3 (GlmMoeDsaForCausalLM) block-FP8 checkpoint | `glm_moe_dsa` model tests, `qvac_grid_fp8_block_trtllm_moe_*` |
| `QVAC_GRID_TEST_FP8_TRTLLM_MOE_MANIFEST` | SM10x package `manifest.json` with `trtllm_fused_moe` and the 128-column per_token_group_quant module | `qvac_grid_fp8_block_trtllm_moe_*` |
| `QVAC_GRID_TEST_RETRACTION_MODEL`, `QVAC_GRID_TEST_TOKENIZER_DIR` | Checkpoint directory with `tokenizer.json` | `qvac_grid_speculative_retraction_replay`, `qvac_grid_scheduler_loop_release_smoke` |
| `QVAC_GRID_TEST_DFLASH_CHECKPOINT` | DFLASH draft checkpoint | `runtime/dflash_model_differential.py` |
| `QVAC_GRID_TEST_CHAT_TEMPLATE_MODELS`, `QVAC_GRID_TEST_TOKENIZER_REGRESSION_MODELS` | Colon-separated checkpoint directories | `qvac_grid_template_differential`, `qvac_grid_glm5_next_chat_differential`, `qvac_grid_tokenizer_bpe_differential` |
| `QVAC_GRID_TEST_TOKENIZER_PROMPTS` | JSON list of prompt strings, encoded with each regression checkpoint | `qvac_grid_tokenizer_bpe_differential` |
| `QVAC_GRID_TEST_MOE_CHECKPOINTS` | JSON list of checkpoints | `qvac_grid_moe_method_selection_differential` |
| `QVAC_GRID_TEST_DEEPSEEK_PACKAGE` | DeepSeek V4.1 package directory | V4.1 component differentials and trace replays |
| `QVAC_GRID_TEST_DEEPSEEK_V41_PACKAGE` | DeepSeek V4.1 package directory | V4.1 DSpark, RoPE, causal-SWA metadata, vocabulary gather and row transport tests |
| `QVAC_GRID_TEST_GLM5_NEXT_PACKAGE` | sm103 `glm5_next` package directory | `qvac_grid_dp_row_transport_glm5_next_process_smoke` (with `QVAC_GRID_TEST_DP_ROW_TRANSPORT_WORLD` and `_WIDTH`), `qvac_grid_planar_causal_conv_triton` |
| `QVAC_GRID_TEST_QWEN_MANIFEST` | Package `manifest.json` with the GDN and KDA modules | `flashinfer_gdn_*`, `gdn_*`, `kda_*` replays |
| `QVAC_GRID_TEST_NVFP4_MANIFEST` | Package `manifest.json` with NVFP4, TRT-LLM, MQA-logits and KDA prefill modules | `nvfp4_*`, `trtllm_*`, `dsa_trtllm_*`, `mqa_logits`, `hc_prenorm`, `bf16_gemm`, `flashinfer_kda_*` and `flashinfer_sparse_mla` replays |
| `QVAC_GRID_TEST_DSA_MANIFEST`, `QVAC_GRID_TEST_DSA_FA3_LIBRARY` | GLM package `manifest.json`; FlashAttention ops library | GLM DSA, MLA, NEXTN and KDA verify replays |
| `QVAC_GRID_TEST_MARLIN_MANIFEST` | GLM package `manifest.json` | GLM model load, forward, graph, EAGLE, NEXTN and target-verify tests. The NEXTN expert partition test uses generated operands to compare two expert owners with the unpartitioned GPU output. |
| `QVAC_GRID_TEST_DFLASH_MANIFEST`, `QVAC_GRID_TEST_NGRAM_PACKAGE`, `QVAC_GRID_TEST_FA3_MANIFEST` | Package (manifest) for DFLASH, NGRAM, sampler and FA3 differentials | `runtime/dflash_*`, `runtime/ngram_*`, sampler and `fa3_*` differentials |
| `QVAC_GRID_TEST_DP_PACKAGE` | Package directory for real collectives | `qvac_grid_dp_token_counts_replay`, `runtime/attention_tp_group_process.py` |
| `QVAC_GRID_TEST_MHA_KERNEL_PACKAGE`, `QVAC_GRID_TEST_MAMBA_KERNEL_PACKAGE`, `QVAC_GRID_TEST_HICACHE_C10_LIBRARY` | Packages with MHA/MLA and Mamba transfer kernels; the compiled C10 kernel library | HiCache attachment, host transfer and scheduler release tests |
| `QVAC_GRID_TEST_KERNEL_MANIFEST`, `QVAC_GRID_TEST_GLOBALTIMER_MANIFEST` | Runtime-compile package manifests | `qvac_grid_small_graph_copy_smoke`, `qvac_grid_topk_output_lifetime`, `qvac_grid_gpu_timer_span_smoke` |
| `QVAC_GRID_TEST_QWEN3_5_MANIFEST`, `QVAC_GRID_TEST_VISION_MANIFEST`, `QVAC_GRID_TEST_DEEPSEEK_V41_VISION_MANIFEST`, `QVAC_GRID_TEST_VISION_CONFIG` | Packages with vision attention modules; a `config.json` with `vision_config` | Vision attention and FA4 recipe tests |
| `QVAC_GRID_TEST_MXFP4_MANIFEST`, `QVAC_GRID_TEST_MXFP4_ARTIFACTS`, `QVAC_GRID_TEST_MXFP4_MODULE_JSON` | MXFP4 package manifest and tuning root; optional module provenance | `qvac_grid_mxfp4_flashinfer_*differential` |
| `QVAC_GRID_TEST_TBO_MANIFEST` | DeepSeek V4.1 package manifest | Two-batch MoE and tail tests |
| `QVAC_GRID_TEST_VIDEO_LIBRARY_MANIFEST`, `QVAC_GRID_TEST_FFMPEG` | Manifest of the compiled torchcodec video decoder library; `ffmpeg` executable | `multimodal/video_*_differential.py` |
| `QVAC_GRID_TEST_MODEL_REGISTRY` | Model registry JSON; set by the registration | `qvac_grid_deepseek_v41_cpu_differential`, `qvac_grid_deepseek_v41_package_smoke` |

The SM90 `qvac_grid_flashinfer_sparse_mla_replay` checks E4M3 writes at
unit and non-unit scales and compares attention against the same KV after
dequantization. It covers eager execution, graph replay with changing row
lengths and indices, and inputs spanning multiple planner chunks.
`qvac_grid_target_fa3_differential` checks the DFLASH draft's E4M3 paged
attention against the `sgl-fa3` wheel with separate K/V descales and sliding
windows. The CPU `qvac_grid_dflash_draft_kv_dtype_differential` checks
inherited and explicit draft dtypes against the reference resolution.

### Reference checkout

| Variable | Points to |
|---|---|
| `QVAC_GRID_TEST_UPSTREAM_VENV` | Virtualenv with the reference package and its kernel packages installed; tests run `<venv>/bin/python` |
| `QVAC_GRID_TEST_UPSTREAM_SOURCE` | Reference Git checkout. Differentials load functions from its `python/sglang/srt` files, run them with the venv's interpreter, and check the checkout's revision or the SHA-256 of each file they read |
| `QVAC_GRID_TEST_UPSTREAM_REVISION`, `QVAC_GRID_TEST_UPSTREAM_TREE_MANIFEST` | Revision a checkout is checked against, and a `git ls-tree -r` listing for a source export without Git metadata (Engram metadata tests, `eagle_step_fixture.py`) |
| `QVAC_GRID_TEST_QSA_PATCHED_SOURCE` | Patched QSA reference source for `qvac_grid_qsa_patched_reference` |

### Recorded fixtures

Names in this table omit the `QVAC_GRID_TEST_` prefix. Each points to the
output of a fixture generator ([below](#fixture-generators)).

| Variables | Consumers |
|---|---|
| `QWEN3_5_FIXTURES`, `QWEN3_5_C8_FIXTURES`, `QWEN3_5_TRITON_FIXTURES` | Qwen3.5 layer fixture smokes: `pass<N>.safetensors` converted from tensor dumps (`convert_tensor_dump.py`) |
| `QWEN3_5_TP1_PROBE`, `QWEN3_5_TP2_PROBE` | Qwen3.5 TP1/TP2 greedy, graph and serving tests: reference probe JSON of the same checkpoint (`probe_upstream.py`) |
| `FIXED_SHAPE_TP{1,2}_FIXTURE`, `CONTROLLED_SAMPLING_FIXTURE` | `qvac_grid_qwen3_5_fixed_shape_tp{1,2}`, `qvac_grid_controlled_sampling` |
| `GDN_MTP_FIXTURE`, `GDN_DECODE_FIXTURE`, `GDN_RECURRENT_FIXTURE`, `GDN_DISPATCHER_FIXTURE`, `GDN_REPLAYSSM_FIXTURE` | GDN kernel replays |
| `KDA_FIXTURE`, `KDA_LAYER_FIXTURE`, `KDA_VERIFY_FIXTURE`, `KDA_VERIFY_LAYER_FIXTURE`, `KDA_NV_CUTEDSL_VERIFY_FIXTURE`, `KDA_PREFILL_GRAPH_FIXTURE`, `FLASHINFER_KDA_PREFILL_FIXTURE`, `FLASHINFER_KDA_GRAPH_FIXTURE` | KDA replays |
| `NVFP4_LINEAR_FIXTURE`, `NVFP4_TACTICS_FIXTURE`, `NVFP4_QUANTIZER_FIXTURE`, `NVFP4_TRTLLM_MOE_FIXTURE`, `NVFP4_TRTLLM_BYPASSED_MOE_FIXTURE`, `TRTLLM_SPARSE_MLA_FIXTURE`, `MQA_LOGITS_FIXTURE`, `HC_PRENORM_FIXTURE`, `BF16_GEMM_FIXTURE` | Kernel replays on `NVFP4_MANIFEST` |
| `DSA_ATTENTION_FIXTURE`, `DSA_DENSE_FIXTURE`, `DSA_INDEXER_FIXTURE`, `DSA_INDEXER_UNALIGNED_FIXTURE`, `DSA_INDEXER_FORWARD_FIXTURE`, `DSA_INDEXER_SHORT_FIXTURE`, `DSA_KPOOL_FIXTURE`, `DSA_MQA_FIXTURE`, `DSA_MQA_SCHEDULE_FIXTURE`, `DSA_POOL_FIXTURE`, `DSA_PROJECTION_FIXTURE`, `DSA_TP_FIXTURE`, `DSA_TRTLLM_FIXTURE`, `DSA_TRTLLM_DENSE_FIXTURE`, `DSA_SPECULATIVE_LIVE_FIXTURE` | GLM DSA replays |
| `GLM5_NEXT_MLA_FIXTURE`, `GLM5_NEXT_NEXTN_MLA_FIXTURE`, `GLM5_NEXT_NEXTN_FIXTURE`, `GLM5_NEXT_NEXTN_MOE_FIXTURE`, `GLM5_NEXT_NEXTN_DECODER_FIXTURE`, `GLM5_NEXT_NEXTN_LIVE_FIXTURE`, `GLM5_NEXT_MOE_FIXTURE`, `GLM5_NEXT_MARLIN_FIXTURE`, `GLM5_NEXT_VISION_FIXTURE`, `GLM_NEXTN_HANDOFF_FIXTURE` | GLM MLA, NEXTN, MoE, Marlin and vision replays; the last is an optional diagnostic for `qvac_grid_glm5_next_nextn_tp` |
| `DFLASH_TARGET_FIXTURE`, `DFLASH_FILTERED_FIXTURE`, `DFLASH_AUTO_FIXTURE`, `DFLASH_AUTO_FILTERED_FIXTURE` | `qvac_grid_dflash_target_*` replays |
| `V41_TRACE`, `V41_INDEX_OPERANDS`, `V41_DRAFT_QKV_FIXTURE`, `V41_DRAFT_HC_FIXTURE`, `DEEPSEEK_V41_VISION_FIXTURE`, `DEEPSEEK_V41_IMAGE_CORPUS` | DeepSeek V4.1 trace, indexer, draft and vision tests |
| `TBO_HIDDEN`, `TBO_LAYER`, `TBO_WORLD`, `TBO_RANK`, `TBO_PREFILL_ROWS` | Two-batch MoE inputs (`deepseek/deepseek_v41_two_batch_moe.cpp`, `runtime/return_test.cpp`) |
| `WEIGHT_BASELINE`, `MHC_BASELINE` | Recorded baselines for the DeepSeek weight and mHC dispatch differentials |

### Running servers

These tests talk to a server started separately; names omit the
`QVAC_GRID_TEST_` prefix. `_REFERENCE`, `_FIXTURE` and `_CORPUS` variables
name frozen reference requests and responses; `_RESULT` and `_OUTPUT`
variables name where the test writes its evidence.

| Variables | Test source |
|---|---|
| `NATIVE_TP{1,2}_URL`, `{PREFIX,GRAPH,BATCHED_PREFIX}_TP{1,2}_REFERENCE`, `KV_CAPACITY`, `PREFILL_CHUNK`, `CANCEL_REUSE` | `qwen3_5/serving_optimization_test.py`, `qwen3_5/batched_prefix_cache_test.py` |
| `{LANGUAGE_ONLY,STOCK_IMAGE,NEXTN}_{URL,REFERENCE}` | `qwen3_5/config_serving_parity.py` |
| `IMAGE_SPEC_{URL,FIXTURE,RESULT}`, `EAGLE_TRACKING_{URL,CORPUS,RESULT}`, `EAGLE_TREE_{URL,CORPUS,RESULT}` | `qwen3_5/image_speculative_http.py`, `qwen3_5/eagle_tracking_http.py`, `qwen3_5/eagle_tree_waves_http.py` |
| `QWEN_DETERMINISTIC_URL`, `QWEN_LOGPROB_REFERENCE`, `QWEN_MTP_SAMPLED_{URL,REFERENCE}` | `qwen4_exp/deterministic_logprob_http_test.py`, `qwen4_exp/mtp_sampled_reference_http_test.py` |
| `DEEPSEEK_GRAPH_URL`, `SWA_CORPUS`, `PACKED_EXTEND_OUT`, `DSPARK_{REFERENCE,RESULT}` | DeepSeek decode-graph, SWA admission, packed-extend and DSpark API tests |
| `DEEPSEEK_V4_PREFILL_GRAPH_URL`, `DEEPSEEK_PREFILL_GRAPH_URL` | V4 and V4.1 prefill-graph tests (server started with `--cuda-graph-backend-prefill breakable`) |
| `V41_HTTP_{URL,CORPUS,CHUNK_SIZE,OUTPUT,RESUME}`, `V41_CHAT_PARSERS`, `V41_CHAT_TEXT` | `integration/deepseek_v41_chat_http.py`, `integration/deepseek_v41_tail_integration.py` |
| `GLM5_NEXT_{URL,NEXTN_URL,IMAGE_URL,IMAGE_CORPUS,IMAGE_CHAT_PROMPT_TOKENS}`, `GLM_IMAGE_SPEC_{URL,FIXTURE,RESULT}` | `glm5_next/*_http_smoke.py`, `glm5_next/image_speculative_http.py` |
| `NGRAM_{URL,FIXTURE,RESULT,RECORD}`, `VIDEO_HTTP_{URL,FIXTURE,RESULT}` | `runtime/ngram_serving_http.py`, `multimodal/video_http_lifecycle.py` |
| `HICACHE_{URL,CORPUS,RESULT}`, `KV_CAPACITY_{URL,TOKENS}`, `DECODE_KV_{URL,REQUEST}`, `ALLOCATOR_STRESS_CONFIG` | `integration/hicache_serving_stress.py`, `kv_capacity_http.py`, `decode_kv_capacity_http.py`, `allocator_shape_stress.py` |
| `INFO_{NATIVE,UPSTREAM,API_KEY}`, `SAMPLING_HTTP_{NATIVE,UPSTREAM}`, `PREFILL_HTTP_{NATIVE,UPSTREAM}`, `RESPONSES_HTTP_{NATIVE,UPSTREAM}` | `runtime/server_info_differential.py`, `sampling_fields_http_differential.py`, `responses_http_differential.py`, `prefill_only_http_differential.py` |
| `RETRACTION_COMMAND`, `RETRACTION_PROMPT`, `OUTPUT` | `runtime/dspark_retraction_resume.py` |

### Other variables

| Variable | Meaning |
|---|---|
| `TMPDIR` | Scratch directory. Many differentials require it and write fixtures and results there |
| `CUDA_VISIBLE_DEVICES` | GPUs the tests may use; the wrapper counts them |
| `QVAC_GRID_TEST_OUTPUT_ROOT` | Parent directory for results of some differentials and serving tests (default: current directory) |
| `QVAC_GRID_MM_EVIDENCE_DIR`, `QVAC_GRID_MM_BOUNDARY_NATIVE`, `QVAC_GRID_MM_BOUNDARY_UPSTREAM` | Evidence directory and recorded QVAC Grid and reference inputs for multimodal differentials |
| `QVAC_GRID_KERNEL_SPECS_DIR` | Kernel recipe directory (`kernels/specs`); registrations set it where needed, and the `qvac_grid_backend_*` differentials require it |
| `QVAC_GRID_TRITON_COMPILE_SGLANG_SOURCE` | Source tree the Triton compile sidecar uses; set it when a test binary runs on a host other than the one that built it |
| `QVAC_GRID_TEST_V41_HC_EVIDENCE_DIR`, `QVAC_GRID_TEST_PREFIX_CACHE_COVERAGE_OUTPUT`, `QVAC_GRID_TEST_V41_VISION_LANGUAGE_OUTPUT`, `QVAC_GRID_TEST_POLICY_CACHE` | Output directories of individual tests |
| `QVAC_GRID_TEST_AUTOTUNE_ARCH`, `QVAC_GRID_TEST_TP`, `QVAC_GRID_TEST_VISION_TP`, `QVAC_GRID_TEST_V41_TRACE_TP`, `QVAC_GRID_TEST_VOCAB_GATHER_{WORLD,WIDTH}`, `QVAC_GRID_TEST_DP_ROW_TRANSPORT_{WORLD,WIDTH}` | Architecture, TP size or rank geometry for a parameterized test |
| `QVAC_GRID_TEST_DEEPSEEK_V41_LOAD`, `QVAC_GRID_TEST_GPU_LOAD`, `QVAC_GRID_TEST_V41_ATTENTION_GRAPH_CONTEXT`, `QVAC_GRID_TEST_MM_ATTENTION_BACKEND`, `QVAC_GRID_TEST_GLM_VERIFY_DECODE_AUDIT` | Opt-in modes: full V4.1 checkpoint load, GPU weight load, attention graph context, vision attention backend, per-row verify audit |

A test's driver sets some variables for its own child processes
(`QVAC_GRID_TEST_DSA_TP_WORLD`, `QVAC_GRID_TEST_RANK_ZERO_DELAY_MS`,
`QVAC_GRID_TEST_RANK_ZERO_STARTUP_FAULT`, `QVAC_GRID_TEST_V41_ATTENTION_GRAPHS`);
do not set them by hand.

## Reference tests

These tests compare QVAC Grid with the reference checkout at the revision
that `QVAC_GRID_DEP_SGLANG_COMMIT` in `cmake/QvacGridDependencies.cmake`
names; Python tests read it as `SGLANG_COMMIT` from `tools/sglang_commit.py`. Each test that runs reference code is bound to one tree: it checks
the tree's Git revision or the SHA-256 of the files it executes, and fails
on a different tree. The tests never fetch these inputs; point the variables
above at an installed copy.

They compare in three ways.

**Run by the test.** The test runs the reference with
`QVAC_GRID_TEST_UPSTREAM_VENV`. The common driver is
`tests/kernels/upstream_fixture_differential.py`:

```text
upstream_fixture_differential.py <venv> <generator> <device> <smoke> [smoke args...]
```

It runs `<generator> <fixture> --device <device>` with `<venv>/bin/python`,
writing a safetensors fixture into a temporary directory, then runs the
QVAC Grid `<smoke>` executable on that fixture; the smoke's exit code is the
test's. Other drivers follow the same pattern
(`tests/kernels/deepseek_fixture_differential.py`,
`tests/kernels/batch_invariant_differential.py`,
`tests/kernels/flashinfer_gdn_prefill_differential.py`,
`tests/runtime/symm_mem_differential.py`). Serving parity tests start the
reference server themselves: `tools/upstream_reference/traffic_parity.py`
runs it through `serve_upstream.sh`, records traffic, stops it, then starts
`qvac_grid_server` with the seed and pool sizes the reference resolved and
without its per-model defaults (`--disable-model-defaults`), and compares; the
two servers never run at the same time.

**Source executed in place.** Source-level differentials load the
reference functions they need from `QVAC_GRID_TEST_UPSTREAM_SOURCE`, check
the file hashes, run them with `$QVAC_GRID_TEST_UPSTREAM_VENV/bin/python`
and compare with a QVAC Grid probe or replay executable on the same inputs.
They usually need only a CPU.

**Recorded fixtures and references.** A generator runs once on a machine
with the reference installed; its output stays outside the repository and a
`QVAC_GRID_TEST_*` variable points the replay at it. The repository holds
two kinds of small references: greedy probes in
`tools/upstream_reference/qwen3_5/<target>/` (one per GPU model, in a
subdirectory named after the GPU, when the package's autotune table is
GPU-specific) and the DeepSeek V4 and V4.1 chat golden files
`tests/deepseek/data/deepseek_v4_chat_golden.json` and
`tests/deepseek/data/deepseek_v41_chat_golden.json`.

**Non-deterministic reference kernels.** Where the reference output varies
from call to call, the generator records that variation and the replay
accepts native output inside it. `tests/glm5_next/moe_fixture.py` stores the
coordinate-wise envelope of routed-MoE calls (atomic reduction order), 1000 in
each calling context: back to back, after recomputing the router as a forward
does, and replayed from a CUDA graph, because the reduction order depends on
the work around the call. The replay also checks each collector launch against
the others' spread and requires 99% of those leave-one-out checks to pass;
`tests/glm5_next/dsa_indexer_fixture.py` stores per-token selection counts
over 20000 indexer calls (tied scores at the top-k cutoff), and the replay
requires every token the reference always selects and no token it never
selects.

`qvac_grid_fp8_block_trtllm_moe_tp{4,8}` run the block-FP8 TRT-LLM MoE
(`Fp8BlockFlashinferTrtllmMoEMethod`, fused DeepSeekV3 router) on GLM-5.3
layer 3 at a TP4/TP8 rank's shapes for 1, 16 and 128 tokens against a
w8a8 block-FP8 MoE in plain tensor operations as a sanity bound (mean relative
error < 0.06; the kernel measures 0.034-0.041).
`qvac_grid_fp8_block_trtllm_moe_upstream_tp{4,8}` run the same inputs through
the Python FlashInfer call (needs the build's
FlashInfer and SGLang on the test Python's path) and require mean relative
error < 0.02 (observed bitwise equal). Set
`QVAC_GRID_TEST_GLM53_MODEL` and `QVAC_GRID_TEST_FP8_TRTLLM_MOE_MANIFEST` (an
SM10x package with `trtllm_fused_moe` and the 128-column per_token_group_quant
module); one SM10x GPU.

`qvac_grid_deep_gemm_sm100_fp8_config_smoke` (`cpu`) checks the SM100 1D1D
block-FP8 DeepGEMM configuration choice against 90 configurations
recorded on a B300 for GLM-5.3's shapes, and its instantiation against a
recorded kernel. `qvac_grid_fp8_ue8m0_deepgemm_sm100_differential`
(`gpu kernels upstream`; SM103 builds, the `sm103/glm_moe_dsa` package and
`QVAC_GRID_TEST_UPSTREAM_VENV`, no checkpoint) has
`tools/upstream_reference/fp8_ue8m0_deepgemm_sm100_fixture.py` record the
SM100 UE8M0 DeepGEMM path on GLM-5.3's TP-independent,
TP4 and TP8 block-FP8 shapes at M 1 to 2048. The requantized weight and packed
scales, the packed activation codes and scales and the linear's output must
match bit for bit, and the output must be within a mean relative error of
0.001 of the product of the quantized operands.

`qvac_grid_glm_moe_dsa_checkpoint_audit` (CPU, reference) walks a
GlmMoeDsaForCausalLM checkpoint's `model.safetensors.index.json` and shard
headers (no weight reads) and loads meta tensors through the model's routes
and the shared TP loaders for the target and NEXTN graphs at TP1/2/4/8: every
indexed tensor must be consumed exactly once and every parameter completed.
It also checks config rejections. Set `QVAC_GRID_TEST_GLM_MOE_DSA_MODEL`;
missing inputs skip (77). `qvac_grid_glm_moe_dsa_adapter_smoke` (CPU) checks
the adapter/serving registration, backend-flag resolution and, in SM103
builds, the built `sm103/glm_moe_dsa` package against the registry.
`qvac_grid_glm_moe_dsa_dp_transport_tp8` (`gpu multi_gpu distributed`; SM103
builds, eight GPUs, no checkpoint) runs `qvac_grid_dp_row_transport_process_smoke`
on the GLM-5.3 package at its hidden size: the row transport, its any-size
reduce-scatter, the layer boundary's attention-DP gathers and returns with
equal and unequal shards, and the MNNVL all-reduce fusion against its separate
steps. `qvac_grid_glm5_next_dp_transport_tp8` runs it on the GLM-5.3-Flash
package, which adds the four-column gather of quantized MoE rows
(`dp_column_gather`, `DpPackedRowGather`; byte for byte against NCCL
all-gathers, FP8 scales also by group), the sparse prefill return (flags,
staged, by expert ids; bit for bit against the rank-order fp32 sum of the
NCCL-gathered partials) and decode returns from staged partials.
`qvac_grid_glm5_next_planar_causal_conv` (one GPU) checks `planar_causal_conv`
against the Triton `_causal_conv1d_fwd_kernel` from the same package on packed
batches, eagerly and from a graph: outputs within one BF16 ulp (the SiLU's
approximate exp and reciprocal), carried windows bit for bit.
`qvac_grid_glm_moe_dsa_dp_http_smoke` (integration) checks answers of a
running attention-DP8 EP8 NEXTN server over idle, unequal, packed and sparse
batches; set `QVAC_GRID_TEST_GLM_MOE_DSA_URL` and run it once with the
block-FP8 and once with the NVFP4 checkpoint.

### Fixture generators

Generators named `*_fixture.py` live in `tools/upstream_reference/` and in
`tests/kernels/` and `tests/glm5_next/`. Each prints its arguments with
`--help` or in its module docstring, and runs with the reference environment's
Python.

| Generators | Run |
|---|---|
| `tools/upstream_reference/{eagle_step,eagle_sampled_step,fp8_ue8m0_linear,dsv4_topk_v2_dual,flash_mla_legacy,rounded_swiglu,marlin_moe_align,humming_moe}_fixture.py` | By `upstream_fixture_differential.py` during the test |
| `tools/upstream_reference/{dspark_markov,dspark_stage_boundary,dspark_swa_indices}_fixture.py` | By `deepseek_fixture_differential.py` during the test |
| `tools/upstream_reference/{batch_invariant,gdn_prefill,symm_mem,custom_all_reduce_v2}_fixture.py` | By their differential drivers during the test |
| `tools/upstream_reference/{gdn_mtp,gdn_decode,gdn_recurrent}_fixture.py`, `tests/kernels/gdn_replayssm_spec_fixture.py` | Ahead of time, for the `GDN_*` fixture variables |
| `tests/kernels/{nvfp4_cute_linear,nvfp4_quantizer,nvfp4_trtllm_moe,trtllm_sparse_mla,mqa_logits,bf16_gemm,flashinfer_kda_prefill}_fixture.py` | Ahead of time, for the matching variables (`nvfp4_cute_linear` with `--tuning` for `NVFP4_TACTICS_FIXTURE`; `nvfp4_trtllm_moe` with `--routing bypassed` for the bypassed variant) |
| `tests/glm5_next/{dsa_*,kda_*,mla,moe,marlin,nextn_boundary,nextn_moe,vision}_fixture.py` | Ahead of time, for the matching `DSA_*`, `KDA_*` and `GLM5_NEXT_*` variables |
| `tools/upstream_reference/dflash_target_fixture.py` | Ahead of time, with `--server-args`, `--source` and `--output`; `--with-draft`, `--with-completion`, `--with-prefill`, `--rounds`, `--sampled-generation`, `--top-k`, `--top-p` select the fixture for each `DFLASH_*` variable |

The ahead-of-time variable is named after the generator: for example
`tests/glm5_next/dsa_kpool_fixture.py` writes the directory that
`QVAC_GRID_TEST_DSA_KPOOL_FIXTURE` names for `qvac_grid_dsa_kpool_replay`.
Some generators take the variant as an option or environment variable
(`mla_fixture.py --nextn`, `kda_verify_fixture.py --nv-cutedsl`,
`QVAC_GRID_TEST_DSA_INDEXER_SCOPE=unaligned2048` for `dsa_indexer_fixture.py`,
`QVAC_GRID_TEST_DSA_INDEXER_FORWARD_SCOPE=short` for
`dsa_indexer_forward_fixture.py`). Several GLM generators read the source
tree from `QVAC_GRID_TEST_UPSTREAM_SOURCE` and the checkpoint from their
arguments or `QVAC_GRID_TEST_GLM_MODEL`.

Other tools in `tools/upstream_reference/`:

| Tool | Purpose |
|---|---|
| `serve_upstream.sh <venv> <model> <port> <out-dir> [args...]` | Starts the reference server and records its log and JIT caches; with `--debug-tensor-dump-output-folder` it installs the `dump_site/` hook |
| `convert_tensor_dump.py <dump_dir> <output>` | Converts a reference tensor dump into `pass<N>.safetensors` and `index.json` (the `QVAC_GRID_TEST_QWEN3_5_*FIXTURES` format) |
| `probe_upstream.py --output FILE [--url URL] [--backend upstream\|native]` | Records greedy outputs and logprobs from a running server (the probe format) |
| `traffic_parity.py`, `drive_traffic.py`, `compare_traffic.py` | Traffic parity between the reference server and QVAC Grid |
| `sampling_distribution.py` | Sampling distribution comparison between two servers |
| `glm_tool_call_differential.py <reference-source> <probe> [--cases N] [--seed S]` | Compares the `glm45` / `glm47` tool-call parsers (one-shot and streaming parses, the full-assistant grammar, the strict structural tag) with the reference detectors on random cases; `<probe>` is `qvac_grid_glm_tool_call_parser_smoke` |
| `v41_trace/` | Replays and compares DeepSeek V4.1 diagnostic tensor traces (`QVAC_GRID_TEST_V41_TRACE`) |

### Hand-run integration scripts

The DeepSeek V4 scripts in `integration/` run outside CTest. Those taking
`--base-url` (or `--url`) talk to a running server:
`deepseek_generation_semantics_integration.py`,
`deepseek_dspark_sampling_integration.py`,
`deepseek_mixed_batch_integration.py`,
`deepseek_scheduler_cancellation_integration.py`,
`deepseek_priority_scheduling_integration.py` and
`deepseek_chat_eos_integration.py`. The parity scripts
`deepseek_chat_render_parity.py` and `deepseek_tool_constraint_parity.py`
need no GPU, only the reference installed and
`--native-dump <build>/qvac_grid_http_request_prompt_dump --model CHECKPOINT`.
Regenerate the chat golden files with that Python environment, each from
its own checkpoint:

```bash
python tests/integration/deepseek_chat_recipe_golden.py --model V4_CHECKPOINT \
  --output tests/deepseek/data/deepseek_v4_chat_golden.json
python tests/integration/deepseek_chat_recipe_golden.py --model V41_CHECKPOINT \
  --spec dsv41 --output tests/deepseek/data/deepseek_v41_chat_golden.json
```

Each script's `--help` lists its options.

## Skips

A test whose inputs are missing reports **Skipped**, not failed.

The wrapper (`run_test.cmake`) checks inputs before it starts a
`qvac_grid_ctest` test and skips when:

- a variable listed after `REQUIRES` is unset or empty;
- a placeholder has no value, or the path it names does not exist
  (including suffixes such as `@DS_PKG@/manifest.json`);
- fewer GPUs are visible than the registration's `GPUS` count (counted from
  `CUDA_VISIBLE_DEVICES`, or `nvidia-smi -L` when it is unset).

The test program itself skips on anything else it cannot find: an optional
variable, a CUDA device of the right architecture, a Python module, a
reference checkout. It prints `QVAC_GRID_TEST_SKIPPED: <reason>` and exits
with code 77. Wrapper tests match the marker (`SKIP_REGULAR_EXPRESSION`); tests
registered with `add_test` set `SKIP_RETURN_CODE 77`. Run `ctest -V`, or read
`Testing/Temporary/LastTest.log`, to see the reason.

An input that is present but wrong fails the test: a source tree whose
revision or file hashes differ, an incomplete fixture, a result that does not
match. `qvac_grid_test_input_skip` checks the wrapper's skip rules. The CI
runner and profiles treat every skip as a failure.

## Adding a test

New behavior comes with a CTest test ([`AGENTS.md`](../AGENTS.md)).

1. Put the source in the directory of its area or model.
2. Build it in `tests/CMakeLists.txt` with `qvac_grid_test(<target>
   <source> ...)`; its options (`LINK`, `INCLUDES`, `DEFINES`, `DEPENDS`,
   `OPT`, `NO_OPT`, `QSA`) are described above the function. Linking
   `qvac_grid_libtorch_runtime` adds LibTorch's ABI flags.
3. Register it with `qvac_grid_ctest` in `tests/ctest_registration.cmake`:

   ```cmake
   qvac_grid_ctest(<target> [NAME test-name] [GPUS n] [TIMEOUT s]
     [LABELS ...] [REQUIRES VAR ...] [ARGS ...] [ENV NAME=value ...] [EXE program])
   ```

   The test runs through `run_test.cmake`, gets the `gpu` resource lock when
   `GPUS` is above 0, and is registered only if `<target>` exists. `EXE`
   runs another program, usually `"${QVAC_GRID_TEST_PYTHON}"` with a driver
   script, for example:

   ```cmake
   qvac_grid_ctest(qvac_grid_gated_delta_layer_smoke GPUS 1 LABELS gpu kernels qwen qwen3_5
     REQUIRES QVAC_GRID_TEST_QWEN_MANIFEST ARGS @GDN_MTP_MANIFEST@)
   qvac_grid_ctest(qvac_grid_eagle_utils_replay NAME qvac_grid_eagle_utils_differential
     LABELS cpu upstream speculative TIMEOUT 600 EXE "${QVAC_GRID_TEST_PYTHON}"
     REQUIRES QVAC_GRID_TEST_UPSTREAM_SOURCE QVAC_GRID_TEST_UPSTREAM_VENV TMPDIR
     ARGS ${PROJECT_SOURCE_DIR}/tests/runtime/eagle_utils_differential.py
       @UPSTREAM_VENV@ $<TARGET_FILE:qvac_grid_eagle_utils_replay>)
   ```

   A test registered with plain `add_test` must set its labels,
   `SKIP_RETURN_CODE 77` and, for GPU tests, `RESOURCE_LOCK gpu` itself.
4. Label it: one resource label (`cpu` or `gpu`, plus `multi_gpu`, `model`,
   `slow`, `cuda_graph` as they apply), the comparison label (`upstream`,
   `reference`, `differential`), the model label and area labels.
5. Take every input from a placeholder or a `QVAC_GRID_TEST_*` variable;
   never hard-code a path, host or device. A new placeholder needs an entry
   in the `names` list of `run_test.cmake` with its value and hint. Add new
   variables to the tables in this file.
6. Skip on a missing input: print `QVAC_GRID_TEST_SKIPPED: <reason>` and
   exit 77. Fail on a wrong one. Write scratch files under `TMPDIR`.
7. To add a test to a CI stage, register it in `tests/cpu/CMakeLists.txt`
   (or `tests/safety/`) with the stage's label and add its name to `STAGES`
   in `tools/ci/run.py`; profile tests are listed by name in
   `tools/ci/profiles.json`. The CI runner rejects an inventory that differs
   from these lists.
