# Running the server

If you still need a build, start with the [Docker quick start](BUILD.md#quick-start-h100-with-docker).
Otherwise, check the [host requirements](#runtime-requirements) and choose a launch.

| Checkpoint | Launch instructions |
|---|---|
| DeepSeek V4.1 Flash | [Eight H100s](#deepseek-v41-flash) or [four or eight B300s](#b300) |
| GLM-5.3-Flash | [Four or eight H100s or B300s with a DFlash2 draft](#glm-53-flash) |
| GLM-5.3 | [Eight B300s with the checkpoint's NEXTN draft](#glm-53) |
| Qwen3.8-27B | [Qwen3.5 architecture on H100, RTX 5090 or DGX Spark](#qwen35) |
| Qwen3.8-Flash-Next | [Qwen4Exp on H100](#qwen4exp-qwen38-flash-next) |

After [checking readiness](#launching), send a request through the
[HTTP API](#http-api). For tuning, see [common flags](#common-flags),
[model defaults](#model-and-gpu-defaults), [speculative decoding](#speculative-decoding),
[HiCache](#hierarchical-cache-hicache) and [attention data parallelism](#attention-data-parallelism).

## Runtime requirements

In the build container, mount the checkpoint and a persistent cache as in
the [quick start](BUILD.md#quick-start-h100-with-docker). On another host,
provide the following.

- A compatible NVIDIA GPU and driver, the checkpoint and the matching
  [kernel package](DISTRIBUTION.md#install-the-server).
- LibTorch, NCCL, TVM-FFI, XGrammar and the CUDA runtime on `LD_LIBRARY_PATH`.
- `CUDA_DISABLE_PTX_JIT=1` to prevent driver compilation.
- The build's Python environment, including `sgl-deep-gemm`, a C++ linker,
  nvcc and the patched SGLang tree. A separate sidecar uses these to
  compile kernels on demand. The serving process runs C++ only.

### Compile sidecar

| Flag | Environment variable | Default |
|---|---|---|
| `--triton-compile-python PATH` | `QVAC_GRID_TRITON_COMPILE_PYTHON` | The build's Python interpreter |
| `--triton-compile-sglang-source DIR` | `QVAC_GRID_TRITON_COMPILE_SGLANG_SOURCE` | The build's fetched SGLang source tree |
| `--triton-compile-cache-dir DIR` | `QVAC_GRID_TRITON_COMPILE_CACHE_DIR` | `$XDG_CACHE_HOME/qvac-grid/triton-compile`, else `~/.cache/qvac-grid/triton-compile` |
| | `QVAC_GRID_TRITON_COMPILE_SCRIPT` | `tools/aot/triton_compile_sidecar.py` in the source tree |
| | `QVAC_GRID_TRITON_COMPILE_TIMEOUT_SECONDS` | 1800: the longest wait for one sidecar reply |

Flags override environment variables, which override build defaults.
Keep the writable cache outside the package on persistent storage.
The build's SGLang checkout includes the [required patches](../patches/sglang).
If you move it, point the sidecar at an equally patched tree. Source
changes invalidate the corresponding cache entries.

### DeepGEMM pre-compile

The first FP8 GEMM of each weight shape compiles DeepGEMM's kernel for every
token count up to the pre-compile limit (twice `--chunked-prefill-size`
above 8192, else 16384) on rank 0 before serving.
`SGLANG_JIT_DEEPGEMM_PRECOMPILE=0` turns this off and
`SGLANG_JIT_DEEPGEMM_FAST_WARMUP=1` samples the token counts. The kernels
land in the compile cache, so later starts are fast.

### Installed server

After [installing the server](DISTRIBUTION.md#install-the-server), set
the sidecar path and point `--artifacts` at the installed packages of the
GPU's target. Packages are checked against the GPU the server runs on, not
the target it was built for, so builds for several `QVAC_GRID_CUDA_ARCH`
values can be installed into one prefix (`lib/qvac-grid/sm90`,
`lib/qvac-grid/sm120`, ...); the registry and model defaults are found in
the target directory's parent. Pass the target directory rather than
`lib/qvac-grid`: a model packaged for several targets would otherwise match
more than one manifest. For example, for a two-GPU Qwen launch on H100, run

```bash
PREFIX=/path/to/install
export QVAC_GRID_TRITON_COMPILE_SCRIPT="$PREFIX/share/qvac-grid/tools/aot/triton_compile_sidecar.py"
export CUDA_DISABLE_PTX_JIT=1
"$PREFIX/bin/qvac_grid_server" --artifacts "$PREFIX/lib/qvac-grid/sm90" \
  --model /path/to/Qwen3.8-27B --tp-size 2
```

To verify the install layout without starting a model, build
`qvac_grid_install_registry_probe` and run
`ctest --test-dir build-release-sm90 -R '^qvac_grid_installed_layout$' --output-on-failure`.

### CuTe DSL runtime

The build environment supplies `libcute_dsl_runtime.so` under
`site-packages/nvidia_cutlass_dsl/cu13/lib/`. To use a separate copy,
extract the pinned wheel and point `QVAC_GRID_CUTE_DSL_RUNTIME` at it.

```bash
pip download --no-deps --only-binary=:all: nvidia-cutlass-dsl-libs-cu13==4.8.0
python3 -c 'import glob, zipfile; zipfile.ZipFile(glob.glob("nvidia_cutlass_dsl_libs_cu13-4.8.0-*.whl")[0]).extract("nvidia_cutlass_dsl/cu13/lib/libcute_dsl_runtime.so", "/opt/nvidia-cute-dsl")'
export QVAC_GRID_CUTE_DSL_RUNTIME=/opt/nvidia-cute-dsl/nvidia_cutlass_dsl/cu13/lib/libcute_dsl_runtime.so
```

## Launching

Run the command for your checkpoint from the repository root.
`--model` points to the checkpoint directory. `--artifacts` accepts either
the build's `artifacts/` directory (with `registry/`, `model_defaults/` and
GPU packages) or a single package containing `manifest.json`. With
packages for several targets, pass the GPU's target directory, as in
[Installed server](#installed-server).

The first start can take several minutes while the server loads weights,
compiles kernels, captures CUDA graphs and runs [warmup](#startup-warmup).
Wait for `QVAC Grid server listening`, then check readiness and generate a
short response from another terminal.

```bash
curl -fsS http://127.0.0.1:30000/ready
curl -fsS http://127.0.0.1:30000/generate \
  -H 'Content-Type: application/json' \
  -d '{"text":"Hello!","sampling_params":{"temperature":0,"max_new_tokens":32}}'
```

`/ready` returns HTTP 200 when the server can accept requests. For a
protected server, add a [bearer token](#authentication) to `/generate`.

## Common flags

Use `--name value` or `--name=value`. Run `qvac_grid_server --help` for the
full list. The tables give base defaults. Check `/server_info` for the
resolved values after applying the [model catalog](#model-and-gpu-defaults).

### Server and API

| Flag | Default | Meaning |
|---|---|---|
| `--model PATH` (`--model-path`) | required | Checkpoint directory (config, tokenizer, safetensors) |
| `--artifacts DIR` | required | Kernel package root or package directory |
| `--host IPV4` | `127.0.0.1` | Listen address; IPv4 only |
| `--port N` | 30000 | Listen port |
| `--served-model-name NAME` | the `--model` value | Model name reported by `/v1/models` |
| `--api-key KEY`, `--admin-api-key KEY` | unset | Bearer tokens; see [authentication](#authentication) |
| `--cors-allow-origin ORIGIN` | unset | CORS allowed origin |
| `--max-http-requests N` | 0 (no limit) | Concurrent HTTP requests; up to N more wait, the rest get HTTP 429 |
| `--max-queued-requests N` | unset | Scheduler waiting-queue limit; a request beyond it is aborted with HTTP 503 |
| `--max-connections N` | 0 (no limit) | Total connections accepted before the listener closes |
| `--max-request-bytes N` | 16777216 | Largest request body |
| `--max-batch-reqs-per-http-req N` | 4096 | Samples per prompt; see [limits](#request-limits) |
| `--queue-timeout SECONDS` | 0 (off) | Waiting-request timeout; falls back to `SGLANG_REQ_WAITING_TIMEOUT` |
| `--request-timeout SECONDS` | 0 (off) | Running-request timeout; falls back to `SGLANG_REQ_RUNNING_TIMEOUT` |
| `--stream-idle-timeout SECONDS` | 0 (off) | Cancel a request whose stream produces no event for this long (HTTP 503); falls back to `QVAC_GRID_STREAM_IDLE_TIMEOUT` |
| `--watchdog-timeout SECONDS` | 300 | Scheduler watchdog: a forward batch running longer stops the server |
| `--enable-metrics` | off | Serve `/metrics` |
| `--enable-cache-report` | off | Add `usage.prompt_tokens_details` to OpenAI responses |
| `--skip-server-warmup` | off | Skip the [startup warmup](#startup-warmup) |
| `--trust-remote-code` | off | Accepted for compatibility; checkpoint loading never runs remote code |

### Parallelism

| Flag | Default | Meaning |
|---|---|---|
| `--tp-size N` (`--tp`, `--tensor-parallel-size`) | 1 | Tensor-parallel ranks, one GPU each |
| `--base-gpu-id N` | 0 | First CUDA device; ranks use consecutive devices |
| `--ep-size N` (`--ep`, `--expert-parallel-size`) | 1 | Expert-parallel size, where the model supports it |
| `--attn-dp-size N` | 1 | Attention data-parallel shards inside the TP group; see [attention DP](#attention-data-parallelism) |
| `--enable-dp-lm-head` | off | Shard the LM head by attention-DP shard (needs `--attn-dp-size` > 1) |
| `--load-balance-method NAME` | `auto` (`round_robin`) | Shard selection under attention DP |
| `--dp-size`, `--pp-size`, `--cp-size` | 1 | Only 1 is supported; `--dp-size N --enable-dp-attention` is the deprecated spelling of `--attn-dp-size N` |

### Memory and capacity

Every model family sizes its KV and recurrent-state pools from the GPU memory
left after loading the weights.

| Flag | Default | Meaning |
|---|---|---|
| `--context-length N` | from the checkpoint | Longest request (prompt plus output) |
| `--max-total-tokens N` | from memory | Caps the shared KV pool; may be below the context length |
| `--max-running-requests N` | from the pools | Running-request limit; 48 when unset under EAGLE/NEXTN or DFLASH, 256 for DeepSeek V4.1 |
| `--mem-fraction-static F` | from GPU memory | Fraction of GPU memory for weights and pools; the default reserves room for activations, parallel buffers and CUDA graphs |
| `--max-prefill-tokens N` | 16384 | Prefill token budget per step |
| `--chunked-prefill-size N` | 0 (GPU-memory tier) | Prefill chunk size; -1 disables chunking |
| `--page-size N` | per model | KV page size; each model accepts only its own value |
| `--kv-cache-dtype DTYPE` | `auto` | KV cache dtype; accepted values are per model |
| `--disable-radix-cache` | off | Disable prefix caching; `--cache-policy radix\|none` is an alias |
| `--mamba-full-memory-ratio F` | 0.9 | Recurrent-state to KV memory ratio for hybrid models |
| `--max-mamba-cache-size N` | from memory | Recurrent-state slots for hybrid models |
| `--mamba-radix-cache-strategy NAME` | `auto` | Recurrent-state radix strategy (`--mamba-scheduler-strategy` is an alias) |
| `--mamba-track-interval N` | 256 | Decode tokens between recurrent checkpoints; a positive multiple of 64 |
| `--hybrid-cache-checkpoints-level 2\|3` | 2 | `2`: recurrent checkpoints at forks and ends; `3`: at every chunk and tracking boundary |
| `--swa-full-tokens-ratio F` | per model | Sliding-window pool ratio, for models whose pools support it |
| `--engram-config JSON` | per model | Engram table placement for DeepSeek V4.1 |

### Scheduling

| Flag | Default | Meaning |
|---|---|---|
| `--schedule-policy NAME` | `fcfs` | `fcfs`, `lpm`, `random`, `dfs-weight`, `lof`, `routing-key` or `hrrn`; `priority` is rejected |
| `--enable-priority-scheduling` | off | Request priorities, with `fcfs` or `lof` |
| `--disable-priority-preemption`, `--schedule-low-priority-values-first`, `--priority-scheduling-preemption-threshold N` (10), `--default-priority-value N` (unset) | off | Priority scheduling controls |
| `--retraction-policy length\|priority` | `length` | Which requests retract under memory pressure |
| `--prefill-max-requests N` | unset | Requests admitted per prefill step |
| `--schedule-conservativeness F` | 1.0 | Admission conservativeness |
| `--disable-overlap-schedule` | off | Use the non-overlapped scheduler loop |
| `--prefill-decode-interval N` | 0 | Decode rounds between prefill batches; see [streaming pauses](#streaming-pauses) |
| `--enable-exact-chunk-fill` | off | Charge prefill budgets each extend's raw length, not its page-rounded length |
| `--disable-overlap-after-prefill` | off | Return a prefill batch's first tokens before launching the next batch |
| `--enable-prefill-delayer`, `--disable-prefill-delayer` | off | Hold back a prefill that only some attention-DP ranks could run, so the ranks prefill together |
| `--prefill-delayer-max-delay-passes N` | 30 | Scheduling passes a prefill is held back at most |
| `--prefill-delayer-max-wait-ms F` | unset | Milliseconds a prefill is held back at most, except by the queue trigger |
| `--prefill-delayer-lone-wait-ms F` | unset | A shorter such cap while only one rank could prefill |
| `--prefill-delayer-token-usage-low-watermark F` | unset | A prefillable rank using less than this fraction of its token pool releases the prefill at once |
| `--prefill-delayer-queue-min-ratio F`, `--prefill-delayer-max-delay-ms F` (5000) | unset | Opt in to the queue trigger and cap its delay |
| `--enable-mixed-chunk` | off | Let a decode batch carry a prefill chunk, where the model supports it |
| `--num-continuous-decode-steps N` | 1 | Accepted; unused |

**Chunking.** Exact chunk fill counts actual prompt tokens against the
step budget. KV reservations and chunk boundaries still use whole pages.
Returning prefill results early applies only to batches that produce tokens
and is incompatible with attention DP.

**Prefill delay.** Use `--enable-prefill-delayer` only with speculation and
attention DP. It lets shards start prefill together. Chunks already in
progress continue. The scheduler can also wait for enough free slots to
fit a recent prefill batch.

- Set a wall-clock limit as well as a pass limit to bound waits during
  long decode steps. The first pass after the deadline releases prefill.
- Set a low watermark to release prefill immediately on lightly used ranks.
- The optional queue trigger waits for a fraction of the running request
  count, capped at one prefill batch. It uses the pass limit and its own
  `--prefill-delayer-max-delay-ms` deadline.
- `--prefill-delayer-lone-wait-ms` sets a shorter wall-clock limit that
  applies while only one rank could prefill. It counts from the moment the
  server last handed a request to the scheduler, and does not run out while
  the server is still reading or tokenizing one.

`SGLANG_INIT_NEW_TOKEN_RATIO*` and `SGLANG_RETRACT_DECODE_STEPS` are not
supported; startup fails while they are set.

### CUDA graphs and communication

| Flag | Default | Meaning |
|---|---|---|
| `--disable-cuda-graph` | off | Disable decode and prefill graphs |
| `--disable-decode-cuda-graph`, `--disable-prefill-cuda-graph` | off | Disable one phase |
| `--cuda-graph-backend-prefill breakable\|disabled` | per model | Prefill graph backend; `full` is not implemented and is rejected |
| `--cuda-graph-bs-decode N [N ...]` | GPU-memory tier | Explicit decode buckets (`--cuda-graph-batch-sizes CSV` is an alias) |
| `--cuda-graph-bs-prefill N [N ...]` | per-rank chunk and attention backend | Explicit aggregate-token capture sizes for prefill. The list takes precedence over the prefill graph size cap. |
| `--cuda-graph-max-bs-decode N`, `--cuda-graph-max-bs-prefill N` | unset (see below) | Largest decode or prefill bucket before list generation |
| `--disable-cuda-graph-padding` | off | Generated decode lists become every size 1..max |
| `--disable-custom-all-reduce` | off | Disable CustomAllReduceV2 |
| `--enforce-disable-flashinfer-allreduce-fusion` | off | Disable FlashInfer all-reduce fusion |
| `--enable-torch-symm-mem` | off | Try the torch symmetric-memory all-reduce before NCCL |

**Decode.** By default, GPU memory sets the largest bucket and an explicit
`--max-running-requests` caps it. Buckets must be positive. The final pool
size replaces any larger buckets. Batches above the largest bucket run
eagerly. Choose either an explicit list or `--disable-cuda-graph-padding`.

**Prefill.** The default maximum follows the chunk size, capped at 8,192
for MLA and by any explicit `--max-total-tokens`. Buckets include kernel
size boundaries. Above the all-reduce limit logged at startup, replay
requires an exact fit. DeepSeek V4.1 needs an explicit or catalog backend
to enable prefill graphs.

**Communication.** FlashInfer fusion needs enough workspace on every rank.
If the package lacks CustomAllReduceV2 support for a peer-accessible TP2
group or a fully NVLinked TP4, TP6 or TP8 group, use
`--disable-custom-all-reduce`. Multicast requires symmetric memory.
GLM rejects `--enable-torch-symm-mem`. Deterministic inference disables it
at TP greater than one. See [collective selection](ARCHITECTURE.md#collectives).

### Kernels and backends

Accepted values are per model and are listed in each model section.

| Flag | Meaning |
|---|---|
| `--attention-backend`, `--prefill-attention-backend`, `--decode-attention-backend` | Full-attention backend, for both phases or one |
| `--linear-attn-backend`, `--linear-attn-decode-backend`, `--linear-attn-prefill-backend`, `--linear-attn-verify-backend` | Linear-attention (GDN or KDA) backend; per-mode values override the base, unset verify follows decode |
| `--mamba-ssm-dtype` | Recurrent-state dtype (`float32`) |
| `--moe-runner-backend`, `--speculative-moe-runner-backend` | MoE runner for the target and the draft; an unset draft value follows the target |
| `--moe-layout-prefill-switch-tokens N` | With `humming_adaptive` experts, prompt tokens prefilled since the last decode step before a prefill moves the experts to its preferred layout (`65536`; `0` moves them every time) |
| `--fp4-gemm-backend`, `--fp8-gemm-backend`, `--bf16-gemm-backend` | Dense GEMM backends (`--fp8-gemm-backend`: `auto`, `deep_gemm`, `flashinfer_cutedsl`, for DeepSeek V4.1 block-FP8 linears; `--bf16-gemm-backend`: `auto`, `torch`, `cutedsl`; `auto` also runs the package BF16 GEMM modules the tuning table records as bit-identical to F.linear for a shape, `torch` never does) |
| `--quantization` | Quantization method override |
| `--sampling-backend` | `flashinfer` or `pytorch` |
| `--grammar-backend` | `xgrammar` |
| `--enable-deterministic-inference` | Batch-invariant mode, where the model supports it |
| `--enable-fused-hc-up-mix` | Qwen4Exp combines the up projection, sigmoid gate and stream mean above 16 rows. Disable with `--disable-fused-hc-up-mix`. |
| `--enable-fused-hc-combine-gate` | Qwen4Exp fuses hyperconnection combine and normalization, including the next gate above 512 rows. Disable with `--disable-fused-hc-combine-gate`. |
| `--enable-split-k-qsa-decode` | Qwen4Exp uses split-K Triton attention for decode and verify. Deterministic inference drops this default and rejects an explicit opt-in. Use `--disable-split-k-qsa-decode` for FlashAttention-4. |
| `--mm-attention-backend` | Vision attention: `auto`, `fa3`, `fa4` or `triton_attn` |

`--moe-a2a-backend` and `--speculative-moe-a2a-backend` accept only `none`.

### Chat and sampling defaults

| Flag | Default | Meaning |
|---|---|---|
| `--reasoning-parser NAME` | `auto` | `deepseek-v4`, `deepseek-v41`, `glm45`, `dots`, `qwen3`, `qwen3-thinking`, `minimax`, `nanbeige`, `interns1`, `auto` or `none` |
| `--tool-call-parser NAME` | `auto` | `deepseekv4`, `deepseekv41`, `glm47`, `glm45` (also `glm`), `qwen3_coder`, `auto` or `none` |
| `--chat-template FILE.jinja` | checkpoint template | Chat template file; otherwise the checkpoint template is rendered with the built-in Jinja subset |
| `--default-chat-template-kwargs JSON` | unset | Template defaults; a request's `chat_template_kwargs` override individual keys |
| `--sampling-defaults model\|openai` | `model` | `model` applies `generation_config.json`'s temperature, top_k and top_p to chat requests |
| `--random-seed N` | random | Sampling seed |

Check `chat_parsers` in `/server_info` for the selected parsers and their
source. Detection uses the chat template, the architecture if there is no
template, and the tokenizer's `response_template`.

| Model | Reasoning parser | Tool parser |
|---|---|---|
| DeepSeek V4.1 | `deepseek-v41` | `deepseekv41` |
| Qwen3.5 and Qwen3.8 | `qwen3` | `qwen3_coder` |
| GLM-5.3 | `glm45` | `glm47` |

If detection finds no match, the parser stays off. An unsupported match
produces a warning when the flag is omitted and a startup error with
explicit `auto`. For raw output, pass `--reasoning-parser none --tool-call-parser none`.
Keep the DeepSeek parsers paired.

With `glm47`, a request whose tools are all non-strict is constrained by a
grammar over the whole turn: reasoning up to `</think>`, text without the
format's control tokens, then calls to the given tools whose argument names
and value types follow each tool's schema (at least one call for a required
or named `tool_choice`). Strict tools use the format's structural tag
instead. Without a tool parser, or with `glm45`, which has no structural
tag, a required or named `tool_choice` constrains generation to a JSON array
of calls, which is returned as raw content (also when streaming).

## Model and GPU defaults

**Explicit flags win**, including aliases. The server reads
`model_defaults/*.json` next to the packages, selects the most specific
matching entry and logs the applied values. Check `model_defaults.applied`
in `/server_info` to see what changed.

| To do this | Use |
|---|---|
| Keep generic and model adapter defaults only | `--disable-model-defaults` |
| Load your own [catalog](../configs/model_defaults/README.md) | `--model-defaults-dir DIR` |
| Turn off a default draft | `--speculative-algorithm none` |

A launch layout can fill in tensor parallelism (TP), attention data
parallelism (DP), expert parallelism (EP) and the DP language model head.
It matches visible GPUs starting at `--base-gpu-id`. Each explicit layout
flag overrides its own value. Dependent defaults apply only if the resulting
layout still supports them.

For example, `--attn-dp-size 1` on eight matching H100s keeps DeepSeek
V4.1 at TP8 but turns off attention DP. The server logs `not applied` for
incompatible catalog settings, such as a draft or prefill graph backend.
Explicitly requesting an incompatible combination can fail startup.

The catalog rejects tied matches, invalid values and unknown or forbidden
keys. See the [resolution order](ARCHITECTURE.md#model-and-gpu-defaults)
and the model sections for exact limits.

## Qwen3.5

Qwen3.8-27B uses the Qwen3.5 architecture (`Qwen3_5ForConditionalGeneration`
or `Qwen3_5ForCausalLM`). Use a checkpoint with a vision tower for
[images and video](#images-and-video).

BF16 Qwen3.8-27B on two H100s:

```bash
CUDA_VISIBLE_DEVICES=0,1 CUDA_DISABLE_PTX_JIT=1 \
./build-release-sm90/qvac_grid_server \
  --model /path/to/Qwen3.8-27B \
  --artifacts ./build-release-sm90/artifacts \
  --tp-size 2 --port 30000
```

The [BF16 H100 profiles](../configs/model_defaults/qwen3_5.json) enable
NEXTN with ReplaySSM for TP1 and TP2. They set `--mamba-full-memory-ratio 2.5`.
TP1 uses a 0.90 memory fraction. TP2 caps KV at 262,144 tokens.
Use `--speculative-algorithm none` for plain decoding or
`--speculative-adaptive` for adaptive steps.

For NVFP4, choose the [build directory](BUILD.md#2-kernels-and-server)
for your GPU. This example uses one RTX 5090.

```bash
BUILD=./build-release-sm120
CUDA_DISABLE_PTX_JIT=1 "$BUILD/qvac_grid_server" \
  --model /path/to/Qwen3.8-27B-NVFP4 \
  --artifacts "$BUILD/artifacts" --tp-size 1 --port 30000
```

All four NVFP4 profiles use FP8 KV and NEXTN. The context includes four
reserved NEXTN positions. The KV pool limits how many long requests fit
at once.

| GPU | TP | Context | Concurrent requests | Static memory fraction |
|---|---|---|---|---|
| RTX 5090 | 1 | 180,224 | 1 | 0.915 |
| RTX 5090 | 2 | 262,144 | 4 | 0.92 |
| DGX Spark (GB10) | 1 | 262,144 | 4 | 0.799 |
| H100 80GB HBM3 | 1 | 262,144 | 4 | 0.94 |

The RTX 5090 profiles disable prefill graphs. On H100, the MLP and LM head use Marlin W4A16 and the FP8 projections use
FlashInfer. Other SM90 GPUs need their own [autotune tables](../kernels/BUILD.md#per-gpu-autotune-tables).

### Defaults

Unless overridden by a profile, the server uses the checkpoint's context
and KV dtype, page size 1, `extra_buffer` recurrent caching and a tracking
interval of 256. It selects FA3 on H100, Triton for linear decode and verify,
and FlashInfer GDN prefill when supported.

The GPU memory tier sets the prefill chunk (8,192 on GB10 or 4,096 on a
32 GB GPU). After loading weights, the server sizes KV, recurrent state
and draft scratch together. The recurrent pool limits the request count
to `slots // 5`. Decode graph buckets follow that limit.

### Accepted values

| Flag | Accepted |
|---|---|
| `--kv-cache-dtype` | `auto`, `fp8_e4m3` |
| `--page-size` | `1` |
| `--attention-backend` | `auto`, `flashinfer`, `triton`, `fa3` |
| `--prefill-attention-backend`, `--decode-attention-backend` | `flashinfer`, `triton`, `fa3` per phase |
| `--linear-attn-backend`, `--linear-attn-decode-backend`, `--linear-attn-prefill-backend`, `--linear-attn-verify-backend` | `triton`, `flashinfer`; draft trees verify with Triton, and FlashInfer verify needs a FlashInfer decode or prefill kernel |
| `--mamba-ssm-dtype` | `float32` |
| `--mamba-radix-cache-strategy` | `auto`, `extra_buffer`, `no_buffer` (page size 1, non-overlap scheduling); `auto` picks `extra_buffer` with overlap scheduling and the Triton linear-attention backend, else `no_buffer`, which turns overlap off; `extra_buffer_lazy` is rejected |
| `--max-mamba-cache-size` | any size; `--max-running-requests` is then capped to `size // 5` (`size` without the radix cache) |
| `--enable-linear-replayssm-spec`, `--linear-replayssm-cache-len N` | off / 16; see [ReplaySSM](#replayssm-verify) |
| `--fp4-gemm-backend` | `auto`, `marlin`, `flashinfer_cutlass`; `auto` selects Marlin W4A16 on H100 and the FlashInfer CUTLASS FP4 GEMM on RTX 5090 and DGX Spark (GB10), and each package carries only its GPU's backend |
| `--quantization` | `modelopt_mixed` |
| `--sampling-backend` | `flashinfer`, `pytorch` |
| `--tp-size` | any size that divides the checkpoint's head counts and MLP width |
| `--enable-deterministic-inference` | yes |
| `--enable-mixed-chunk` | rejected; with EAGLE or NEXTN speculative decoding it is turned off instead |

Speculative decoding needs `flashinfer` or `fa3` for both attention phases,
and `fa3` supports only top-k 1.

`--kv-cache-dtype fp8_e4m3` stores the target's KV and the NEXTN draft's KV
as FP8 E4M3 for any checkpoint. The K/V scales come from a
checkpoint that quantizes its KV cache, and are 1.0 otherwise (for example
`nvidia/Qwen3.8-27B-NVFP4`, whose ModelOpt config has no KV quantization).
Pool sizes follow the FP8 element size for both. With `auto`, the target
uses the checkpoint's KV quantization (FP8 or BF16), and the unquantized MTP
layer uses BF16 draft KV.

With NEXTN, the KV token budget left by `--mem-fraction-static` buys target
KV only when the checkpoint's own MTP head runs without
`--speculative-draft-model-path` (Qwen3.5 configs have no
`num_nextn_predict_layers`). The draft pool holds the same number of tokens
and is allocated on top, from the memory the fraction leaves free. Passing
the checkpoint as `--speculative-draft-model-path` counts the MTP layer in
the budget instead, so the pool holds fewer tokens.

`--enable-deterministic-inference` selects batch-invariant mode:
batch-invariant BF16 GEMMs, seeded PyTorch sampling and seeded MTP verify,
with optimized all-reduces and FlashInfer prefix caching off. Unset
attention resolves to `fa3` below SM100 and `flashinfer` from SM100.

### Vision on SM12x

SM12x defaults vision attention to `triton_attn`; `--mm-attention-backend`
overrides it, and FA3 is rejected on Blackwell. The visual processor accepts
quantized language checkpoints; the vision tower stays unquantized. A
`language_model_only` checkpoint disables the processor and uses scalar
rotary positions and ragged FlashInfer prefill with a paged-prefix LSE
merge.

## Qwen4Exp (Qwen3.8-Flash-Next)

Two H100s:

```bash
CUDA_VISIBLE_DEVICES=0,1 CUDA_DISABLE_PTX_JIT=1 \
./build-release-sm90/qvac_grid_server \
  --model /path/to/Qwen3.8-Flash-Next-FP8 \
  --artifacts ./build-release-sm90/artifacts \
  --tp-size 2 --ep-size 2 --port 30000
```

Set `--ep-size` equal to `--tp-size`. For four H100s, use
`--tp-size 4 --ep-size 4` and expose all four devices. For ModelOpt mixed
NVFP4, point `--model` at your local copy of `nvidia/Qwen3.8-Flash-Next-NVFP4`.

| [TP2 profile](../configs/model_defaults/qwen4_exp.json) | Context limit | Static memory fraction | Recurrent/KV ratio |
|---|---|---|---|
| FP8 | 131,072 | 0.88 | 2.0 |
| NVFP4 | 131,072 | 0.82 | 2.0 |

Both H100 80GB TP2 profiles enable fused hyperconnection kernels.
NVFP4 also enables split-K QSA decode and uses Humming W4A16 for routed
experts. To use Marlin, pass `--moe-runner-backend marlin`. The block-FP8
MTP draft uses `--speculative-moe-runner-backend triton`. The NVFP4
fraction leaves room for the resident vision tower, eager image prefills
and the image processor on the base GPU; a text-only launch can pass
`--language-model-only` with its own `--mem-fraction-static`.

QSA rejects the checkpoint's 262,144-token context. Use 64-token pages
and `extra_buffer`. The smallest free-memory reading across ranks determines
pool sizes. Each request uses five recurrent slots with radix caching or
overlap, otherwise one. An 80 GB GPU defaults to 8,192-token chunks.
The PLE n-gram table uses pinned host memory.

- **Speculation is opt-in.** NEXTN or EAGLE requires compatible MTP weights,
  top-k 1 and one more draft token than steps. The current checkpoint allows
  1–3 steps. Trees, adaptive steps, DSpark and NGRAM are unsupported.
  [DFLASH](#dflash) requires the Qwen3.8-Flash-Next-DFlash2 draft and width 4.
- **Backends.** `--attention-backend fa3` selects QSA. Linear attention
  accepts `triton` or `flashinfer`. Deterministic inference requires Triton
  prefill and uses fixed kernel choices. Torch symmetric memory is unvalidated.
- **Scheduling.** Target and MTP draft support breakable prefill and decode
  graphs. Mixed chunks require speculation to be off. For attention DP,
  [disable prefill graphs](#attention-data-parallelism).
- **Images.** A checkpoint that declares a `vision_config` serves
  [images](#images-and-video) on TP, plain and with NEXTN. The
  vision tower loads sharded over the TP group before cache sizing, and the
  [startup warmup](#startup-warmup) sends an image request before readiness.
  `--mm-attention-backend` selects the tower's attention (`fa3` on H100).
  Image prefills run eagerly. Attention DP and DFLASH reject image requests.
  `--language-model-only` serves text only: no tower or image processor,
  and the pool is sized as for a text checkpoint.

## DeepSeek V4.1 Flash

Eight H100 80GB GPUs, package `sm90/deepseek_v41_tp8`:

```bash
CUDA_DISABLE_PTX_JIT=1 ./build-release-sm90/qvac_grid_server \
  --model /path/to/DeepSeek-V4.1-Flash \
  --artifacts ./build-release-sm90/artifacts
```

On eight H100 80GB HBM3 GPUs the [catalog](../configs/model_defaults/deepseek_v41.json)
selects TP8, attention DP8, a sharded LM head, EP8 and DSpark. MXFP4 and
NVFP4 both default to a **1,048,576-token context** and use CPU Engram,
FP8 E4M3 KV and adaptive Humming experts.

| H100 layout | Context | `--max-running-requests` | KV tokens per shard | Chunk per shard | Memory fraction |
|---|---|---|---|---|---|
| MXFP4, DP8 | 1,048,576 | 90 | 11,249,920 | 8,192 | 0.95 |
| NVFP4, DP8 | 1,048,576 | 80 | 9,999,872 | 8,192 | 0.95 |
| Either format, plain TP8 | 524,288 | 64 | 10,617,088 | 4,096 | 0.874 |

NVFP4 experts use more GPU memory, leaving less room for the KV cache.
The [DP split](#attention-data-parallelism) rounds down, giving NVFP4
10 request slots per shard (80 total) and MXFP4 11 (88 total). Long
requests share the shard's KV pool and can queue before all slots fill.

- Use `--attn-dp-size 1` for plain TP8 with [adaptive DSpark](#adaptive-dspark-widths),
  breakable prefill graphs and early prefill results.
- The DP8 profile overlaps two batches at per-shard chunks of 4,096 or
  8,192 tokens. Changing the expert layout can affect memory limits.
- Humming needs the pinned `humming-kernels` release in the sidecar.
  Use `--moe-runner-backend marlin` for Marlin. If you disable model
  defaults, set TP8, backend, placement and pool limits explicitly.
  Generic sizing exceeds the H100 memory budget.
- `--engram-config` accepts `cpu` or `gpu` placement. Lookup options include
  `auto`, `all_reduce`, `peer_read` (GPU only), `all_to_all` and
  `reduce_scatter` (last two require attention DP).
- `--disable-fused-indexer-prefill` selects the ATen scorer. Bounded SWA
  replay defaults off when attention DP and attention TP both exceed 1.

### Chat and images

Thinking is on by default. To turn it off for one request, set
`chat_template_kwargs.thinking` to `false`, `reasoning_effort` to `"none"`
or `reasoning.enabled` to `false`. The `thinking` key overrides its alias
`enable_thinking`. Set `SGLANG_DEFAULT_THINKING=false` to change the server
default. See [chat parsers](#chat-and-sampling-defaults) for raw output.

For [images](ARCHITECTURE.md#deepseek-v41-images), use a checkpoint with
vision weights and keep `--image-processor-backend auto`, including with
DSpark. The server rejects `torchvision` for this model.

### B300

Build the [SM103 packages](../kernels/BUILD.md#deepseek-v41-sm103-package)
with the [B300 toolchain](BUILD.md#docker-image). The server selects
`deepseek_v41_tp4` or `deepseek_v41_tp8` according to the visible devices.

```bash
CUDA_DISABLE_PTX_JIT=1 ./build-release-sm103/qvac_grid_server \
  --model /path/to/DeepSeek-V4.1-Flash \
  --artifacts ./build-release-sm103/artifacts --port 30000
```

| Visible B300s | Automatic layout | Running requests | Memory fraction |
|---|---|---|---|
| 4 | TP4 | 128 | 0.90 |
| 8 | TP8, attention DP8, EP8, sharded LM head | 256 | 0.72 |

Both layouts support images, use TRT-LLM MXFP4 or NVFP4 experts, and
enable DSpark, a 524,288-token context and exact 8,192-token chunks per
shard. Vision attention uses FlashAttention-4 through the sidecar.

On eight GPUs the prefill delayer holds a prefill up to 60 ms, 2 ms for a
lone request, so the attention-DP shards prefill together.

For a single user on eight GPUs, try plain TP8 with `--attn-dp-size 1`.
Breakable prefill graphs and early prefill results apply only without
attention DP. For other visible counts, choose `--tp-size 4` or
`--tp-size 8` explicitly and expose at least that many GPUs.

### Adaptive DSpark widths

On H100 TP8 without attention DP (`--attn-dp-size 1`) the catalog selects
cost-adaptive DSpark
(`--speculative-adaptive --speculative-adaptive-policy cost` with the
packaged `v41-tp8-drafts.json`). Decode buckets below 16 use five drafts,
buckets 16 and 24 allow two, three or five, and buckets of 32 or more allow
two or three. The controller picks among those widths from measured round
times and observed acceptance.

- Pass `--speculative-num-draft-tokens 6` (five drafts plus the anchor) for
  fixed-width DSpark with the other catalog values.
- An explicit `--speculative-adaptive-config FILE.json` replaces the
  packaged widths.
- Attention DP, disabled decode graphs, disabled graph padding or a graph
  maximum below the request capacity omit the adaptive settings.
- `--speculative-algorithm none` gives plain serving.

## GLM-5.3-Flash

For four or eight H100 80GB GPUs, supply the target and external DFlash2
draft directories. Both layouts use `sm90/glm5_next`.

```bash
CUDA_DISABLE_PTX_JIT=1 ./build-release-sm90/qvac_grid_server \
  --model /path/to/GLM-5.3-Flash-NVFP4 \
  --speculative-draft-model-path /path/to/GLM-5.3-Flash-DFlash2 \
  --artifacts ./build-release-sm90/artifacts
```

The [H100 profiles](../configs/model_defaults/glm5_next.json) use full
attention DP, DFlash2 width 8, FP8 E4M3 target and draft KV, and no prefix
cache. Both capture prefill graphs up to 1,024 tokens.

| H100s | Layout | Prefill tokens per worker | KV tokens per worker | Recurrent slots total |
|---|---|---|---|---|
| 4 | DP4, EP4 | 1,024 | 819,200 | 16 |
| 8 | DP8, EP8 | 4,096 | 1,572,864 | 48 |

- Use `--ep-size 1` for tensor-parallel routed experts or
  `--moe-runner-backend marlin` to replace Humming. Dense FP4 layers use Marlin.
- For NEXTN, use at least two steps and top-k 1. For images, use NEXTN
  or omit the draft path and pass `--speculative-algorithm none`.
  DFLASH does not support image inputs. GLM rejects video.

For four or eight B300s, use `sm103/glm5_next`, built with the
[B300 toolchain](BUILD.md#docker-image), with the NVFP4 or the block-FP8
checkpoint (`GLM-5.3-Flash`) and the same two paths. The catalog selects:

| Setting | Value |
|---|---|
| Layout | Attention DP and EP over all four or eight GPUs, one full LM head per rank |
| Speculation | DFLASH, with [ReplaySSM](#replayssm-verify) KDA verify |
| Prefill tokens per worker | 8,192 |
| Running requests | 128 |
| Context | 262,144 |
| KV tokens per worker | 4,000,000 |
| Prefix cache | off |
| Prefill delayer | on, 60 ms, 2 ms for a lone request |

- B300 uses TRT-LLM DSA and MoE, CuTe DSL NVFP4 layers and `nv_cutedsl` KDA
  verify. The block-FP8 checkpoint runs only there, on the TRT-LLM experts.
- For two B300s, use `--tp-size 2` and
  `--mamba-radix-cache-strategy extra_buffer`.

| Flag | Accepted |
|---|---|
| `--kv-cache-dtype` | `auto`, `bf16`, `bfloat16`, `fp8_e4m3` |
| `--attention-backend`, `--prefill-attention-backend`, `--decode-attention-backend` | `dsa` |
| `--linear-attn-prefill-backend` | `triton`, `flashinfer` (FlashInfer needs the checkpoint's safe-gate lower bound) |
| `--linear-attn-decode-backend` | `triton` |
| `--linear-attn-verify-backend` | `triton`, `nv_cutedsl` |
| `--fp4-gemm-backend` | `marlin`, `flashinfer_cutedsl` |
| `--moe-runner-backend` | `humming`, `marlin`, `flashinfer_trtllm` |
| `--quantization` | `modelopt_fp4`, `fp8` (B300) |
| `--sampling-backend` | `flashinfer`, `pytorch` |
| `--ep-size` | Defaults to 4 or 8 in the corresponding attention DP profile. Use 1 for tensor-parallel routed experts. Values above 1 require attention DP. |
| `--enable-deterministic-inference`, `--enable-mixed-chunk`, `--enable-torch-symm-mem`, `--enforce-disable-flashinfer-allreduce-fusion` | rejected |

## GLM-5.3

For eight B300 GPUs, with the block-FP8 checkpoint (`GLM-5.3`) or the
ModelOpt one with NVFP4 routed experts (`GLM-5.3-NVFP4`). Both use
`sm103/glm_moe_dsa`, built with the [B300 toolchain](BUILD.md#docker-image).

```bash
CUDA_DISABLE_PTX_JIT=1 ./build-release-sm103/qvac_grid_server \
  --model /path/to/GLM-5.3 \
  --artifacts ./build-release-sm103/artifacts --port 30000
```

With eight visible B300s the [catalog](../configs/model_defaults/glm_moe_dsa.json)
selects:

| Setting | Value |
|---|---|
| Layout | TP8, attention DP8, EP8, one full LM head per rank |
| Speculation | NEXTN, six steps, top-k 1 |
| Prefill tokens per shard | 8,192 |
| Running requests | 256 |
| Context | 524,288 |
| Memory fraction | 0.71 |
| Prefill delayer | on, 10 ms |

- For other GPU counts pass `--tp-size` (4 or 8), and `--attn-dp-size`,
  `--ep-size` and `--enable-dp-lm-head` as needed. `--ep-size` divides the
  TP size and the routed expert count, with or without attention DP.
- Prefill runs eagerly: the catalog passes `--disable-prefill-cuda-graph`,
  and with `--disable-model-defaults` you pass it yourself.
- With NEXTN, `--speculative-num-draft-tokens` is the step count plus one.
  With `--enable-dp-lm-head` the draft proposes from a block-FP8 copy of the
  LM head, about 0.9 GiB per rank; the target verifies with its BF16 head.
- `--reasoning-parser glm45` separates the reasoning text.

| Flag | Accepted |
|---|---|
| `--kv-cache-dtype` | `auto` (FP8 E4M3 on B300), `bf16`, `bfloat16`, `fp8_e4m3` |
| `--attention-backend`, `--prefill-attention-backend`, `--decode-attention-backend` | `dsa` |
| `--moe-runner-backend` | `flashinfer_trtllm` |
| `--fp8-gemm-backend` | `deep_gemm` |
| `--page-size` | 64 |
| `--sampling-backend` | `flashinfer`, `pytorch` |
| `--speculative-algorithm` | `NEXTN`, `EAGLE`, `none` |
| `--enable-deterministic-inference`, `--enable-mixed-chunk`, prefill CUDA graphs | rejected |

## Speculative decoding

`--speculative-algorithm` is case-insensitive. If you omit it, the
[model catalog](#model-and-gpu-defaults) may enable a draft. Pass
`--speculative-algorithm none` to force target-only decoding.

| Algorithm | Draft | Models |
|---|---|---|
| `NEXTN` / `EAGLE` | The checkpoint's MTP layer | Qwen3.5, Qwen4Exp, GLM-5.3-Flash, GLM-5.3 |
| `DSPARK` | The checkpoint's DSpark head | DeepSeek V4.1 |
| `DFLASH` | An external block-diffusion draft (`--speculative-draft-model-path`) | Qwen3.5, GLM-5.3-Flash, Qwen4Exp |
| `NGRAM` | Prompt and corpus n-grams | Qwen3.5 |

Other combinations are rejected at startup. `--speculative-draft-model-path`
names an external draft only for DFLASH; with NEXTN, EAGLE or DSpark it must
be the target checkpoint itself.

### NEXTN and EAGLE

Steps, top-k and draft tokens default to 3, 1 and 4, and
`--max-running-requests` to 48 when unset. With top-k 1 the draft-token
count is steps plus one. Qwen3.5 also accepts draft trees (top-k above 1)
with 2 to 1024 draft tokens, at most the root plus
`topk + (steps - 1) * topk^2` candidates. Mixed chunks are turned off.

Finished requests report `spec_verify_ct`, `spec_accept_length`,
`spec_accept_rate`, the draft counts and the accepted-draft histogram in
`meta_info`; the server logs `accept len` every 40 rounds. Greedy, sampled,
logprob, penalty, `logit_bias`, `min_new_tokens` and grammar requests are
served. Min-p is not applied in the verify step.

### Adaptive steps

`--speculative-adaptive` varies the number of drafts by batch size.
Use the built-in candidates or pass `--speculative-adaptive-config FILE.json`.
The server captures graphs for each candidate and sizes pools for the widest.

| Model | Algorithm | Policy |
|---|---|---|
| Qwen3.5 | Linear EAGLE or NEXTN | Acceptance by default. `--speculative-adaptive-policy cost` requires `--enable-deterministic-inference`. |
| DeepSeek V4.1 | DSpark | Cost only. Requires decode graphs and positive draft widths. |

The [cost policy](ARCHITECTURE.md#adaptive-speculation) combines observed
acceptance with measured round times. Attention DP or top-k above 1
selects static steps with a warning. DFLASH rejects adaptive steps.

### DSpark

The default verify width is the checkpoint's `dspark_block_size` plus one.
Override it with `--speculative-num-draft-tokens`. Steps and top-k are fixed
at 1. See [adaptive widths](#adaptive-dspark-widths) for H100 TP8 without
attention DP.

### DFLASH

DFLASH runs an external block-diffusion draft. There is no `DFLASH2`
algorithm value: the draft checkpoint decides between DFlash and DFlash2.
Components: [ARCHITECTURE](ARCHITECTURE.md#dflash2-target-component-map).

```bash
CUDA_VISIBLE_DEVICES=0 CUDA_DISABLE_PTX_JIT=1 \
./build-release-sm90/qvac_grid_server \
  --model /path/to/Qwen3.8-27B --artifacts ./build-release-sm90/artifacts \
  --speculative-algorithm DFLASH \
  --speculative-draft-model-path /path/to/Qwen3.8-27B-DFlash2 \
  --speculative-num-draft-tokens 8 --speculative-draft-attention-backend fa3 \
  --mem-fraction-static 0.93 --max-mamba-cache-size 16 --max-running-requests 8
```

On an 80 GB H100 the BF16 target, the draft and the per-step recurrent
verify snapshots need memory flags like the ones above.

- **Block size.** From `--speculative-num-draft-tokens` or
  `--speculative-dflash-block-size` (they must match), else the draft
  config, else 16. Steps and top-k are forced to 1, and
  `--max-running-requests` defaults to 48.
- **Draft attention.** `--speculative-draft-attention-backend`, else the
  target prefill backend, else `flashinfer`. The draft implements `fa3` and
  `flashinfer` and rejects others at startup. The target may use
  `--attention-backend fa3` or `flashinfer`.
- **Draft KV dtype.** `--speculative-draft-kv-cache-dtype` (`auto`,
  `fp8_e5m2`, `fp8_e4m3`, `bf16`, `bfloat16`), else `--kv-cache-dtype`. The
  FA3 draft accepts BF16 and E4M3, and inherits the target flag unless
  overridden. Use `--speculative-draft-kv-cache-dtype bf16` to pair a BF16
  draft with an FP8 target. A FlashInfer draft requires compute-dtype KV.
- **Other flags.** `--speculative-use-block-verification` is honored.
  `--speculative-draft-window-size` (compact draft cache) is rejected. The
  draft KV ring is not implemented: if the draft qualifies for it, startup
  fails; set `SGLANG_ENABLE_DFLASH_DRAFT_KV_RING=0`.
- **Logprobs.** `return_logprob` and `top_logprobs_num` are returned on
  DFLASH decode steps.
- **Targets.** Qwen3.5 and GLM-5.3-Flash. Qwen4Exp accepts only a block of
  4. DeepSeek V4.1 refuses DFLASH: it has no auxiliary hidden-state
  capture. GLM also serves DFLASH under
  [attention DP](#attention-data-parallelism).

DFLASH-only flags (`--speculative-dflash-block-size`,
`--speculative-draft-window-size`, `--speculative-draft-sink-size`,
`--speculative-use-block-verification`,
`--speculative-use-rejection-sampling`,
`--speculative-draft-attention-backend`,
`--speculative-draft-kv-cache-dtype`) are rejected with other algorithms.

### NGRAM

NGRAM serves Qwen3.5 only and cannot be combined with an MTP or DFLASH
draft. Design: [NGRAM](ARCHITECTURE.md#ngram).

| Flag | Default |
|---|---|
| `--speculative-ngram-min-bfs-breadth N` | 1 |
| `--speculative-ngram-max-bfs-breadth N` | 10 |
| `--speculative-ngram-match-type BFS\|PROB` | `BFS` |
| `--speculative-ngram-max-trie-depth N` | 18 |
| `--speculative-ngram-capacity N` | 10000000 |
| `--speculative-ngram-external-corpus-path FILE.jsonl` | unset |
| `--speculative-ngram-external-sam-budget N` | 0 |
| `--speculative-ngram-external-corpus-max-tokens N` | 10000000 |

Resolution sets draft tokens to 12 when unset, top-k to the maximum
breadth, and steps to draft tokens divided by top-k when unset. Running
requests default to 48 and mixed chunks are turned off. JSONL corpora use
the checkpoint tokenizer without added special tokens, 4096-token
transport chunks and document separators.

Startup rejects NGRAM under attention DP (`--attn-dp-size` above 1); a
top-k (the maximum BFS breadth) above 1 with `--page-size` above 1 on any
`--attention-backend` other than `flashinfer`; and an external corpus path
with a non-positive SAM budget or token limit, or with a SAM budget above
the draft-token count minus 1.

Corpora can also be managed at run time, with optional-admin
[authentication](#authentication):

| Endpoint | Body |
|---|---|
| `POST /add_external_corpus` | `corpus_id` (optional) and either `file_path` or `documents` |
| `POST /remove_external_corpus` | `corpus_id` |
| `GET /list_external_corpora` | none |

A file that exceeds the token limit is rejected; a `documents` array is
truncated at whole documents and the truncation is reported.
Unknown add fields and a missing remove ID return HTTP 400 with a string
`message`. Loading runs in the scheduler's background manager and commits on
the scheduler thread; an add while another load is in progress is rejected.

`ignore_eos` disables token termination, while `min_new_tokens` still masks
EOS and explicit stop-token IDs below the minimum.

### ReplaySSM verify

The BF16 Qwen3.8-27B profiles on H100 enable
[ReplaySSM verification](ARCHITECTURE.md#replayssm-verify) automatically.
Other Qwen profiles leave `--enable-linear-replayssm-spec` off.
Greedy output can change when token scores are nearly tied.

- Use a linear NEXTN or DFLASH chain, a `triton` or `flashinfer` decode
  backend and an FP32 checkpoint state (`--mamba-ssm-dtype float32`).
- Set `--linear-replayssm-cache-len` to a power of two at least as large as
  both 16 and the draft-token count. The default is 16.
- Draft trees and the separate `--enable-linear-replayssm` decode ring are
  unsupported.

GLM-5.3-Flash also supports speculative replay with Triton or `nv_cutedsl` KDA verify.
Each worker reserves the raw input ring and convolution windows for its
effective local request limit plus one discard row. The accepted portion
of each linear verify window updates the FP32 KDA state.

## Hierarchical cache (HiCache)

`--enable-hierarchical-cache` (alias `--enable-hicache`) keeps evicted
prefixes in host memory and optionally on disk. See the [transfer lifecycle](ARCHITECTURE.md#transfer-lifecycle).

| Flag | Default | Meaning |
|---|---|---|
| `--hicache-host-memory-mode` | `cache` | Keep `cache`. The storage controller rejects `buffer_only` at startup. |
| `--hicache-ratio F` | 2.0 | Host pool size relative to the device pool |
| `--hicache-size GB` | 0 | Fixed host pool size, overrides the ratio |
| `--hicache-host-memory-fraction F` | 0.8 | Automatic host sizing, disabled by an explicit ratio or positive size |
| `--hicache-write-policy` | `write_through` | `write_through`, `write_back` or `write_through_selective` |
| `--hicache-io-backend` | `kernel` | `kernel` or `direct` |
| `--hicache-mem-layout` | `page_first` | Host [pool layout](ARCHITECTURE.md#ownership-and-startup) |
| `--hicache-storage-backend` | unset | `file` |
| `--file-storage-path DIR` | unset | File backend directory |
| `--hicache-storage-backend-extra-config JSON` | unset | Backend options, including `file_storage_path` |
| `--hicache-storage-prefetch-policy` | `timeout` | `best_effort`, `wait_complete` or `timeout` |

`--hicache-io-backend direct` resolves `page_first` to `page_first_direct`.
Recurrent-state pools reject `layer_first`.

Supported models:

- **Qwen3.5** (full attention plus recurrent state), with or without
  NEXTN or DFLASH. NEXTN draft layers ride inside the packed target pages;
  DFLASH needs an MHA target pool and carries the draft KV as a separate
  payload on the target's token indices.
- **Qwen4Exp**, plain and with NEXTN.
- **DeepSeek V4.1** (compressed full plus sliding-window pools).
  It needs an explicit `--hicache-ratio` (automatic sizing and
  `--hicache-size` are rejected) and the layouts `layer_first` or
  `page_first` with the `kernel` backend, or `layer_first` or
  `page_first_direct` with `direct`. DSpark draft sliding-window pages ride
  in the sliding-window host pool.
- **GLM-5.3-Flash**, with or without NEXTN; the NEXTN draft's MLA and index
  layers ride inside the primary pages.

With HiCache off the server allocates no host pool and performs no
transfer. Workers must supply complete typed descriptors, and the kernel
package must supply the `sgl_kernel::transfer_kv_*` exports; a missing
descriptor or export fails startup.

### File storage (L3)

Set `--hicache-storage-backend file` at startup. For the storage directory,
the server checks `SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR` first, then
`file_storage_path` in the extra config, then `--file-storage-path`.
Runtime attachment uses only the environment and extra config.

L3 supports MHA, MLA, sliding-window and recurrent pools, including
DeepSeek V4.1 with DSpark. Packed recurrent-state drafts and
`--hicache-storage-key-scheme unified` are unsupported. With speculation
enabled, synthetic kernel warmup skips storage writes.

To attach storage to an idle HiCache server, set `ADMIN` to the configured
`--admin-api-key`. Replace `/data/l3` with the server's storage directory.

```bash
url=http://127.0.0.1:30000/hicache/storage-backend
curl -X PUT "$url" -H "Authorization: Bearer $ADMIN" -H 'Content-Type: application/json' \
  -d '{"hicache_storage_backend":"file","hicache_storage_backend_extra_config_json":"{\"file_storage_path\":\"/data/l3\"}"}'
curl "$url" -H "Authorization: Bearer $ADMIN"
```

`GET /get_hicache_l3_cache_layout` reports the storage layout.
`DELETE /hicache/storage-backend` detaches the backend.
`POST /hicache/storage-backend/clear` clears its stored entries.

### Cache reporting and flush

`/generate` reports `meta_info.cached_tokens_details`: null on a miss,
device and host counts on a hit, plus `storage` and `storage_backend`
(`HiCacheFile`) with an L3 backend.

`/flush_cache` rejects while requests or transfers remain;
`/flush_cache?timeout=60` waits up to that many seconds for the server to
become idle. A flush keeps the CUDA allocator's cached blocks. For
sliding-window pools the next forward clears the mapping in place and
uploads only newly written pages.

## Attention data parallelism

`--attn-dp-size N` splits the `--tp-size` world into N attention shards.
Each shard has its own scheduler, requests, radix cache and pools, while MoE
and dense layers stay tensor parallel. The deprecated
`--dp-size N --enable-dp-attention` spelling resolves to the same layout;
`--dp-size` replicas combined with attention DP are rejected. Design:
[Attention data parallelism](ARCHITECTURE.md#attention-data-parallelism).

| Flag | Meaning |
|---|---|
| `--attn-dp-size N` | Attention shards; must divide `--tp-size` |
| `--enable-dp-lm-head` | Shard the LM head by attention shard |
| `--load-balance-method` | `auto` (`round_robin`), `round_robin`, `follow_bootstrap_room`, `total_requests` or `total_tokens` |
| `--enable-dp-attention-local-control-broadcast` | Broadcast scheduler control messages within each attention shard instead of across the TP group |

Under attention DP:

- `--chunked-prefill-size` becomes per shard (divided by N).
- Explicit `--max-running-requests` and `--max-mamba-cache-size` are
  server-wide: each shard sizes `max(1, n // N)` requests and `n // N`
  state slots.
- `--schedule-conservativeness` is scaled by 0.3, and the memory default
  reserves DP padding.
- Decode CUDA graph buckets align to the attention-TP size.
- A request may carry `routed_dp_rank` (or the deprecated
  `data_parallel_rank`) to pick a shard. Each `/generate` response and
  stream chunk reports the serving shard in `meta_info.dp_rank`.

`--disable-overlap-after-prefill` and
`SGLANG_ENABLE_DP_SPEC_PREFILL_COORDINATION=1` are rejected with attention
DP. Under `--disable-cuda-graph-padding`, a phase runs eagerly when its
largest shard has no matching capture; with padding, a batch larger than the
last explicit bucket also runs eagerly.

| Model | Layouts | Speculation under DP | HiCache under DP |
|---|---|---|---|
| GLM-5.3-Flash | TP4 with DP2 or DP4, TP8 with DP8 | NEXTN (also with HiCache); DFLASH with `--enable-dp-lm-head`, without HiCache | Yes |
| GLM-5.3 | TP8 with DP8 | NEXTN with top-k 1, without HiCache | No |
| DeepSeek V4.1 | TP8 with DP2, DP4 or DP8 | DSpark at attention TP 1 (`--attn-dp-size 8`) with `--enable-dp-lm-head`, without HiCache | No |
| Qwen4Exp | TP2 with DP2, TP4 with DP2 or DP4 | NEXTN with top-k 1, without HiCache | No |

**GLM DFLASH** runs the draft on each shard's attention-TP group.
A full shard can force eager draft execution. Compact verify batches can
change floating-point rounding enough to select a different greedy token.
When sizing KV, allow for a KDA snapshot per verify position and one
discard row per shard. See [ReplaySSM](#replayssm-verify).

- **DeepSeek DSpark** under DP rejects `SGLANG_RAGGED_VERIFY_MODE` other
  than `static`. Prefill CUDA graphs are attention-TP only, so a catalog
  breakable prefill backend is withdrawn under DP.
- **DeepSeek V4.1** `--engram-config` lookup `auto` takes `all_to_all` at
  DP8 unless GPU placement inside one NVLink domain reads peers. At DP8 the
  chunk must split into page-size multiples per shard
  (`--chunked-prefill-size 1024` is rejected; 2048 works).
- **Qwen4Exp** under DP needs `--disable-prefill-cuda-graph` (Qwen4Exp
  attention DP has no prefill-graph path) and rejects
  `SGLANG_USE_ATTN_TP_NGRAM`. An idle shard joins every draft, verify and
  draft-extend exchange, and speculative CUDA graphs replay under DP.
- `--speculative-adaptive` falls back to static steps under DP with a
  warning.
- When a catalog speculative algorithm cannot run with the launch's DP
  flags, the catalog drops it and the server serves without speculation;
  see [model and GPU defaults](#model-and-gpu-defaults).

GLM with DFLASH at TP4, DP2:

```bash
qvac_grid_server --model /path/to/GLM-5.3-Flash-NVFP4 --artifacts /path/to/artifacts \
  --tp-size 4 --attn-dp-size 2 --enable-dp-lm-head \
  --speculative-algorithm DFLASH \
  --speculative-draft-model-path /path/to/GLM-5.3-Flash-DFlash2 \
  --speculative-draft-attention-backend fa3 --kv-cache-dtype bfloat16 \
  --mamba-radix-cache-strategy extra_buffer
```

Qwen4Exp with NEXTN at TP4, DP2:

```bash
qvac_grid_server --model /path/to/Qwen3.8-Flash-Next-FP8 --artifacts /path/to/artifacts \
  --tp-size 4 --ep-size 4 --attn-dp-size 2 --disable-prefill-cuda-graph \
  --speculative-algorithm NEXTN --speculative-num-steps 2 --speculative-eagle-topk 1 \
  --speculative-num-draft-tokens 3
```

## Startup warmup

Before serving, image-capable models send a startup warmup request (a greedy
chat carrying a small image) through the normal processor, resident encoder
and merge and cache path, and wait for it to complete. Its prefix stays in
the radix cache. The warmup then runs one two-token text wave per
running-batch size class (powers of two and their successors, up to
`--max-running-requests`), so batch-size-specialized kernels compile before
readiness. `--skip-server-warmup` turns both off.

## Streaming pauses

With `--prefill-decode-interval N`, new prefills wait for N decode
scheduling rounds after each prefill batch. The default 0 adds no wait. A
positive value gives running streams decode rounds between prefill batches,
at the cost of delaying new requests' first tokens and possibly lowering
aggregate throughput. The control applies to ordinary and speculative
decoding. A running prefill chunk is not interrupted, so the flag reduces
pauses but does not bound the token gap. A round with no runnable decode
still counts, so a lone chunked prompt continues normally. Measure the
tradeoff on the intended workload.

## Images and video

- **Images.** Qwen3.5 (with or without NEXTN), Qwen4Exp (with or without
  NEXTN, on TP without attention DP), GLM-5.3-Flash (with or without NEXTN)
  and DeepSeek V4.1 (with or without DSpark) accept images
  through `/generate` (`image_data`) and chat. Images are sent inline as
  base64 or `data:image/...;base64,` URIs, or as a local path or `file://`
  URI. HTTP(S) image URLs return HTTP 400 ("image URLs are not supported;
  send the image inline as base64 data"). The media-URL policy flags
  (`--allowed-media-domains`, `--media-url-max-file-size-mb`) are accepted
  for compatibility and do not enable network fetching.
- **Video.** Qwen3.5 accepts `/generate` `video_data` and chat `video_url`
  as base64, data URIs or local files. `--mm-process-config
  '{"video":{...}}'` sets video sampling and processor options; video
  checkpoints supply their own processor settings. The deployment
  must set `QVAC_GRID_VIDEO_LIBRARY_MANIFEST` to a JSON file with `core`,
  `custom_ops`, `core_sha256` and `custom_ops_sha256`, locating the native
  torchcodec libraries ([build](BUILD.md#native-video-decoder-foundation));
  without it, or with a hash mismatch, video requests are rejected.
  `--limit-mm-data-per-request '{"video": N}'` limits videos per request.
  Requests with video bypass the preprocessing cache. Video is not
  supported on other models. Design: [video](ARCHITECTURE.md#video).
- **Audio** is rejected, including audio extraction from video.

Other multimodal flags: `--mm-attention-backend`,
`--limit-mm-data-per-request JSON`, `--mm-processor-worker-num N`,
`--mm-io-worker-num N`, `--mm-preprocess-cache-size-mb N`,
`--image-processor-backend auto|torchvision` (`pil` and
`--disable-fast-image-processor` are rejected), `--mm-feature-transport cpu`
(the only implemented transport), `--trust-mm-content-hashes` and
`--enable-multimodal`.

## HTTP API

### Endpoints

| Endpoint | Method | Purpose |
|---|---|---|
| `/generate` | POST, PUT | Native generation |
| `/v1/completions`, `/v1/chat/completions` | POST | OpenAI-compatible generation |
| `/v1/responses` | POST | OpenAI Responses API ([below](#responses-api)) |
| `/v1/models`, `/v1/models/{name}` | GET | Served model |
| `/v1/tokenize`, `/v1/detokenize`, `/tokenize`, `/detokenize` | POST | Tokenizer |
| `/health` | GET | Process health |
| `/ready` | GET | 200 once the server can serve |
| `/health_generate` | GET | Health with a bounded generation probe |
| `/server_info` (`/get_server_info`) | GET | Resolved server arguments and state |
| `/get_model_info` (`/model_info`) | GET | Model information |
| `/v1/loads` (`/get_load`) | GET | Scheduler load, one entry per attention DP rank (`?dp_rank=` selects one) |
| `/flush_cache` | GET, POST | Flush the prefix cache |
| `/abort_request` | POST | Abort a request by `rid`, or all |
| `/metrics` | GET | Prometheus metrics, with `--enable-metrics` |
| `/add_external_corpus`, `/remove_external_corpus`, `/list_external_corpora` | POST, POST, GET | [NGRAM corpora](#ngram) |
| `/hicache/storage-backend`, `/hicache/storage-backend/clear`, `/get_hicache_l3_cache_layout` | see [HiCache](#file-storage-l3) | L3 storage administration |

POST generation and tokenizer endpoints require
`Content-Type: application/json`. `/metrics` uses `sglang:*` metric names;
with attention DP, every DP rank's scheduler exports its own series under a
`dp_rank` label.

### Responses API

Each `/v1/responses` request is served as a chat request built from it, with
the server's chat template, reasoning parser and tool-call parser, and the
output comes back as Responses items or as typed SSE events (`response.*`,
no `[DONE]`).

- `custom` tools (such as Codex's `apply_patch`) are offered to the model as
  single-string function tools.
- `reasoning.encrypted_content` round-trips the reasoning trace for
  `store=false` clients.
- The server keeps no response store: `previous_response_id`, `background`,
  and `GET` or `cancel` on `/v1/responses/{id}` are rejected.
- Built-in tools are not served: `web_search` is ignored and `shell` is
  rejected.

Codex can use the server as a Responses provider (`~/.codex/config.toml`):

```toml
model = "<served-model-name>"
model_provider = "grid"

[model_providers.grid]
name = "qvac-grid"
base_url = "http://<host>:<port>/v1"
wire_api = "responses"
```

### Authentication

`--api-key` protects ordinary routes and `--admin-api-key` administrative
ones. Requests send `Authorization: Bearer <key>`. `/health*`, `/ready*`,
`/metrics*` and `OPTIONS` requests need no key. Administrative routes
(`/flush_cache`, `/abort_request`, the corpus routes and the HiCache
storage routes) take the admin key when one is set, else the API key; the
HiCache `PUT`, `GET` and `DELETE` routes require an admin key to be
configured. Keys are compared in constant time.

The server does not terminate TLS and needs no OpenSSL, libcurl or TLS
library; put a TLS proxy in front of it when needed.

### Requests

- **`/generate`** takes `text` or `input_ids`, single or batched, with
  per-item `sampling_params`, `return_logprob`, `logprob_start_len`,
  `top_logprobs_num` and `rid`, `sampling_params.n`, and
  `max_new_tokens=0` (prefill only).
- **Sampling:** temperature, top_k, top_p, min_p, repetition, frequency and
  presence penalties, `min_new_tokens`, stop strings and token IDs,
  `ignore_eos`, `logit_bias`, and grammars (JSON schema, regex, EBNF and
  `response_format`, through XGrammar). With speculative decoding a request
  with `min_p` above 0 is refused with HTTP 400.
- **Logprobs:** output and prompt logprobs, including top-k.
- **Chat:** tools and `tool_choice`, `chat_template_kwargs` (for example
  `enable_thinking` or `reasoning_effort`) and `separate_reasoning`.
- **Cache metadata:** `meta_info.cached_tokens` is always reported;
  `usage.prompt_tokens_details` needs `--enable-cache-report`.
- **Not supported:** `/v1/completions` with `echo` and prompt logprobs.

### Request limits

`--max-batch-reqs-per-http-req N` limits samples per prompt
(`sampling_params.n` on `/generate`, `n` on OpenAI routes). The default is
4096; a negative value disables the cap and zero rejects generation.
Batched prompts must use equal integer `n` values. It does not cap the
number of prompts or concurrent requests, and OpenAI's separate 1 to 128
bound still applies.

## Diagnostics

`QVAC_GRID_SCHEDULER_TRACE=1` logs, with monotonic nanosecond timestamps,
shared media preparation, feature export, rank receipt and prefill
admission; shared-memory validation, reclamation, allocation and copy, with
the copy thread count; and, as `scheduler_batch` records, worker forward
begin and end and pending-prefill collection begin and end, with the epoch
and request IDs.
It changes logging only. Traced timings are diagnostic and do not replace
untraced performance measurements.
