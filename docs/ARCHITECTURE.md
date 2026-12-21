# Architecture

QVAC Grid serves language models with a C++20 frontend and one C++/LibTorch
worker per GPU. For commands, see [Build](BUILD.md), [Run](RUNNING.md) and
[Distribution](DISTRIBUTION.md).

## Overview

The frontend authenticates a request, renders the prompt and turns it into
token IDs. Workers schedule the prompt, reuse cached prefixes and run the
model. Rank zero returns token events to the frontend, which decodes them
and writes the HTTP response.

| To understand… | Start here |
|---|---|
| Which process owns a request | [Process model](#process-model) and [request lifecycle](#requests) |
| How a launch becomes a running model | [Startup](#startup), [argument resolution](#server-arguments) and [model defaults](#model-and-gpu-defaults) |
| How a batch reaches the GPU | [Scheduling](#scheduling-and-execution), [rank worker](#inside-a-rank-worker) and [kernel dispatch](#how-kernels-are-called) |
| Where tokens and recurrent state live | [Memory ownership](#memory-ownership), [prefix reuse](#request-cache-lifecycle) and [HiCache](#hierarchical-cache) |
| How workers coordinate | [Collectives](#collectives) and [attention data parallelism](#attention-data-parallelism) |
| How a model changes execution | [Model adapters](#model-specifics), [speculation](#speculative-decoding) and [multimodal inputs](#multimodal-serving) |
| How to validate a change | [Runtime boundary](#runtime-boundary) and [completion benchmark gate](#completion-benchmark-gate) |

The shared runtime owns scheduling, pools, sampling and HTTP. Each
`ModelAdapter` declares capabilities and supplies model-specific
configuration, weights, arithmetic and hooks. DFlash runs only as an
external draft.

## Repository layout

Headers under `include/qvac_grid/` mirror `src/`. Look under
`src/models/<family>/` for model-specific code.

| Path | Contents |
|---|---|
| `src/entrypoints/` | HTTP server and rank-worker mains, CLI parsing and resolution, model defaults catalog |
| `src/entrypoints/openai/` | Protocol validation, shared serving lifecycle, completion, chat, Responses and tokenization handlers |
| `src/managers/` | Request and finish state, scheduler engine, loop and process supervision, cache controllers, argument wire format |
| `src/scheduler/` | Scheduling policy, batches, typed MessagePack/ZeroMQ protocol |
| `src/model_executor/` | `GenerationRuntime`, `ModelAdapter`, `ModelRunner`, `ForwardBatch`, graph runners, pool configurator |
| `src/models/` | `qwen4_exp/`, `qwen3_5/`, `qwen3_vl/`, `glm5_next/`, `glm_moe_dsa/`, `deepseek_v4/`, `deepseek_v41/`, `dflash/`; model and serving registries |
| `src/layers/` | Attention, linear and quantization, MoE, recurrent, normalization, hyperconnection and layer-boundary components |
| `src/mem_cache/` | Request, KV and recurrent storage, allocators, configurators, host pools and HiCache; `unified_cache/` tree components |
| `src/speculative/` | Worker selection, EAGLE, DSpark, NGRAM and DFlash orchestration, tree helpers |
| `src/kernels/` | Package loaders, runtime compile requests and kernel launchers |
| `src/model_loader/` | Model and generation config, registry, kernel manifests, safetensors |
| `src/sampling/`, `src/constrained/` | Sampler, batch parameters, penalties, stop regexes, grammar backends and masks |
| `src/distributed/` | NCCL, topology selection, FlashInfer and custom all-reduce, symmetric memory |
| `src/multimodal/` | Media decode, processors, identities and shared-memory transport |
| `src/tokenization/`, `src/parser/`, `src/function_call/` | Tokenization, chat templates, reasoning and tool-call parsers |
| `src/common/`, `src/utils/`, `src/observability/`, `src/eplb/` | Hashing, utilities, metrics, expert-location metadata |
| `registry/` | Architecture inventory and QVAC Grid package availability |
| `configs/model_defaults/` | Per-model and per-GPU defaults catalog |
| `configs/speculative/` | Speculative policy files |
| `kernels/specs/`, `kernels/build/`, `kernels/csrc/` | Specialization and recipe data, pinned kernel build inputs |
| `kernels/packages/<sm>/` | Package templates and recorded data, never runtime-generated binaries |
| `tools/aot/` | Package assembly and refresh, compile sidecar and recipe tools |
| `tools/refactor_gate/`, `tools/benchmark/` | Gate comparing against SGLang, benchmark campaigns and differentials |
| `tools/upstream_reference/`, `tools/deepseek_parity/` | SGLang reference fixtures and runtime-purity checks |
| `tests/` | Registered CPU, GPU, component and HTTP suites; [test guide](../tests/README.md) |
| `cmake/`, `docker/`, `patches/` | Build logic, pinned build image, patches to third-party sources |
| `docs/` | User and contributor documentation |

The build stages packages, registry and defaults in `<build>/artifacts/`.
See [package targets](#model-specifics) and the [kernel build guide](../kernels/BUILD.md).

## Runtime boundary

`qvac_grid_server` and `qvac_grid_rank_worker` use LibTorch/ATen for
tensors, allocators, streams and CUDA graphs. Neither process runs Python,
invokes a compiler or calls NVRTC. `CUDA_DISABLE_PTX_JIT=1` prevents
the driver from compiling missing machine code. A separate **sidecar**
handles runtime compilation.

| Kernel source | Build and load boundary |
|---|---|
| sgl-kernel `common_ops`, SGLang JIT C++/CUDA, FlashMLA | Compiled ahead of time; packaged and SHA-256 checked |
| FlashInfer C++/CUDA | Pinned, hashed runtime recipes; compiled by the sidecar into an external cache |
| DeepGEMM | Instantiations derived at run time from the operation, shapes and SM count; compiled by the sidecar |
| Humming (`--moe-runner-backend humming`) | The pinned release's layer preparation, heuristics and NVRTC compile run in the sidecar; cubins launched by the server |
| Triton, CuTe DSL, TileLang | Specialization or recipe requests compiled by the sidecar |
| `torch.compile` functions | Inductor compiles in the sidecar; the server replays the recorded launches (`kernels/specs/inductor_kernels.json`) |
| Operation without a compiled kernel | LibTorch/ATen implementation |

`PackageKernels` rejects compile requests on a capturing stream or a
stream whose state it cannot query. The server prepares kernels in stages.

1. **Load.** Argument builders enumerate bounded length-dependent keys,
   including ragged index layouts, MoE token counts and DFLASH verify
   operations. This work still runs with `--skip-server-warmup`.
2. **Capture.** Prewarm and load each module before capturing its graph.
3. **Warmup.** Unless skipped, [warmup waves](RUNNING.md#startup-warmup)
   exercise prefill, decode or verify at the configured batch sizes.
4. **Serving.** An unseen eager specialization compiles before first use,
   unless [bundle lookup](#optional-prebuilt-cache-bundle) requires a hit.

The [purity check](../tools/deepseek_parity/deepseek_runtime_purity.py)
traces Python, compiler invocations, NVRTC calls and PTX file opens. Only
the sidecar process tree is exempt. A trace covers the paths it exercises.

### Python-DSL kernels compiled at run time

Every package declares `triton_runtime_compile`. `PackageKernels` rejects
Triton cubin records in packages and rejects DSL compile requests from
packages without that declaration. `kernels/specs/` lists the kernel sources
and pins the compiler releases.

| Family | Request and result |
|---|---|
| Triton | `TritonLaunchArgs` derives the real binder and specialization key; the sidecar rebuilds it from the extracted sources and returns a cubin plus launch metadata |
| CuTe DSL | Checkpoint and device parameters select the recorded recipe; a short-lived compile child returns a TVM-FFI library without keeping a GPU context |
| TileLang | Layer parameters select the recipe; the result is a TVM-FFI library or a cubin with its symbol, threads and dynamic shared memory |
| FlashInfer | The manifest's `flashinfer_modules` declare operation, ABI, exports, capabilities and recipe hash; the pinned JitSpec generator builds on a cache miss |

Each `PackageKernels` instance owns one sidecar. It serializes requests,
retries once if the process dies and kills the process group on timeout.
Device-specific compiles see only the requesting GPU. TileLang reuses
a child per target and device environment. See [sidecar settings](RUNNING.md#compile-sidecar).

**Cache identity.** Keys include sources, recipe or specialization,
architecture, toolchain and dependencies. A source move alone preserves
identity. Some CuTe recipes also depend on SM count. Writers lock the
entry and publish by atomic rename. Readers verify binary hashes.

**Tuning.** FlashInfer validates recipes against
[the spec](../kernels/specs/flashinfer_jit_modules.json). `AutotuneTable`
selects a separately measured winner by GPU and environment stamp.
Missing or ambiguous [tuning tables](../kernels/BUILD.md#per-gpu-autotune-tables)
fail startup. Recheck correctness and performance after toolchain changes.

**Runtime libraries.** The server checks the installed CuTe DSL and
TileLang TVM runtimes against pinned hashes. TVM loads once with
`RTLD_GLOBAL`. The pinned TileLang runtime targets x86_64.

### Humming kernels compiled at run time

`PackageKernels::humming_plan` requests a plan for each expert projection
(`w13` and `w2`). The request identifies quantization, N and K, local
expert count, dtype, device name and SM count.

The [sidecar helper](../tools/aot/humming_kernels.py) prepares the layer,
chooses heuristics and invokes the pinned release's NVRTC driver for each
tuning interval and the weight repack kernel. A [tuning override](../kernels/specs/humming_kernels.json)
replaces the heuristic only for the specified device, shape, dtype,
GEMM type and routed-row interval. The reply contains configuration strings,
cubins, symbols and SHA-256 hashes.

The [launcher](../src/layers/moe/humming_launcher.cpp) selects the interval
by routed rows, checks tensors and sets up TMA descriptors, clusters and
PDL attributes. `SharedCubinRegistry` shares modules by device and path.
The weight transform rejects unsupported layouts, including fused E8M0
scales, integer activations, zero points and block-scaled MMA.

### DeepGEMM kernels compiled at run time

`DeepGemmAot` derives configuration choices and template arguments from the
operation, the real tensor dimensions and the device SM count. Covered
operations include deterministic BF16 GEMM, FP8 GEMM and batched einsum, scale
transpose, TF32 hyperconnection prenorm and MQA and paged-MQA logits.

`PackageKernels::deep_gemm_cubin` sends header, function and template
arguments to `tools/aot/deep_gemm_kernels.py`, which emits the DeepGEMM
translation unit and uses the nvcc command line of the pinned sgl-deep-gemm
release. The external cache keys the instantiation, architecture, compiler
and release; a staging-directory rename publishes the cubin and its kernel
symbol. Packages that list DeepGEMM cubins are rejected.

FP8 recipes carry block-128 or block-32 scale granularity in their
compilation and precompile keys. Block-32 accepts BF16 dynamic activations
with FP32 weight scales, N divisible by 8 and K divisible by 32; block-128
requires N divisible by 64 and K by 128. Unsupported dtype, shape and
fallback combinations reject by name.

On rank zero the first FP8 call for each (N, K) precompiles a list of M
values derived from the chunked prefill size and the
`SGLANG_JIT_DEEPGEMM_PRECOMPILE` and `SGLANG_JIT_DEEPGEMM_FAST_WARMUP`
settings. Other operations compile when startup warmup first reaches them.
Model-specific prewarming, such as mHC split counts, runs when weight loading
ends, before the memory pool is sized.

### Optional prebuilt cache bundle

In bundle mode the [client](../src/kernels/triton_compile_sidecar.cpp)
routes CuTe DSL to the local sidecar and other requests to
[KernelBundle](../src/kernels/kernel_bundle.cpp). Lookup selects
`<root>/<package-manifest-sha256>/sm<SM>/bundle.json`, then checks the
format version, request identity, artifact hashes and license hashes.
A miss reports the key and request and stops without compiling.

| Family | What can change the lookup key |
|---|---|
| Triton | Tensor binding, compile-time constants and options |
| DeepGEMM | Selected template arguments, including device-dependent choices |
| TileLang | Factory parameters |
| FlashInfer | Recipe or downloaded cubin identity |

Wheel references resolve by distribution, version, metadata, relative
file path and hash. Rewriting the package changes its manifest hash.
See [recording and deployment](DISTRIBUTION.md#record-and-export-a-bundle)
for the supported families and validation steps.

### How kernels are called

Every packaged file is verified against its `manifest.json` at startup.

| Interface | Loader and dispatch |
|---|---|
| sgl-kernel LibTorch operators | `src/kernels/aot_ops.cpp`, c10 dispatcher (`common_ops`) |
| Packaged TVM-FFI modules and FlashMLA | Shared-library loaders (`dlopen`) |
| Sidecar-generated FlashInfer, CuTe and TileLang libraries | `PackageKernels` plus the same library boundary |
| Sidecar-generated Triton, DeepGEMM, TileLang and Humming cubins | CUDA driver module load and launch |

The layer supplies the actual tensors and parameters; manifest capabilities
select the specialization. No serving path embeds Python or silently
substitutes an unpackaged backend.

### Content and package hashing

The shared `Sha256` streams bounded file buffers and produces FIPS 180-4
digests. Runtime CPU detection selects x86 SHA-NI or ARMv8 SHA2 instructions
when available; other hosts use portable C++20. Kernel manifests, bundles,
runtime hash checks and multimodal identities use it. API-key comparison
scans all bytes for keys of equal length. These first-party components need
no OpenSSL, and the build links no libcurl or TLS library.

## Process model

One HTTP and tokenizer process spawns one scheduler and rank-worker process
per local GPU before initializing CUDA. Each rank binds one device and builds
its shard from its global rank. Rank zero is the only frontend peer and
distributes requests and control messages to the followers; every rank
schedules the same inputs locally.

```mermaid
flowchart LR
  C[HTTP clients] <--> H[HTTP / tokenizer / RequestManager]
  H <--> E[SchedulerEngine / supervisor]
  E <--> R0[Rank 0 scheduler + ModelRunner]
  R0 --> R1[Follower scheduler + ModelRunner]
  R0 <-->|TP collectives| R1
```

`posix_spawn` launches the workers. Rank zero creates the NCCL unique ID and
sends it through a bootstrap pipe to the server, which distributes it to the
followers. Typed MessagePack/ZeroMQ frames carry requests, steps, results,
errors and shutdown. Empty in-flight steps use a bounded process-shared
semaphore queue that carries every epoch. Payload steps are encoded once and
the bytes reused across followers and retries; framing and deadlines are per
follower. A follower waits for its leader's queue up to the startup timeout,
not the serving consensus timeout.

Each iteration broadcasts new requests, aborts and decided timeout aborts in
order, even when the step carries no new payload. Only rank zero returns
outputs. The optional rank-consensus checker compares plan and result digests,
prefix matches and aborts across ranks and stops all ranks on divergence. Plan
digests are built only while the checker is on.

A fatal worker error or death takes the server down. The supervisor records
the exit reason, fails in-flight requests, signals the server and reaps the
process group, so health endpoints never report a dead engine as healthy. The
scheduler watchdog (`--watchdog-timeout`) detects stalled forwards and follows
the same shutdown path. `/health_generate` submits a one-token probe and
waits for scheduler activity; `/health` reports engine state.

Before spawning ranks the server applies single-node environment defaults:
`NCCL_CUMEM_ENABLE=0` and `NCCL_NVLS_ENABLE=0` unless already set,
`CUDA_DEVICE_MAX_CONNECTIONS=8`, and `TRTLLM_ENABLE_PDL=1` unless set to 0.
With `--enable-deterministic-inference` and TP > 1, ranks use tree all-reduce
with a fixed NCCL channel count.

## Startup

The checkpoint, registry and manifest must agree before weights reach the GPU:

1. Read `config.json` and resolve its architectures in
   `registry/models.json`.
2. Require a startable registry entry and a compatible package. Where the
   artifact root holds several packages of the architecture (one per TP
   size), the one whose records serve the launch's TP size is used.
3. The adapter validates the checkpoint, TP, context and backend choices and
   the package ABI, without touching CUDA.
4. Verify every packaged file's size and SHA-256.
5. Spawn ranks, initialize collectives, construct parameter storage and load
   weights, profile free memory and resolve pool capacities.
6. Construct and register device pools, prewarm kernels and capture graph
   buckets.
7. Run the adapter's typed `ServingWarmupRequest` and the batch-size warmup
   waves, then listen on HTTP.

Image adapters warm through the ordinary processor, resident encoder and
embedding merge path; text-only adapters use the text warmup. Missing
architectures, packages, kernels or unsupported options fail explicitly.

### Weight loading and memory profiling

`ModelRunner` owns the tensor-parallel (TP) group. Draft runners reuse it.
Qwen3.5 and GLM initialize rank masks, warm NCCL and prepare optional
collectives before the first memory probe. Models with expert counts
also create `ExpertLocationMetadata` before constructing weights.

Parameters register `weight_loader` callbacks and stacked mappings.
`WeightsMapper` resolves ModelOpt exclusions and per-layer quantization.
The safetensors iterator dispatches each mapped tensor by shard or expert.
The loader checks required weights and shards before quantization
post-processing. Optional parameters retain their defaults. Unknown tensors
produce a warning.

After repacking weights, the runner releases cached allocations and expands
RoPE caches to cover the aligned context and speculative reserve. The
[pool configurator](#sizing-and-pool-construction) then measures available
memory. DeepSeek V4.1 creates its FlashInfer all-reduce workspace after
pool allocation and before graph capture.

## Server arguments

[Parsing](../src/entrypoints/server_args.cpp) produces one `ServerArgs`.
[Resolution](../src/entrypoints/server_args_resolution.cpp) checks the
checkpoint, layout, backends and package. `SchedulerProcessGroup` sends
the resolved arguments as [JSON](../src/managers/server_args_wire.cpp)
to every rank. Workers receive only their IPC endpoints, rank, device
and NCCL bootstrap data separately.

**Graph sizing.** Explicit decode buckets override the generated list.
The final request pool caps capture sizes. Prefill sizing uses chunk,
token and backend limits. GLM bounds KDA tables by the local request pool
and backend sequence limit, retaining the padded chunk count for arithmetic.
See [graph flags](RUNNING.md#cuda-graphs-and-communication).

**Observability.** The [server info schema](../tests/runtime/server_info_schema.json)
defines public fields. Unresolved limits are null. `internal_states` reports
recurrent slots and actual decode buckets. Scheduler snapshots count queue
time once before the first forward and record retractions as work released.
Repeated scrapes reuse these observations. With attention DP, each shard's
leader publishes a separate snapshot.

## Model and GPU defaults

The server resolves settings in order. Later values take precedence.

1. Start with generic defaults.
2. Fill omitted parallel flags from `launch_layout` using the checkpoint
   and visible GPUs starting at `--base-gpu-id`.
3. Apply the architecture's `ModelAdapter::apply_server_arg_overrides`.
4. Apply the most specific matching [catalog entry](../configs/model_defaults).
5. Honor explicit CLI flags and aliases, then derive memory, context,
   speculative and graph settings from the result.

The server searches the artifact directory and up to three parents for
`model_defaults/`. With no catalog, only steps 2 and 4 drop out. The
[entry schema](../configs/model_defaults/README.md) defines selectors and
allowed values. The CLI parser validates even unmatched entries. Equal top
scores fail startup. Entries never merge.

| Field | Effect |
|---|---|
| `launch_layout` | Sets TP and compatible attention DP, EP and LM head defaults. Some entries require an exact device count. |
| `attn_dp_rank_values` | Multiplies the per-shard chunk by the shard count before the normal DP split. Explicit chunk flags specify the aggregate. |
| `speculative_expert_layout` | Matches algorithm and DP layout to select expert distribution and capacity. Overlap and fused finalize require a listed per-shard chunk. |
| `adaptive_values` | Supplies DSpark's cost policy when attention DP is off and padded decode graphs cover the request limit. |

If an explicit layout conflicts with a catalog optimization, resolution
can drop that optimization and log why. Check `model_defaults.applied` in
`/server_info`. For launch examples and limits see the
[running guide](RUNNING.md#model-and-gpu-defaults).

## Requests

### A request, end to end

1. The frontend validates and authenticates the request, applies the chat
   template, tokenizes and resolves sampling settings. The model's serving
   adapter selects encoding hooks and output parsers.
2. `RequestManager` records the request; `SchedulerEngine` sends typed token
   IDs, parameters and optional CPU multimodal records to rank zero.
3. Admission matches the reusable prefix, locks it while budgeting resources,
   reserves request, KV and recurrent state and forms a `ScheduleBatch`.
4. Each rank builds a `ForwardBatch`, executes the same plan through its
   worker and runner, samples and applies grammar, stop and logprob
   processing.
5. Rank-zero events route back to the request; detokenization and chat output
   parsing produce ordinary or streamed responses.
6. Completion checkpoints reusable state and releases request ownership.

`max_new_tokens=0` runs every prompt chunk and releases the request
without producing output. For parallel sampling, a prefill-only copy
seeds the cache before the frontend submits the choices.

`Req::reset_for_retract` counts memory retractions and priority preemptions.
Streamed and final responses expose `meta_info.num_retractions`. Rank zero
logs the number of requests retracted and the resources recovered.

### Frontend batch admission

Before submission the frontend applies [authentication](RUNNING.md#authentication)
and [request limits](RUNNING.md#request-limits). Unsupported features such
as beam search, custom logit processors and hidden-state returns fail with
HTTP 400.

Sampling values resolve from the request, then the checkpoint generation
config, then API defaults. In chat, `max_completion_tokens` wins over
`max_tokens` even at zero. Stop IDs combine model EOS, generation-config
EOS and request IDs. Minimum-token masking keeps that union even with
`ignore_eos`. Stop strings precede PCRE2 regex checks. Patterns run without
JIT and reject assertions, backreferences and conditionals.

`IntakeSequencer` numbers complete HTTP requests as their bytes arrive.
Parallel handlers submit only after every lower number has taken its turn,
preserving arrival order; routes that submit nothing also release their turn.
With chunked prefill, arrival grouping can affect greedy outputs.

An explicit token-ID batch uses `submit_token_ids_batch` and one typed batch
IPC envelope. Rows keep independent IDs, sampling and cache ownership; the
scheduler receives them before its next step. Admission, chunking and
competing traffic can still split execution, so an HTTP batch alone does not
guarantee equal computational shapes.

Sockets use `TCP_NODELAY`. Responses drain ready request queues through a
shared `HttpEventSignal`, with generation snapshots preventing missed
wakeups. Backpressure waits for writability and resumes the remaining bytes;
it neither inserts chunks nor ends generation on a send-timeout wakeup. A
permanent write failure closes the connection without an error trailer.

`/flush_cache` succeeds only when scheduling is fully idle: no queued or
running requests, unprocessed launched results or deferred releases. A final
HTTP response alone does not establish that. The flush keeps the CUDA
allocator's cached blocks.

## Inside a rank worker

The scheduler calls only `TpModelWorker`. The worker hands forwards to
`ModelRunner`, which calls `ExecutableModel`; models call shared and model
layers, and layers call the selected kernels. Logical partitions must match
the runner's TP group; layouts that place several TP ranks in one process or
device are rejected. Draft runners reuse the target group.

`ForwardBatch::init_new` turns an immutable `ScheduleBatch` into owned CUDA
metadata. It carries the `ForwardMode` values and predicates and the extend,
speculative, recurrent, encoder, logprob and DP fields. Row order is stable
through execution, sampling and result publication.

The model declares a `ModelMemoryLayout`; the configurator and runner build
shared storage where it applies. DeepSeek keeps specialized device storage
inside its executable model while using shared sizing, request rows and the
scheduler's placements. Typed hooks handle request state, KV commits,
recurrent tracking and graph metadata.

Sampling runs outside graphs through the runner's shared `Sampler`: device
penalties, grammar masks and logit bias feed FlashInfer or PyTorch selection
(`--sampling-backend`). `SamplingBatchInfo` owns per-row settings and
penalty state. `GrammarManager` owns asynchronous grammar compilation, its
cache and the grammar queue (`--grammar-backend`).

### Attention backends

`attention_backend_registry()` constructs backends from typed pool and
kernel parameters. Target and draft instances own separate metadata.
`attn_backend_wrapper` pairs full or MLA attention with GDN or KDA.
Selection uses device, package and speculation capabilities. Unsupported
explicit choices fail during validation.

| Backend | Execution and metadata |
|---|---|
| FA3 | Paged BF16 or FP16 attention. A fused kernel updates lengths, cumulative lengths and live page-table entries for graph replay. |
| FlashInfer | Text-only EXTEND uses fresh K/V and merges cached-prefix attention with log-sum-exp. Deterministic and multimodal EXTEND use paged attention. |
| Triton and paged FlashInfer | Host lengths drive planning. Owned snapshots allow asynchronous metadata uploads. |
| GDN | One `GatedDeltaExtendPlan` per forward and rank. Decode defaults to Triton. FlashInfer decode requires FP32 state and 128-wide heads. |
| KDA | Verification separates convolution and recurrence. GLM can fuse convolution, recurrence and output normalization on decode. |
| QSA | Aligned metadata avoids new pointer specializations. Layers share compact KV scratch within each runner's pool. |
| Compressed attention | DeepSeek V4 and V4.1 share a backend with model-specific storage. |

**Sequence lengths.** If all backends in an EAGLE or NEXTN chain can run
without CPU lengths, `eagle_device_attention` derives positions, write
locations and KV lengths on the device. Draft trees and host-planned
backends still read lengths back.

**KV indices.** A device gather reads the request map. For maps at least
32,768 positions wide, programs split long rows into 8,192-token blocks.
Graphs reserve `max_num_tokens * max_context_len` indices because every
row can reference an entire history, including image tokens and shared
prefixes.

**FlashInfer dispatch.** Ragged prefill selects FA3 on SM90 for supported
dtypes and head dimensions, otherwise FA2. Paged prefill, verify and decode
use FA2. A missing selected module fails backend construction. Replaced
workspace buffers stay live while a captured graph can reference them.

### Linear layers, MoE and quantization

Parallel linear layers define parameter layout and loading.
`QuantizationConfig` selects execution from checkpoint data, backend flags,
device and package capabilities. Column gathers concatenate the last
dimension. Row reductions add bias once on rank zero unless skipped.

For unquantized BF16 outside SM10x, `auto` uses `F.linear` unless the
package's GPU-specific `bf16_gemm_modules` table names a bit-identical
kernel for the exact M, N and K. The `torch` backend always uses `F.linear`.
Shared ModelOpt FP8 bmm and FP4 mm reserve 40 MiB to preserve FlashInfer's
cuBLASLt heuristic choice. Biased vision projections round the BF16
product before adding bias.

#### Expert routing

`FusedMoE` owns construction, weight processing and execution. `TopK`
selects the routing kernel. The quantization method selects a `MoeRunner`.
`resolve_shared_experts_config` determines whether shared experts can fuse.

During expert-parallel prefill, Marlin and grouped Humming estimate the
number of routes assigned to other ranks. The local route count determines
how much intermediate storage the projections need.

- **Marlin** keeps expanded alignment when the down-projection rows fit in
  L2. For larger buffers it packs local assignments in token and top-k
  order, accumulates weighted results in FP32 and writes a scaled BF16
  result. Decode and fixed captures keep expanded alignment.
- **Grouped Humming** sizes eager intermediates from the actual local count.
  Capture must reserve all route slots. When foreign rows exceed L2, a
  breakable prefill graph runs the grouped launch eagerly and writes to
  graph-owned output. Decode and deferred finalize stay captured.

#### Quantized experts

Marlin chooses `block_size_m` by occupancy unless the package supplies
an override for the GPU, shape and routed-token range. Overlapping ranges
and unsupported sizes fail validation. Gated SiLU uses the rounded clamp
kernel when the model sets a SwiGLU limit.

ModelOpt mixed precision can assign block FP8 to draft experts and NVFP4
to the target. Block FP8 requires whole experts. Qwen4Exp therefore uses
EP equal to TP. On SM10x the CuTe runner uses packaged FlashInfer tactics
for the matching shape and bucket, then FlashInfer's fallback for a miss.

### Layer boundary

`src/layers/layer_boundary/` is the shared stage boundary between a model's
attention and FFN stages. Models declare their stages; construction binds
each stage's entry and exit (`StageBoundary`, `StagePlan`, `ExitPolicy`)
once. The boundary owns the forward's residual stream, row layout and
movement between TP and attention DP (gather, scatter, reduce-scatter), fused
add-norm reads and mHC residual updates (`MHCState`). Its state lives in a
per-forward context and worker-owned communicator groups, not in globals. GLM
declares its decoder stages on it; Qwen4Exp uses its DP row operations.

When each GLM attention DP rank owns one expert partition and attention TP is
one, the FFN exit uses NCCL reduce-scatter for equal prefill slots. Packed
prefill batches with multiple destinations use the per-rank sizes from MLP
synchronization. Decode, draft verification and packed prefills with a single
destination use the group's all-reduce followed by the local row scatter.

A package with row-transport kernels for the group (`sm103/glm5_next`) moves
these rows through `DpRowTransport` instead. Each rank runs its shared
experts and dense layers on its own rows, beside the exchange. TRT-LLM
experts route and quantize a rank's rows before the gather, which then
carries the quantized values, their scales, the picked expert IDs and the
weights (`DpPackedRowGather`). The return is a multicast pull reduce-scatter.
Prefill returns read only the rows a peer's experts contributed to.

## Memory ownership

Storage pools hold tensors; allocators choose locations; the prefix cache
owns retained prefixes and coordinates request leases. Completion, abort,
retraction and exceptions follow explicit release paths. Padding uses
reserved index zero, and generation-tagged handles prevent stale frees after
reuse or flush. Capacity is checked before mutation.

| Resource | Owner and lifecycle |
|---|---|
| Request rows | Runner-owned device `RequestToTokenPool`; the scheduler leases and writes it, backends borrow it |
| KV tensors | `PagedAttentionKvPool` or specialized model storage; allocators place FULL and SWA locations |
| Sequence allocation | `PagedSequenceAllocator` owns lengths, page free lists, reference counts and standalone copy-on-write |
| Recurrent tensors | `MambaStatePool`: convolution, FP32 temporal state, PLE windows and n-gram history share slot lifetime |
| Retained prefixes | `UnifiedRadixCache` tree components hold KV and checkpoint slots, eviction and lock state |

The scheduler owns serving page allocations. Ending a model sequence
releases its mapping only. Qwen3.5 reserves extra mapping width for the
last speculative verification. The draft borrows that width, while attention
still observes the public context limit. QSA and DeepSeek reuse the shared
request table.

| Phase | Allocation policy |
|---|---|
| Weight loading | Expandable segments grow in 2 MiB pages. Grouping V4.1 experts lets repacking release whole pages. |
| Pools and graph capture | Ordinary segments support CUDA IPC for collective inputs. DSpark captures the largest bucket first to reuse workspace. |
| Serving | Release unused startup blocks and use expandable segments for variable-sized activations. Eager and replay steps share the forward stream. |

An explicit `expandable_segments` choice in `PYTORCH_CUDA_ALLOC_CONF`
controls loading and serving. `QVAC_GRID_MEMORY_PROFILE_TRACE` reports
memory by startup phase.

### Sizing and pool construction

`KVCacheConfigurator` takes target, draft and recurrent descriptors,
min-reduces post-load free memory across ranks, and applies static slack,
vision headroom, graph reserve and component-reported storage. Loaded weights
are already counted in the free-memory probe. Shared quantization and RoPE
components report their own storage; models sum reports instead of
duplicating formulas. An MTP draft that shares the target's embedding and LM
head is charged nothing for them, and its KV layers are priced in the token
budget. A draft with a different physical dtype supplies its own descriptor
so memory is charged for the actual storage. Speculative recurrent scratch
holds one row per running request (a multiple of the attention-TP size under
attention DP): verify addresses rows below its padded batch, which never
exceeds the request capacity, so no padding row is reserved. A
non-positive budget rejects with the measured inputs and byte shortfall;
fixed-SWA exhaustion reports its shortfall too.

Explicit limits and `--mamba-full-memory-ratio` jointly constrain KV tokens,
recurrent slots and requests; `--max-mamba-cache-size` overrides recurrent
capacity. Under attention DP, explicit `--max-running-requests` and
`--max-mamba-cache-size` are divided per DP worker, and automatic sizing is
per rank. DeepSeek V4 and V4.1 share `DSV4PoolConfigurator`, which applies
the runner's layer range to sizing and storage geometry. After capacity
resolves, the configurator builds the shared request, paged, DSA and
recurrent pools, and deferred KV tensors allocate before capture.

`--mamba-radix-cache-strategy auto` resolves once from model-declared
extra-buffer and page capabilities. Extra-buffer mode uses a working slot
plus two tracking slots with overlap scheduling, one without. Page-one
`no_buffer` requires the non-overlap scheduler: it copies unfinished
checkpoints and donates the live slot on finish. Sizing and admission use
these slot ratios and free-plus-evictable capacity. `extra_buffer_lazy` is
not implemented and rejects at startup.

### Unified radix cache and allocators

`HybridPrefixCache` coordinates the request lifecycle over `BasePrefixCache`.
The registry selects FULL-only, FULL+MAMBA or FULL+SWA. With radix caching
disabled (`--disable-radix-cache`) a disabled `UnifiedRadixCache` keeps
ordinary row ownership and release without prefix sharing. FULL+SWA+MAMBA is
rejected.

`UnifiedTreeCore` owns page-aligned token segments, per-component data,
locks, LRU lists and protected and evictable counts. FULL evicts KV leaves;
MAMBA keeps one checkpoint at a cached endpoint with its own LRU and
single-node lock; SWA can drop internal window data while keeping FULL data
as a tombstone. The controller applies component actions and frees before a
suspended insert continues. Allocation-aware eviction receives a `KVDemand`
(FULL tokens, named window tokens, state slots and request rows in separate
units) and stops once cascades satisfy it.

`--hybrid-cache-checkpoints-level` controls recurrent checkpoints. The
default, level 2, publishes recurrent state at fork points and request ends
and caps shallow interior states while preserving FULL KV, forks, locks and the
tail; level 3 keeps every chunk and tracking checkpoint. An unfinished
checkpoint with no reclaimable recurrent slot is skipped and its tracking
history cleared. Batched recurrent checkpoint copies bound temporal gather
scratch to 64 MiB chunks and run as ATen operations on the forward stream.

`inc_lock_ref` returns a receipt naming the anchor, component deltas and SWA
window boundary. Requests keep it through admission and checkpoint re-locks;
`dec_lock_ref` releases exactly those resources, auxiliary components first.
Admission holds the matched-prefix lock while rechecking budgets.

`TokenToKVPoolAllocator` handles page size one and
`PagedTokenToKVPoolAllocator` larger pages. `SWATokenToKVPoolAllocator`
composes FULL and SWA allocators with a token-level FULL-to-SWA mapping;
callers use FULL indices, and window eviction can free only the SWA side.
Before a forward only dirty mapping pages upload. No model-private allocation
policy replaces this contract.

### Request cache lifecycle

- Match keeps the required replay tail and copies a recurrent checkpoint into
  a fresh working slot when needed; admission locks the reusable prefix.
- Extend allocates after eviction. Chunk checkpoints donate reusable state
  and remap the request row to tree-owned KV. Extra-buffer recurrent
  checkpoints align to cache pages; no-buffer checkpoints use actual length.
- Decode and verify checkpoints follow the resolved tracking interval
  (`--mamba-track-interval`). Draft KV uses the matching target locations,
  preserving prefix reuse.
- A normal finish inserts the reusable committed prefix, then releases
  leases. Retraction releases without inserting; a running abort rides its
  next step and follows result release; waiting and mid-prompt cancellation
  release immediately.
- Speculative verify allocates the page-rounded reserve ahead of the
  committed length, commits accepted tokens and releases the excess at the
  proper boundary.

For FULL+SWA both allocators take part in allocation and shortfall checks.
Matches need a contiguous live window. Insert splits out-of-window data into
tombstones. Checkpoint and decode eviction follow the retention rule
`ceil_align(max(window, page), page)`, and frees split at the request's SWA
floor, including speculative reserves. A chunk's result frees its
out-of-window SWA slots also when nothing is inserted (radix cache disabled or
a non-cacheable request), up to the window boundary its next extend would
free. Freeing them only at that extend or at the request's second decode
step, which a rank running a long prefill does not reach, would let held
chunks shrink the next chunks' SWA budget. In cap mode the SWA pool then
needs no prefix-tail headroom. DeepSeek's compressor rings, C4 and C128
indexer placements and padding sink are model-owned storage addressed by
these shared allocations.

### Prefix cache coverage

Lookup covers
`min(max_prefix_len, max(0, len(token_ids) - replay_tail_tokens))` tokens.
`PrefixCacheCoverage` carries `replay_tail_tokens`, the bounded-replay tail.
Each worker publishes it as the `prefix_cache_coverage` field of
`TpModelWorker::Info`, zero by default; DeepSeek V4.1 publishes its window
only when late-layer bounded replay (`--enable-decoder-swa-bounded-replay`)
is active. Admission and prefix-policy
scoring both apply the coverage before page alignment. It changes lookup
coverage only, not hashes, KV ownership or arithmetic.

### Hierarchical cache

HiCache retains evicted prefixes in pinned host memory and optionally
on disk. A prefix hit restores the required components together. See
[HiCache configuration](RUNNING.md#hierarchical-cache-hicache) for flags
and supported combinations.

| Tier | Owner | Contents |
|---|---|---|
| L1 (GPU) | Model worker pools (`PagedAttentionKvPool`, `DSATokenToKVPool`, `MambaStatePool`, `DeepseekV4KvPool`, `DeepseekV41KvPool`) | Device KV, index and recurrent state. Unchanged by HiCache. |
| L2 (host) | `HostPoolGroup`, owned by the cache controller | Typed host pools assembled from the device descriptors. |
| L3 (storage) | `CacheControllerStorage`, owned by `HiCacheController` | Storage backend, its worker threads and prefetch state. |

#### Ownership and startup

The radix tree tracks per-component values, locks, eviction lists and
pending transfers. The controller owns host allocation and transfer
queues. The scheduler decides admission and cancellation. The runner
checks each layer's readiness before reading it.

1. [Argument resolution](../src/entrypoints/arg_groups/hicache_hook.cpp)
   normalizes the memory budget, layout and I/O backend once for all ranks.
2. `TpModelWorker::get_hicache_device_pools` exposes the existing CUDA
   pools. `describe_hicache_device_pools` maps physical slots to typed
   descriptors and model layers.
3. `attach_hicache` selects a stack by pool type, binds transfers and
   allocates a `HostPoolGroup` within the common host memory budget.
4. Only after stack construction does the cache register its
   `LayerDoneCounter` with the device pools.

| Model | Device pools | Stack strategy | Speculative drafts |
|---|---|---|---|
| Qwen3.5 (Qwen3.8-27B) | MHA FULL KV; GDN recurrent state | `build_hybrid_mamba_stack` | NEXTN draft KV packed into the target stack; DFlash draft KV as a sidecar |
| Qwen4Exp (Qwen3.8-Flash-Next) | MHA FULL KV with QSA indexer key rows; GDN state with PLE short-convolution and n-gram context siblings | `build_hybrid_mamba_stack` with a QSA indexer sidecar | NEXTN draft KV packed |
| GLM5Next (GLM-5.3-Flash) | MLA FULL KV with DSA index pages; KDA recurrent state | `build_hybrid_mamba_stack` with an MLA root | NEXTN draft MLA and index pages packed |
| DeepSeek V4 and V4.1 | Compressed FULL+SWA pool (`DeepseekV4KvPool`, `DeepseekV41KvPool`) | `build_compressed_swa_stack` | DSpark draft SWA pages packed into the target SWA host pool |

The assembler also has the MHA or MLA FULL-only stack (`build_kv_stack`) and
the FULL+SWA stack (`build_hybrid_swa_stack`).

| Host pool | Accepted layouts |
|---|---|
| MHA KV (`MHATokenToKVPoolHost`) | `layer_first`, `page_first`, `page_first_direct`, `page_head`, `page_unified` |
| MLA KV (`MLATokenToKVPoolHost`) | `layer_first`, `page_first`, `page_first_direct`, `page_unified` |
| DSA index pages (`DSAIndexerPoolHost`), paged sidecars (`PagedHostPool`) | `layer_first`, `page_first`, `page_first_direct` |
| Recurrent state (`MambaPoolHost`) | `page_first`, `page_first_direct` |
| Compressed FULL+SWA pool | `layer_first` or `page_first` with `kernel` IO; `layer_first` or `page_first_direct` with `direct` IO |

Other layouts, including `page_first_kv_split` and `layer_first_kv_split`, are
rejected at startup by the pool that cannot hold them. Because recurrent state
rejects `layer_first`, hybrid models use `page_first` (the default) or
`page_first_direct`.

#### Transfer lifecycle

- **Write.** Reserve all host payloads for a node and lock the device
  sources. Acknowledgement settles the copies and releases the locks.
  Eviction cannot free a device slot while the transfer is pending.
- **Load.** `PrefillAdder` budgets the hit before `init_load_back` reserves
  KV and recurrent or window slots. The scheduler records a consumer on
  `ScheduleBatch`. Per-layer events let attention start while later layers
  are still copying. Hold host locks until completion.
- **Retire.** Each step polls `check_hicache_events`. A CPU-group MIN
  reduction determines how many transfers all ranks can retire in order.
  `Scheduler::cache_memory_returned` reopens admission when locks release
  usable capacity.
- **Cancel or flush.** Outstanding copies remain cache-owned after request
  cancellation. Immediate flush rejects a busy cache. Timed flush waits
  for the scheduler to become idle.
- **Evict.** Reclaim settled host duplicates first. The tree returns free
  lists to the cache, which releases the corresponding pool entries.
  A live FULL component or a lock on either tier stops ancestor deletion.

#### Sharing storage across components

DSA index pages and QSA key rows follow the parent KV allocation. Recurrent
state uses its own allocator. Copy-on-write waits for every source layer.
Qwen4Exp keeps PLE convolution and n-gram history with the recurrent slot.

DeepSeek's compressed stack uses a logical FULL anchor without payload.
SWA owns the sliding-window allocator. Checkpoint rings and paged regions
follow their respective indices. This stack requires an explicit host ratio.

NEXTN appends draft layers to the target stack. DSpark appends draft SWA
buffers to the target SWA pool. DFlash uses the target's FULL indices with
its own geometry. That requires an MHA target and rules out GLM's MLA pool.

#### Host sizing and rank coordination

**Host memory sizing.** Without an explicit ratio or size, `AutoSizeHiCache`
estimates the bytes of the routed KV views, recurrent storage and packed
drafts; samples host memory once (`MemAvailable`, bounded by the cgroup
memory limit after reclaimable file pages, plus hugetlb free pages bounded by
their cgroup); applies `--hicache-host-memory-fraction` with a 5% reserve;
takes the smaller of that ratio and the default; and reduces it with MIN over
the CPU group before any pool is built. The budget is divided across the
ranks launched on the host. Automatic sizing rejects a host whose cgroup
limits cannot be read.

**CUDA graphs and tensor parallelism.** Captured graphs keep the per-layer
transfer fence: capture inserts external waits for the configured state
layers, and replay rebinds them to the current consumer or to completed
placeholders. With HiCache off, no events are created. Rank execution keeps a
`CpuGroup` that borrows the scheduler's control and acknowledgement sockets;
the host pool schema check is a MIN over a digest of the sorted pool names,
and a mismatch fails the worker.

**Attention data parallelism.** For models whose adapter declares
`ModelAdapter::supports_attention_data_parallel_hicache` (GLM-5.3-Flash and
DeepSeek V4), each attention shard owns its radix tree, host pools, cache
controller and storage backend, bound to the shard's attention-TP CPU group;
argument resolution rejects the combination for every other model. Storage
keys use the attention-TP rank and size, so shards share page files. Per
iteration a shard polls completions, retries prefetches and admits with
load-back before the MLP sync; only the MLP sync crosses shards.

#### File storage

`HiCacheFile` uses an LRU evictor and page keys chained by SHA-256 within
a KV dtype namespace. For replicated MLA and compressed pages, rank zero
writes under rank-independent keys and every rank can read.

1. Device-to-host acknowledgement allows a backup worker to write locked
   pages. Ranks agree on the written prefix before unlocking.
2. On arrival, the query worker checks page existence across ranks.
   I/O workers prefetch the common prefix into host allocations. Completed
   pages enter the normal L2 load path.
3. Finishing a request terminates prefetch and releases unused allocations.

[Storage controls](RUNNING.md#file-storage-l3) travel through the scheduler.
Every rank applies them at the same step. Rank zero replies. Attach and
detach require an idle scheduler. Run `ctest -L hicache` for cache tests.

## Scheduling and execution

The scheduler is built from `Req`, `SchedulePolicy`, `PrefillAdder` and
`NewTokenRatioTracker`. Each request owns its rows, KV and recurrent leases
and cache locks, and belongs to exactly one `ReqList` (waiting, grammar,
launched prefill, chunked, decoding or deferred result); `move_requests` is
the only membership transfer, and `RequestRetirer` detaches terminal requests
and returns their release record. Waiting, chunked prefill, running and
finished is the normal path; retraction returns a request to waiting, and a
running abort defers release until its in-flight step completes.

| Control | Behavior |
|---|---|
| Scheduling policy (`--schedule-policy`) | `fcfs` default; `lpm`, `random`, `dfs-weight`, `lof`, `priority`, `routing-key`, `hrrn`; cache-aware policies fall back to FCFS without radix caching |
| Priorities | `--enable-priority-scheduling`; retraction by length or priority (`--retraction-policy`); a missing priority takes `--default-priority-value` under priority scheduling and otherwise ranks least preferred in priority retraction, tying on length |
| Admission | Budgets available and evictable KV, SWA, request rows and recurrent slots while holding the prefix lock |
| Prefill | Chunk and request caps and duplicate-prefix deferral |
| Retraction | Releases victims without insertion until the remaining requests fit; aborts the last request if it cannot fit. A decode (ordinary or speculative) that does not fit while requests finishing by length with the previous step (a decode or speculative round, or a prefill whose request asks for one token) still hold KV is not retracted: it runs the next round, after their release |
| Row order | EXTEND, MIXED, DECODE and IDLE keep their order through sampling, stopping and output events |

`--disable-overlap-schedule` selects the normal loop; the resolved
`no_buffer` recurrent strategy requires it. `--num-continuous-decode-steps` is
accepted and unused. A parked chunk blocks new prefill admission; queued
health probes acknowledge the live scheduler, while a lone probe still runs a
forward. `QVAC_GRID_SCHEDULER_TRACE` reports plans and admission without
changing results.

### Overlap and result ordering

The overlap loop launches step N+1 before processing step N, including
eligible extend and mixed batches. `ModelRunner::decode_relay()` owns the
`FutureMap`, generation-checked tickets and two in-flight results; model hooks
keep state placement and history. Grammar-free steps sample with their
prepared penalty snapshot; grammar steps wait for the predecessor's matcher
advance. Requests with a known output-length finish are excluded from N+1;
unpredictable stops drain normally. Host metadata and upload sources live
until collection. EAGLE tree moves use warmed `KvCacheCopy` descriptors and
a tiled copy kernel without host metadata readback.

Under NVIDIA Confidential Computing the shared pinned-memory capability check
selects pageable staging and `AsyncD2HCopyWorker` for readback, the
speculative `FutureMap` result readback (DSpark) included. The copy
worker keeps submitted inputs alive and fences its private stream even when a
callback fails after issuing part of a transfer.

### CUDA graphs

`CudaGraphRunner` owns ordinary decode capture and replay and
`CudaGraphBucket` selection. Models supply fixed inputs, padding and
attention metadata through `CudaGraphModel`; eligible batches pad to a
bucket, larger or unsupported batches run eagerly. Reserved row zero is the
capture sink. Ordinary decode replay staging uses the shared
`stage_graph_rows`: live rows fill the head of each buffer and only the
padded tail is reset.

`PrefillCudaGraphRunner` owns descending capture, synchronization, cleanup and
bucket selection. Prefill uses `BreakableCudaGraph`: dense work stays
captured across layers, while attention and recurrent cores run at eager
breaks with caller-owned outputs. Live metadata refreshes stable holders
before replay. Prepared EAGLE forwards also select prefill buckets.
A multimodal Qwen3.5 process rank captures one body per bucket that reads
input embeddings; text-only batches
embed their IDs (with the vocabulary all-reduce) eagerly and replay it.
`ModelCaptureMode` spans warmup and capture, so graph-only paths warm before
capture and nested prefill replay cannot start during capture; compile and
load never happen inside capture. Sampling stays outside target graphs.
Low-ratio DeepSeek decode graphs record causal SWA and compression metadata
in the attention backend's in-graph hook.

Graph runners given no pool (`BreakableCudaGraph`, `SpeculativeCudaGraphRunner`,
the `ModelRunner` decode and verify runners) capture into the process-wide pool
from `global_graph_memory_pool()`, so a later capture reuses memory that
previous captures released. Qwen4Exp and DeepSeek V4 graph runners use
model-private pools.

`GraphSharedOutput` (`model_executor/graph_shared_output.h`) is a
per-device FP32 logits buffer, sized to the widest verify forward
(`max_bs * speculative_num_draft_tokens` rows). The Qwen3.5 target-verify and
draft-extend graphs pass its leading rows as `next_token_logits_buffer`, and
the logits processor writes into them when the shape matches. Each bucket
therefore holds a view of the shared buffer instead of its own full-vocabulary
output.

### Collectives

The TP group normally tries FlashInfer/TRT-LLM fusion, packaged custom
all-reduce, optional Torch symmetric memory and finally NCCL. The decision
depends on workspace, dtype, size, peer access, NVLink and manifest coverage.
A package's `flashinfer_allreduce` table can prioritize the custom path
within a measured byte range.

**Workspace lifetime.** Ranks exchange CUDA IPC handles before model
construction and close them before releasing storage. Each `NcclGroup`
owns a `SymmetricWorkspaceRegistry`. Rank request digests must match before
allocation. Workspaces finalize before capture and close before the group.
Deterministic inference disables `TorchSymmMemCommunicator`. LM-head
shards use `MultimemAllGatherer` when supported and NCCL otherwise.

#### Moving rows between attention shards

With one attention rank per shard, [DpRowTransport](../src/distributed/dp_row_transport.cpp)
can gather MAX_LEN rows over NVLink. The return path depends on how the
experts are partitioned.

- **Tensor parallel.** Use the reduce-scatter half of the two-shot pull
  only when the full reduction would choose that same path. Without the
  multicast capability and both package records, use NCCL gather followed
  by all-reduce and `dp_scatter`.
- **Expert parallel.** Whole experts need only reduce-scatter.
  `ring_reduce_scatter` reads each peer's partials in ring order, rounding
  after each addition. The producer may write directly into `ring_stage`.
  The result must go elsewhere while peers still read that staging area.

NCCL's ring order depends on the interconnect. At startup, compare both
implementations on order-sensitive inputs at one row and the largest
supported slot. Enable the custom ring only if every rank gets identical
bytes at both sizes. Larger slots stay on NCCL.

NCCL keeps peer staging buffers for the communicator's lifetime. To limit
this allocation, Engram lookup and load-time expert resharding can use
`SymmetricAllToAll`. `ExpertLayoutStorage` copies directly between
peer-mapped slabs when switching layouts. `--disable-custom-all-reduce`
keeps these operations on NCCL.

## Attention data parallelism

`ParallelTopology` divides a tensor-parallel group into attention shards.
Expert parallelism is an independent partition. Each shard owns its
requests and attention state. The shards synchronize to execute shared
feed-forward layers.

`MLPSyncBatchInfo` combines graph, extend, health and shutdown votes.
Idle shards participate in collectives and process routed experts but
skip vocabulary projection for padding rows. With one attention rank per
shard and expert parallelism, an empty shard can keep eager `SUM_LEN`
prefill to avoid padding every shard to the same graph bucket.

Support is declared by the model adapter; shared resolution rejects every
other combination by name:

| Model | Attention DP | Speculation with DP | HiCache with DP | Prefill graphs with DP |
|---|---|---|---|---|
| GLM-5.3-Flash | Yes | NEXTN; DFLASH without HiCache | Yes | Yes |
| GLM-5.3 | Yes | NEXTN without HiCache | No | No |
| DeepSeek V4 | Yes | DSpark without HiCache | Yes | No |
| DeepSeek V4.1 | Yes | DSpark without HiCache | No | No |
| Qwen4Exp | Yes | NEXTN without HiCache | No | No |
| Qwen3.5 | No | | | |

With speculation, shards exchange prefill candidates before planning decode.
This keeps all shards in the same phase. `PrefillDelayer` gathers each
shard's readiness, load, queue depth and deadline status once per pass.
Every shard makes the decision from the same rows, avoiding disagreement
between local clocks. Admission checks the delay after budgeting memory
and before locking a prefix or scheduling a load. An existing chunked
prefill continues even during a delay. See [scheduling flags](RUNNING.md#scheduling).

| Component | Role |
|---|---|
| `ParallelTopology`, `NcclGroup::create_process_group` | Rank and group algebra, subgroup lifetime |
| `DataParallelController`, `DPBudget`, `LoadBalanceMethod` | Request and token budgets, routing and control destinations |
| `RequestReceiver` | Per-shard ingress, work and grammar queues |
| `MLPSyncBatchInfo`, `SchedulerDPAttnAdapter` | Leader-row reduction, local graph votes, decode-to-extend conversion |
| `ForwardBatch` DP padding (`prepare_mlp_sync_batch`, `post_forward_mlp_sync_batch`) | Common bucket and padding selection and restoration |
| `dp_gather_partial`, `dp_scatter`, attention-local vocabulary and logits | SUM_LEN and MAX_LEN row transport, DP logits and logprobs |
| `real_rows_scope`, `padded_extend_real_tokens`, `pad_with_zero_rows` | Attention runs on unpadded rows and zero-fills padding |
| `ParallelGraphCapture` | Enters every runner group's custom all-reduce capture |
| `can_replay_locally` | One eligibility check for dispatch and the DP prefill graph vote |

## Speculative decoding

`create_worker` selects the ordinary, EAGLE/NEXTN, DSpark, NGRAM or DFLASH
worker from the resolved `--speculative-algorithm`. Model factories construct
draft models and backends; shared selection never branches on model names.
EAGLE workers use typed target and draft runners; DeepSeek V4 and V4.1 use
the shared `DSparkWorker` with model hooks for the compressor, Engram history
and KV commits. `SpecTpSync` broadcasts rank zero's token values at the
sites `SGLANG_SPEC_TP_SYNC` selects (by default `init`: none at draft or
accept time).

| Algorithm | Families |
|---|---|
| EAGLE / NEXTN (draft carried by the checkpoint) | Qwen4Exp, Qwen3.5, GLM-5.3-Flash, GLM-5.3 |
| DSpark | DeepSeek V4, DeepSeek V4.1 |
| NGRAM (draft-free) | Qwen3.5 |
| DFLASH (external block draft, `--speculative-draft-model-path`) | Qwen3.5, GLM-5.3-Flash, Qwen4Exp |

Linear EAGLE steps use the `prepare_verify_commit_outputs` runtime recipe
for committed lengths, bonus tokens, recurrent commit steps and draft-extend
inputs. Shared `select_top_k_tokens`, `organize_draft_results` and the
tree-building helpers own score ordering, parent indexing, optional
hidden-state gather and the full, QLEN and bit-packed masks.
Root-inclusive verify width is typed through `ServerArgs`, attention, MoE,
logits and pool and graph sizing. Accepted-node KV moves keep request and
node order and slot-zero padding. Chain or tree mode, draft token count,
steps and top-k are explicit flags (`--speculative-num-steps`,
`--speculative-eagle-topk`, `--speculative-num-draft-tokens`); unsupported
combinations reject.

### Adaptive speculation

[AdaptiveController](../src/speculative/adaptive_spec_params.cpp) tracks
acceptance per batch size. `EagleWorker` selects a state before drafting
and updates the moving average when verification completes. With overlap,
the update lags one round. Each state owns its graph inputs, plans and
captures. Pools and KV reservations cover the widest candidate.

The cost policy chooses the step count `k` that maximizes expected output
tokens per millisecond, `(E[accepted | k] + 1) / round_ms(bucket, k)`.
Costs come from the GPU's `speculative_costs` table or timed graph replays
on rank zero. Rank zero broadcasts measured costs before serving.

- **EAGLE** periodically probes the smallest positive step when the policy
  chooses zero. Cost mode requires deterministic inference because verify
  width can change greedy outputs.
- **DSpark** on DeepSeek V4.1 needs [positive draft widths](../configs/speculative/cost-positive-drafts.json).
  Each pending result retains its round width even though the output stride
  is fixed. Calibration restores the Markov RNG offset.

### ReplaySSM verify

`--enable-linear-replayssm-spec` turns on ReplaySSM speculative verify for
GDN linear attention; it is off by default. Without the flag, the recurrent
verify either records [tuples](#tuple-verify) where the model enables them, or
writes the full FP32 state after every draft token (`intermediate_ssm`) and
the commit copies the accepted one. With it, each request keeps a ring of
compact records instead, and the commit folds accepted tokens into the
checkpoint. Flags are in [RUNNING](RUNNING.md#replayssm-verify).

| Step | Components |
|---|---|
| Storage | `MambaStatePool::reserve_replayssm_spec`, `GDNReplaySSMRing`; `reserve_speculative(..., intermediate_temporal=false)` |
| Verify | `GDNBackendCore::verify_core` → `gdn_replayssm_spec_verify` |
| Ring rows | `GatedDeltaBatch::replay_indices`, `ForwardStateSlots.ring` |
| EAGLE/NEXTN commit | `commit_mamba_states_after_verify(..., ring_indices)` |
| DFLASH commit | `HybridLinearAttnBackend::update_mamba_state_after_mtp_verify` |
| New request | `ModelRunner::begin_external_sequence` → `reset_replayssm_spec_row`, on the same stream before the first forward |
| Sizing | `KVCacheConfigurator`, `compute_replayssm_ring_bytes_per_request`; fixed ring bytes per request × (requests per worker + 1), no intermediate reservation |

The commit runs three launches plus the convolution rollback: advance the
cursors (`_advance_gdn_spec_cursors_kernel`), materialize due rows and track
snapshots (`gdn_replayssm_compact_commit_kernel`), finish
(`_finish_gdn_replayssm_circular_fold_kernel`), then
`_fused_conv_window_scatter_with_mask_kernel` for working and track slots and
the PLE commit. All five are Triton kernels listed in
`kernels/specs/python_kernel_modules.json` and compiled at run time by the
compile sidecar. The verify kernel compiles during graph warm-up, before
capture.

With an FP32 recurrent state (Qwen3.5) the EAGLE commit folds lazily: a
row's history stays in the ring until `write_pos + 2 × draft_tokens >
--linear-replayssm-cache-len`. DFLASH folds on every commit. Greedy outputs
may differ from the flag-off path at near-ties, so parity is judged with the
flag on.

For Qwen, the ring requires a linear chain and FP32 checkpoint state.
`handle_linear_replayssm` withdraws incompatible catalog defaults and logs
the reason. An incompatible explicit flag fails startup. See
[ReplaySSM settings](RUNNING.md#replayssm-verify) for backend and size limits.

GLM's KDA verify can record raw keys and values, FP32 per-key gates
and beta for each speculative row. The upstream KDA fold replays the
accepted prefix into the FP32 working checkpoint across all layers in one
launch. A tracked request can also save its state at the interval crossing.
The convolution uses its normal speculative windows. The positional records
are reused on the next verification. This requires
`--enable-linear-replayssm-spec`; the Triton and `nv_cutedsl` verify
backends both write the records.

### Tuple verify

A linear-chain GDN verify can record, for each draft step, the
recurrence's rank-one update instead of the full state: `u` (beta times the
value minus the key's read of the decayed state), the L2-normalized key `k`
and the log decay `g`, all FP32. The commit rebuilds the accepted state from
the request's pre-verify state with the `_recon_kernel` kernel, which applies
`h = fma(k, u, h * exp(g))` step by step with the same rounding as the verify
kernel, so the result is bit-identical to the copied snapshot. The tracked
state of a radix-cache request is rebuilt first, from the same pre-verify
state, then the working slot in place. Convolution windows keep their
speculative windows and scatter. The mechanism is newer than the pinned kernel sources: patch
`patches/sglang/0005-gdn-lossless-tuple-verify.patch` adds the verify-kernel
outputs and `_recon_kernel` to them.

| Step | Components |
|---|---|
| Storage | `MambaStatePool::reserve_verify_tuples` (`GDNVerifyTuples`: `u` [layers, rows, steps, HV, V], `k` [..., K], `g` [layers, rows, steps, HV]); `reserve_speculative(..., intermediate_temporal=false)` |
| Verify | `GDNKernelDispatcher::target_verify` with `CACHE_U_TUPLES` (Triton verify) |
| Replay | `replay_gdn_verify_tuples` (`gdn_verify_tuples.cpp`) |
| Commit | `commit_verify_states` (shared GDN metadata), `commit_speculative_states` (Qwen4Exp) |
| Sizing | `KVCacheConfigurator::compute_verify_tuple_bytes_per_request`; the scratch charge is tuple bytes per verify row |

There is no flag. A model adapter that uses tuples sets
`ModelMemoryLayout::speculative_verify_tuples` whenever its verify is a GDN
linear chain (`--speculative-eagle-topk` 1) on the `triton` verify backend
without `--enable-linear-replayssm-spec` (`gdn_verify_tuples_enabled`), for
NEXTN and DFLASH alike. Qwen4Exp's adapter does; Qwen3.5 keeps its snapshots
or ReplaySSM ring, and KDA verify never records tuples. A pool rejects tuples together
with snapshots, a ReplaySSM ring, a KDA layout or a draft tree. Per verify
row the tuples take `layers × steps × HV × (V + K + 1) × 4` bytes against
`layers × steps × HV × V × K × 4` for snapshots: at Qwen4Exp TP2 geometry
(36 GDN layers, 4 steps, 24 value heads, K = V = 128) that is 3.55 MB per
row instead of 226.5 MB. With automatic request sizing the configurator
spends part of the saving on requests; with
fixed slots it goes to KV.

### NGRAM

NGRAM proposes drafts from an n-gram corpus built from the request's own
tokens and from optional external corpora, with no draft model and no draft
KV pool; the target verifies the proposals as a token tree. The C++ trie,
suffix automaton, result builder and insert queue from the SGLang JIT kernel
package (`sglang/kernels/jit/csrc/ngram_corpus/`) are compiled ahead of time
as `qvac_grid_ngram_corpus`; their source hashes are checked against
`kernels/specs/ngram_corpus_sources.json`. Flags, the corpus endpoints and
their limits are in [RUNNING](RUNNING.md#ngram).

Each rank owns a `NgramCorpus`. `NGRAMWorker` reuses the target worker,
while `NgramDraftState` prepares proposals from unpadded history.
`NgramVerifyBuffers` holds the irregular tree. Only target verification
needs graph storage.

#### One NGRAM round

1. An ordinary target extend, without corpus insertion, seeds the
   accepted-token relay.
2. Decode splices unprocessed accepted tokens onto the unpadded input and
   output tails.
3. Pending corpus inserts are synchronized, then `batch_get` returns the
   proposals.
4. Positions and tree links are reconstructed, and TARGET_VERIFY runs through
   the target worker.
5. Shared EAGLE sampling applies grammar, penalties and logprobs.
6. Recurrent state is committed and accepted KV is moved.
7. New lengths are published, pre-verify tails are queued for corpus
   insertion, match states of departed requests are erased, and accepted
   tokens are relayed to the next round.

IDLE keeps its mode, and a cache flush resets transient corpus state. Verify
and commit share the forward-resolved working slots (`ForwardStateSlots`), so
the commit never reads a request mapping that overlap scheduling may have
recycled. NGRAM reserves irregular-tree scratch independently of the BFS
breadth, and padded recurrent rows clamp the live-token query.

`ExternalCorpusManager` allows one background load at a time. The
tokenizer manager chunks documents and routes controls to every rank.
The scheduler polls the loader and commits bookkeeping before rank zero
replies. Shutdown joins the loader before freeing the corpus. A cache
flush retains external corpora.

### DFlash2 target component map

DFLASH runs an external block-diffusion draft (DFlash or DFlash2, decided by
the draft checkpoint) against a target that captures auxiliary hidden states.
Qwen3.5, GLM-5.3-Flash and Qwen4Exp are targets; DeepSeek V4 and V4.1 reject
DFLASH at launch. The draft attention backend implements `fa3` and
`flashinfer`. The FA3 draft accepts BF16 and FP8 E4M3 KV. The FlashInfer
draft uses the compute dtype for KV. The compact draft window (`--speculative-draft-window-size`) and
the draft KV ring reject at launch. Launch flags are in [RUNNING](RUNNING.md).

| Component | Role |
|---|---|
| `DFlashWorkerV2` | Owns the staged target; extend captures the prompt context, decode runs one block round through the shared step protocol and `SpeculativeFutureMap` |
| Shared `create_worker` DFLASH branch | Builds target, then draft pools, backends and graphs, including target verify graphs at the resolved decode buckets |
| `resolve_server_args` DFLASH handler | Block size, window, sink, backend and ring resolution and rejections; covered by `qvac_grid_dflash_launch_args_smoke` |
| `DFlashExecutableModel`, `DraftTpModelWorker` | Registry-selected draft on a shared `ModelRunner` with target-owned context, vocabulary and TP group |
| `DFlashDraftConfig`, `draft_kv_ring_unsupported_reason` | Draft config, capture and window helpers; ring admission check |
| `DFlashDraftInputV2`, `DFlashVerifyInput` | Draft state, decode preparation, verify inputs and future relay |
| `ModelRunnerConfig::spec_aux_config`, `set_dflash_layers_to_capture` | Capture IDs from draft metadata; the target records next-layer residuals |
| `PagedAttentionBackend::plan_uniform_verify`, `PagedAttentionSpecInput` | Uniform verify CSR on paged backends, built during metadata init |
| FlashInfer sliding-window draft attention, `window_read` | Window plans for draft layers that inherit `--attention-backend flashinfer` |
| `Glm5NextExecutableModel::uniform_verify_graph_init` | GLM captures, DSA verify width from `uniform_verify_tokens()`, KDA verify snapshots, verify graphs |
| `SelectorDraftSampler` | Fixed-buffer selector proposals with staged sampling parameters |
| `build_speculative_verify_target_probs`, `SoftmaxTemp`, chain sampling | Filtered and plain verify probabilities, temperature softmax and chain acceptance |
| `ForwardStateSlots` recurrent commit | Commits accepted recurrent state from verify snapshots, or replays the pool's [verify tuples](#tuple-verify) |
| `alloc_for_spec_decode`, `page_aligned_decode_alloc_lens`, `add_spec_decode_headroom_pages` | Two-block reservation, page alignment and headroom |
| `FusedKVMaterializeHelper`, `table_qk_norm_rope_`, `table_rope_inplace` | Draft context KV materialization with the packaged norm and RoPE kernels |
| `KVLayerRouter`, `PlainPoolRouter`, `KVWriteLoc`, `PagedAttentionKvPool::store_prefix` | Routed and direct draft KV writes |
| `SpecTpSync`, candidate gather | TP sync policy and candidate gather on the target group |
| Retained-mass probabilities | Compiled by Inductor in the sidecar; the server replays the recorded launches |

Under attention DP, a single-rank CUDA draft captures on its local attention
group. When the live request count is at most the number of attention
shards, each active shard can replay its draft and idle shards can join
target verify replay. In denser rounds, the drafts run eagerly on every
shard if any shard fills its request slots. Otherwise active shards can
replay their drafts. Dense target verify replay requires every shard to be busy.
The target captures across the full TP group so idle ranks can join
verify collectives with discard rows. For targets that support idle verify,
the graph runner selects a compact graph by the largest local request count
and the total live request count. Its feed-forward buffer holds the sum of
the live token counts. Other eligible shapes use the normal padded bucket.

The draft projections use `batch_invariant::linear`, and the fused KV
materializer uses `batch_invariant::mm` with a row-major right operand, which
selects the persistent Triton kernel. DFLASH also selects the batch-invariant
RMSNorm and fused residual-add RMSNorm before graph capture.

## Multimodal serving

Shared CPU `MultimodalDataItem` and `MultimodalProcessorOutput` records carry
typed artifact identities, wide padded-ID sentinels and features separately
from real vocabulary IDs. Model processors derive image tokens, grids,
offsets and positions from checkpoint files. A byte-bounded LRU shares misses
and prompt-independent artifacts (`--mm-preprocess-cache-size-mb`);
generation-aware flushes clear it safely. Shared IO and processor executors
(`--mm-io-worker-num`, `--mm-processor-worker-num`) batch unique misses;
adapters own composition and resident vision-tower execution. Dense image
identities are BLAKE3 typed digests, including dtype, shape, geometry and
processor scope, and reach the radix cache's match and checkpoint paths.

A processor on a CUDA device (Qwen VL places it on `--base-gpu-id`) runs
each batch in a temporary memory pool released afterwards. The frontend
shares that GPU with a rank process, so a processor model may opt in to
redoing an image batch on the CPU when the device runs out of memory: the
cache is emptied, a warning is logged and the same processor built for the
CPU takes the batch. The Qwen VL processor opts in; video batches are never
retried.

Inline and base64 images and local files are supported. HTTP and HTTPS image
URLs are rejected at request parsing with HTTP 400. MessagePack inline tensor
bytes remain supported; serving exports CPU features once through Linux
memfd handles, rank zero forwards the handles and each rank owns a
copy-on-write mapping. A reader counter keeps the creator's descriptor until
every rank maps it, and process-group shutdown releases unconsumed exports.
Large messages travel as bounded multipart frames.

### Chat templates and output parsing

`TemplateManager` compiles the template once. A `chat_template` in default
kwargs overrides `--chat-template`, which overrides the checkpoint.
Request kwargs override individual defaults. `select_chat_parsers` resolves
[parser names](RUNNING.md#chat-and-sampling-defaults) before constructing
the runtime context.

`BaseFormatDetector` handles finished and streamed tool calls. Formats
with structural tags can constrain required, named or strict calls.
Without a tag, required and named calls use a JSON array schema.
For non-strict tools, `glm47` can constrain the whole turn with
`full_assistant_ebnf`. An explicit response format or grammar takes precedence.

### Vision backends

Qwen3-VL uses the shared vision backend factory with this CUDA selection:
FA3 on Hopper, FA4 on SM10x, Triton attention elsewhere
(`--mm-attention-backend` overrides). The Triton path launches the packaged
`prefill_attention` kernel with package-recorded block geometry. The visual
processor is independent of language-weight quantization.

### Video

Qwen3.5 vision checkpoints use the same scheduler, transport and resident
encoder for video and images. Video requests bypass the preprocessing
cache. The embedding cache and request items survive chunking and retraction.

1. `VideoDecoder` calls torchcodec C++ operators via LibTorch. Before the
   first decode, it verifies the [native libraries](BUILD.md#video-decoder-library)
   against the [video manifest](RUNNING.md#images-and-video). Both remain
   loaded for the process lifetime.
2. `preprocess_video` samples frames using the model's frame-count policy.
   It preserves source indices and frame rate through both resize stages.
3. `VideoProcessor` normalizes pixels, pads with the last frame and builds
   temporal patches with averaged timestamps.
4. `QwenVLImageProcessor` expands each span with timestamps and vision
   delimiters. It computes M-RoPE positions before transport.
5. The request carries frame offsets and one `video_grid_thw` per video.
   The vision tower encodes the grids and merges the resulting embeddings
   into the language input.

### DeepSeek V4.1 images

DeepSeek V4.1 accepts ordinary image input, alone or combined with DSpark
speculative decoding. The image processor follows Transformers 5.19.0, and
the checkpoint's own configuration supplies every dimension and image budget.

| Component | Role |
|---|---|
| `DeepseekV41ImageProcessor` (`make_deepseek_v41_processor`) | CPU BF16 patches, ordered inclusive spans and scalar positions |
| `DeepseekV41VisionModel` | Resident, replicated ViT and aligner; the shared `VisionAttention` with a model-owned split-half 2D rotary (`deepseek_v41_vision_rotary`) |
| V4.1 decoder MoE routing | The checkpoint's VL correction bias (`e_score_correction_bias_vl`) on image rows; fused sqrtsoftplus and log1p router with a `1e-20` normalization epsilon |
| Engram image residual mask | Current and predecessor IDs are remapped before token-map access |
| `DeepseekV41ServingModelAdapter` | Model-owned image content rendering and typed media: shared processor, resident encoder, merge and cache, and a typed image warm-up request at startup |

Every language TP rank holds the full checkpoint tower, and there is no vision
TP collective. Tower parameters register in the model's existing
`ModelWeights` before loading and memory profiling, so the tower shares the
target's weight residency. RMSNorm weights stay FP32. The aligner pads lower
and right, unfolds 3×3 CHW patches, then applies its two checkpoint linears
(`aligner.w1`, `aligner.w2`) with GELU. Start, newline and end embeddings come
from checkpoint vectors (`image_newline` and its siblings); every
corresponding language token ID stays the checkpoint's image token ID.

The image processor runs on the CPU in C++ without Python: the resize
reproduces Pillow 13.0.0 bicubic fixed-point coefficients, rounding and
clipping (license in `kernels/licenses/pillow.txt`).
`--image-processor-backend` must be `auto`. Processor identity, used for the
preprocess cache fingerprint, takes the HF-normalized architecture alias.

Shared multimodal contracts keep their defaults: an optional position
applier, empty or three-axis multimodal positions, and int32 predecessor
history with an explicit int64 opt-in per worker. Scheduler and radix-cache
IDs stay wide. V4.1 maps only model-owned IDs and short history tails before
narrowing (`deepseek_v41_language_ids`, `deepseek_v41_model_input_ids`).
Late-tail routing and input-logprob targets use the same mapped IDs.

With DSpark, image rows are encoded and remapped only in prompt EXTEND
forwards; DECODE and TARGET_VERIFY use vocabulary IDs. No draft stage has
vision, and the target's auxiliary features fill the draft KV through the
existing DSpark worker. Image prefill with speculation is a typed HTTP and
scheduler capability that is off by default
(`ImageSpeculativeMode::Unsupported`); the V4.1 serving adapter turns it on
(`ImageSpeculativeMode::PrefillOnly`) for DSpark only. There is no second
vision tower and no second engine.

Image prefill runs eagerly because breakable prefill graphs capture with
`supports_input_embeds=false`. Decode graphs, prefix caching and chunking
use their ordinary paths. Unless skipped, startup warmup exercises the
processor, encoder and cache with an image chat request.

## Model specifics

| Family | Model-owned structure | Package targets |
|---|---|---|
| Qwen4Exp | QSA, GDN, PLE, hyperconnections, FP8 or NVFP4 experts, NEXTN | SM90 |
| Qwen3.5 | MHA and GDN decoder layers, dense gated MLP, BF16 and ModelOpt methods, chain and tree EAGLE, images and video | SM90, SM120, SM121 |
| GLM-5.3-Flash | DSA and KDA attention, mHC, NVFP4, resident image tower, NEXTN | SM90, SM103 |
| GLM-5.3 | RoPE MLA with DSA, dense and MoE layers, block FP8 or ModelOpt NVFP4 experts, NEXTN | SM103 |
| DeepSeek V4 | C4 and C128 compression, mHC, specialized storage and cache commits, DSpark hooks | SM90 |
| DeepSeek V4.1 | Low-ratio compression, late SWA tail, Engram history, resident vision ([images](#deepseek-v41-images)), DSpark stages | SM90, SM103 |

The adapter declares what a family supports; shared resolution rejects the
rest at launch:

| Capability (`ModelAdapter`) | Families |
|---|---|
| `supports_eagle_draft` | Qwen4Exp, Qwen3.5, GLM-5.3-Flash, GLM-5.3 |
| `supports_dflash_target` | Qwen4Exp, Qwen3.5, GLM-5.3-Flash |
| `supports_adaptive_speculation` | Qwen3.5, DeepSeek V4.1 |
| `supports_attention_data_parallel` | Qwen4Exp, GLM-5.3-Flash, GLM-5.3, DeepSeek V4, DeepSeek V4.1 |
| `supports_torch_symm_mem` | Qwen4Exp, Qwen3.5, DeepSeek V4, DeepSeek V4.1 |
| `supports_fused_hc_kernels`, `supports_split_k_qsa_decode` | Qwen4Exp |
| `supports_linear_replayssm_spec` | Qwen3.5, GLM-5.3-Flash |
| `supports_swa_full_tokens_ratio` | DeepSeek V4, DeepSeek V4.1 |
| `supports_engram`, `supports_fused_indexer_prefill`, `supports_decoder_swa_bounded_replay`, `supports_two_batch_overlap` | DeepSeek V4.1 |

### Qwen

Qwen target and MTP decoder templates share attention, norms, MLP and
final-output ownership; Qwen4Exp adds its model-owned extensions and
hyperconnection mixing. Qwen3.5 constructs vision before language and keeps
checkpoint rotary parameters while `language_model_only` disables multimodal
positions. Qwen3.5 MTP resolves its own KV dtype from the shared
selector: explicit KV flags apply to the draft, and `auto` uses the draft
model's quantization. Shared Gemma norm parameters keep a shifted-weight
buffer and refresh it in place when weights load. Qwen image
plus MTP uses shared EAGLE per-request embedding rotation with model-owned
embedding bindings and M-RoPE deltas.

Qwen4Exp loads the shared `Qwen3VLMoeVisionModel` when the checkpoint
declares a `vision_config` (and not `language_model_only`), the launch omits
`--language-model-only`, and it is TP with one device per rank process and no
attention DP. The tower is
sharded over the TP group, reduces through the target's NCCL group, loads
before cache sizing so the free-memory measurement includes it, and takes
its attention kernel from the Qwen4Exp package (`--mm-attention-backend`).
Its rotary cache is reserved for the context length plus the speculative
margin with the text rotary caches. Under attention DP no tower loads, the
serving adapter creates no processor, and image requests are
rejected; the tower's weights stay charged in cache sizing, so both layouts
size the same pool. `--language-model-only` also leaves the tower and the
processor out, and sizes the pool as for a text checkpoint. The serving
adapter creates the shared Qwen VL processor from the same checkpoint
declaration, which also turns on the startup image warmup.

| Component | Role |
|---|---|
| `QwenExecutableModel::prepare_multimodal_inputs` | Shared `MultimodalEmbedding` merge (EXTEND, and MIXED through `MultimodalEmbeddingHooks::mixed`); media rows carry the processor's placeholder IDs so the PLE n-gram hash sees the image token |
| `QwenExecutableModel::encode_media` | Image items through the resident tower, one cached embedding per item |
| `qwen_positions.h` | Position layouts shared by the target, MTP draft and CUDA graphs |
| Per-slot M-RoPE deltas | Host deltas recorded at every prefill; a device table indexed by state slot, written on the forward stream only when it changes |
| `QwenTextModel::set_prefill_input_embeds` | Merged embeddings replace the token embedding for one prefill; the hyperconnection branches start from them |
| `QwenMtpModel` prefill with embeddings | The draft extends over the target's merged embeddings, rotated per request, with the tail token's embedding |

Positions are `[4, tokens]` inside the executable model: rows 0-2 are the
M-RoPE temporal, height and width positions and row 3 the sequence
position. Text rows hold the sequence position on all four rows, built by
one repeat. Rotary kernels read rows 0-2; KV capacity, QSA, the indexer and
the n-gram table read row 3. Captured prefill graphs and direct callers keep
`[3, tokens]`, where row 0 also serves as the sequence position. Prefill
chunks take the request's processor positions; decode, verify and draft rows
add the slot's delta to the sequence position on the rotary rows, inside the
decode, verify and draft CUDA graphs as well. A launch without image
requests keeps every delta zero and does no extra work.

Rows of image requests always carry embeddings, including chunks past the
request's images, so their prefill and MTP draft prefill run eagerly; text
batches keep the prefill CUDA graphs. A chunk boundary inside an image
takes that image's embedding slice from the per-item cache. NEXTN serves
image requests in prefill-only image speculation: the draft extends over the
merged prefill, and verify and decode use vocabulary tokens. The
split-prefill forward and DFLASH reject image requests.

### GLM-5.3

`glm_moe_dsa` is MLA with RoPE, DeepSeek sparse attention (DSA), three dense
layers and MoE layers. It shares the DSA pool, backend and top-k modules with
GLM-5.3-Flash; the pool descriptor selects the layout.

**Attention.** The pool stores raw FP8 rows of the latent and its RoPE tail,
and one FP8 index key per token (GLM-5.3-Flash pools its keys). FlashInfer
`rope_quantize` applies RoPE and quantizes the rows, a TMA kernel writes
them, and TRT-LLM sparse MLA reads them. `DsaIndexer` quantizes and stores
the keys, scores pages with DeepGEMM and selects the top-k with the paged
top-k v2 transform on decode and verify. Layers that
`dsa_layer_skips_topk` marks reuse the previous layer's selection. A prefill
whose sequences fit in `index_topk` skips the scores and runs dense MHA over
the expanded latent.

**Dense linears.** The package's `kernel_dispatch` entry `block_fp8_gemm`
selects DeepGEMM with packed UE8M0 scales. `Fp8LinearMethod` then
requantizes each [128, 128]-block weight to power-of-two scales at load, and
`DeepGemmAot::fp8_gemm_ue8m0` configures the SM100 kernel with DeepGEMM's
heuristic or, where the package lists one for the shape and row range, a
measured layout. The MLA absorption reads the checkpoint's FP32 scales
before that requantization.

**Experts.** `Fp8BlockFlashinferTrtllmMoEMethod` runs block-FP8 experts on
FlashInfer's TRT-LLM MoE with fused routing and weights in the BlockMajorK
layout; NVFP4 experts run on the NVFP4 TRT-LLM method. With `--ep-size`,
each rank loads a contiguous block of experts, the router selects over all of
them and the kernel runs the block at its expert offset. Every rank loads the
NVFP4 input scales of all experts, so activations quantize alike on each. The
NEXTN layer's BF16 experts in the NVFP4 checkpoint are requantized to block
FP8 at load.

**Attention DP with one attention rank per shard and EP equal to TP:**

- The shared expert holds its full weights on every rank and runs on the
  rank's own rows, beside the gather and the routed experts.
- Decode and verify rows move through
  [`DpRowTransport`](../src/distributed/dp_row_transport.cpp): a pull
  all-gather and the reduce-scatter half of the custom all-reduce. This model
  accepts the reduce-scatter's summation order at every size.
- The packaged router GEMM takes up to 32 gathered rows in one call
  (`consumer_max_m` in the package record; 16 for a shape without one).
- With block-FP8 experts, gathers of up to 16 rows per rank mark the padding
  rows of shorter shards, and the experts skip them.
- A large packed prefill computes its router logits and quantizes its rows
  on the rank that owns them, then gathers codes, scales and logits.

**All-reduce fusion.** Without attention DP, all-reduce, residual and
RMSNorm run as one kernel: `FlashinferMnnvlAllreduce` over an NVLink
multicast object on SM10x, or the TRT-LLM fusion on SM90. Ranks exchange the
workspace as POSIX file descriptors over a Unix socket. Without NVLink
multicast the steps run separately.

**NEXTN.** The draft is the checkpoint's extra decoder layer with its own
one-layer DSA pool on the target's token slots, sharing the embedding and LM
head. With `index_share_for_mtp_iteration`, draft steps after the first reuse
its top-k selection. Draft chain, target verify and draft extend replay CUDA
graphs per decode bucket; a batch above the largest bucket runs eagerly.

### GLM-5.3-Flash

GLM builds its absorbed MLA weights in its model load phase, before
quantization transforms any module, and constructs its final norm and head
after the decoder layers. The NVFP4 method keeps swizzled scale parameters and
a Marlin workspace. Shared-expert fusion is disabled before layer allocation
when precisions differ. The NEXTN draft drops ModelOpt FP4 for its decoder
layers and keeps BF16 expert storage. Image plus NEXTN carries target-produced
embedding slices through `SpeculativePrefillRequest` to the draft, which
embeds only appended vocabulary tails; verify and accepted-token extend use
vocabulary tokens without rerunning the encoder. GLM eager EAGLE reserves DSA
static-width metadata independently of CUDA capture, and the pooled indexer
publishes selected physical slots even when MHA consumes no top-k output. The
pooled indexer uses UE8M0 query and key scale rounding.

With attention DP and expert parallelism, the NVFP4 target and BF16 NEXTN
draft load the contiguous range of routed experts owned by each EP rank.
The standard MoE dispatcher maps global expert IDs to local indices. For the
H100 catalog layouts, Humming groups local routes and derives the gate/up
and down GEMM plans from each rank’s expert count, projection dimensions
and checkpoint scales. The compile sidecar prepares both plans before graph
capture. Select the Marlin expert path with `--moe-runner-backend marlin`. Each
expert's intermediate width is sharded across its MoE TP group. Shared
experts use the full TP group, and their partial outputs join the routed
outputs before the layer reduction. NEXTN selects its Triton kernel
configuration by the local expert count and intermediate width. The
external DFlash2 draft uses the attention TP group.

On SM90, pooled NoPE DSA resolves `auto` to BF16. The GLM-5.3-Flash NVFP4
H100 80 GB TP4 and TP8 catalog entries select E4M3 KV for the target and
NEXTN draft. An E4M3 cache uses FlashInfer sparse MLA for absorbed prefill,
decode and target verification. Each query's physical top-k slots form a page
table with page size one. FlashInfer reads the per-tensor-scaled E4M3
latents with BF16 queries. Sparse prefill reads aligned token and head strides
directly from the absorbed query and writes a token-major output. Short eager prefill uses expanded BF16 MHA.
Index keys retain their FP8 values and FP32 group scales, and the compressor
keeps its BF16 tail. The DFLASH drafter has a separate paged MHA pool.
Capacity planning accounts for each pool at its resolved storage dtype.

On SM103, block-FP8 checkpoints run on the TRT-LLM FP8 experts and the
DeepGEMM dense linears of GLM-5.3. The `nv_cutedsl` KDA verify kernel also
applies the gated output norm and writes the ReplaySSM ring. Prefill graphs
run the causal convolution of Q, K and V as one packaged CUDA kernel.

### DeepSeek V4 and V4.1

Shared `complex_rope_out` writes rotated query heads into caller-owned padded
storage with an optional head norm; package selectors provide dtype, head
and rotary dimensions, and missing specializations reject.
`AttentionHeadPadding` keeps padding zero. Shared complex RoPE keeps complex
frequency storage and a separate real rotary cache.
`QVAC_GRID_MEMORY_PROFILE_TRACE` prints storage sizes and profiling memory
readings without changing them.

Shared `EngramConfig` and `EngramEmbedding` (`--engram-config`) place
DeepSeek V4.1's Engram tables on the GPU by default, use peer reads inside a
TP NVLink domain and keep CPU placement explicit. `PeerDeviceMemory` owns VMM
device allocations and peer mappings; the peer-gather kernel compiles
through the sidecar. Unsupported replication and DP lookup layouts reject,
and infeasible default sizing rejects with the byte shortfall.

DeepSeek V4.1 loads contiguous EP expert shards and derives the TP layout
from the same MXFP4 checkpoint. With `--moe-runner-backend humming_adaptive`,
ranks use TP for short routed batches and for eager prefill with one active
DP rank, and EP for wider batches, grouping sorted routes by local expert.
The selector uses the common graph geometry at capture and the live local
count in eager execution. Switching layout exchanges a layer's packed experts
between every rank, and the next captured step switches back, so an eager
prefill keeps the loaded layout until
`--moe-layout-prefill-switch-tokens` prompt tokens (default 65,536) have been
prefilled since the last decode step
([ExpertLayoutPrefillPolicy](../include/qvac_grid/layers/moe/adaptive_expert_layout.h));
zero switches on every preference. The DSpark draft uses TP Humming. The layer
boundary returns each rank's rows in its NCCL reduce-scatter receive slot.

An EP step of that runner takes the router's global expert IDs and returns
its rows unfinalized. For a decode-sized batch (33 to 4,096 routed slots)
the package's route permutation launch reads the dispatcher's
global-to-local table itself, so one launch gathers the local IDs, scales
the route weights and writes the expert offsets and the inverse permutation;
other sizes keep the dispatcher's gather, the sort and the packaged permute
preparation. The layer boundary then finalizes the rows with the fused
kernel described under two-batch overlap (routed experts accumulated in FP32
in top-k order, rounded to BF16, plus the BF16 shared shard), and where the
return is the ring-ordered sum over the pull plane that launch writes
straight into the rank's staging memory there. Each of these equals the
separate gather, multiply, post-reorder, addition and staging copy bit for
bit.

The V4.1 indexer stores FP8 keys, except with a package that declares
the SM100 FP4 indexer (`kernel_dispatch` `dsv41_indexer`, the B300
package): there the index cache keeps FP4 keys and 128-slot pages,
written by the package's fused index-K store and scored by DeepGEMM's FP4
paged MQA logits.

During target verification the paged MQA
indexer can score consecutive queries of one request as a group: the WGMMA
kernel reads one KV tile and applies each query's own weights and causal
length, and each query keeps its own score row and top-k selection. Ordinary
decode and variable-width groups use the single-query launch. The FP32 top-k
uses a length-bounded upcast, compiled by the sidecar. Eager prefill keeps the
BF16 reduction output through candidate block selection and token top-k. The
fused dense prefill scorer computes BF16 scores and the 32-head weighted sum
in one Triton launch, with head shape and tile sizes from the package;
`--enable-fused-indexer-prefill` and `--disable-fused-indexer-prefill` choose
between it and an ATen GEMM plus head reduction.

The grouped output absorb (`o [T, G, D] x wo_a [G, R, D]`) runs the einsum's
batched GEMM into a strided token-major `[T, G, R]` destination that `wo_b`
reads directly, producing the einsum's exact values
(`qvac_grid_deepseek_v41_wo_a_token_major`).

### Two-batch overlap

DeepSeek V4.1 can overlap communication and computation during eager
prefill when attention DP, EP and TP have the same size greater than one.
The [H100 defaults](RUNNING.md#deepseek-v41-flash) enable this for selected
DSpark layouts. Use `--enable-two-batch-overlap` or `--disable-two-batch-overlap`
to override the profile.

1. **Split.** Each rank picks the sequence boundary nearest half its tokens.
   If the smaller share is below `--tbo-token-distribution-threshold`
   (default 0.48), split the long sequence at the token midpoint. Zero keeps
   sequence boundaries. The TP group checks the split once per forward.
2. **Overlap.** Run each child's gather and reduce-scatter on a communication
   stream. The first child's shared experts overlap the second gather.
   Its reduce-scatter overlaps the second child's shared experts.
3. **Preserve arithmetic.** Store gathered rows in adjacent slices to keep
   the parent GEMM shape. Attention, sparse indexing and DSpark feature
   capture use parent rows. Row-wise stages use the parent's kernel choices
   for each child.
4. **Finalize.** With `--enable-tbo-fused-moe-finalize` and
   `humming_adaptive`, accumulate routed experts in FP32 in top-k order,
   round to BF16 and add the BF16 shared shard before reduce-scatter.
   `--disable-tbo-fused-moe-finalize` uses separate reorder and ATen addition.

Only full chunks with equal child sizes on every rank qualify. Empty
children, mixed modes, compacted late layers, tensor-parallel expert steps,
decode and verify use the ordinary schedule.

## Completion benchmark gate

The gate compares QVAC Grid only with SGLang, on the same host, checkpoint
and parallel layout, with kernels built from the same source commit. Both sides
use identical prompt token IDs, prompt and output lengths, batch and
concurrency levels, cache limits, warmup and sampling, and identical explicit
flags; the defaults catalog must not make the two launches differ. Backend
selections must match too: a profile that forces a non-default backend (for
example Marlin MoE) measures only that backend, not the default. Outputs are
checked before performance is interpreted. Cold compilation and cache
construction are reported separately.

| Metric | Requirement (QVAC Grid / SGLang) |
|---|---|
| Prefill and decode throughput | At least 0.95x |
| Time to first token, inter-token and end-to-end latency percentiles | At most 1.05x |
| Peak GPU memory per rank | At most 1.05x |
| Scaling across batch size and concurrency | Each measured level meets the bounds above |

A change whose only open problem is performance may merge when every gap is
stated in the change description with its numbers, cause and owner.
Correctness gaps and crashes block, except DeepSeek and GLM token and logprob
differences, which are informational (see below). Changes that cannot affect
execution (documentation, tests, build tooling) need no GPU gate.

Correctness rules:

- Qwen: greedy tokens and logprobs must be exact. Concurrency 1 is compared
  directly. Higher concurrency uses a fixed submission order and identical
  partitions, because free-running arrival grouping can change the
  computation. Changes to shared code require exact Qwen results.
- DeepSeek V4 and DSpark: ten QVAC Grid launches and ten independent cached
  reference launches; per-prompt token and logprob pass rates are compared
  with the reference's leave-one-out rates, using the distance criterion and
  a 0.05 logprob floor.
- DeepSeek and GLM token and logprob comparisons are informational; build,
  CPU tests, throughput and memory decide those paths.

The report gives prefill and decode throughput, TTFT, ITL and end-to-end latency
percentiles, per-rank peak memory and batch and concurrency scaling, each as a
QVAC Grid / reference ratio, with the exact commands, revisions, resolved
settings and raw result locations. HTTP measurements include frontend and
scheduling costs. Synthetic fixed-shape executables are diagnostics; they do not
replace serving measurements. The gate tooling is described in the [gate
guide](../tools/refactor_gate/README.md) and the [benchmark tooling
guide](../tools/benchmark/README.md).
