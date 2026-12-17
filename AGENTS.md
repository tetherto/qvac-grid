# Contribution rules

These rules apply to every change, whether a person or an agent writes it. A
change that breaks one of them is not merged. "Upstream" means the pinned
SGLang revision this project ports (see the
[completion benchmark gate](docs/ARCHITECTURE.md#completion-benchmark-gate)).
Deviations from upstream, open performance gaps and their evidence belong in
the pull request description; the repository keeps no separate records.

## 1. Match upstream performance, and beat the fastest engine

Everything integrated must perform at least as well as upstream SGLang on the
same host, checkpoint, parallel configuration and workload. Faster is fine.
Slower is a regression and does not land, not even behind a flag. Upstream is
the floor, not the target: where vLLM or another engine serves the same model
and configuration faster, or with lower latency or memory, the goal is to
match and then beat it, and that comparison is reported next to the upstream
one.

A metric within 5% of upstream counts as matching: throughput at least 0.95x
upstream, and latency or peak memory at most 1.05x. A change whose only open
problem is performance may still merge; each remaining gap beyond 5% is then
listed in the pull request with its numbers, cause and owner. Correctness gaps
always block.

- **Correct first.** Outputs must match upstream (identical token IDs for
  greedy decoding, matching distributions for sampling) before any performance
  number counts. Where upstream itself is not deterministic for a
  configuration, outputs must stay within upstream's own run-to-run variation.
  A faster design taken from vLLM or elsewhere does not relax this: a change
  that alters numerics (lower precision, approximations, different sampling
  semantics) needs explicit maintainer approval.
- **Measure like for like.** Use the
  [completion benchmark gate](docs/ARCHITECTURE.md#completion-benchmark-gate):
  identical prompt token IDs, prompt and output lengths, batch and concurrency
  levels, parallel settings, cache limits, warmup and sampling on both sides.
- **Every metric counts.** Prefill and decode throughput, time to first token,
  inter-token latency, end-to-end latency percentiles, peak GPU memory per
  rank, and scaling across batch size and concurrency. Improving one metric
  while another regresses is not a pass.
- **Show the evidence.** The pull request gives the QVAC Grid-to-upstream
  ratio for every metric, with the exact commands, revisions, configuration
  and raw result files.
- **No benchmark-only paths.** What is measured is what users run. Code must
  not special-case the gate's prompt lengths, token IDs, batch sizes or request
  pattern.
- Changes that cannot affect execution (docs, tests, build tooling) need no
  benchmark run; the pull request says so.

## 2. Generic for any machine, hardware, model and configuration

Code must not assume a particular setup. Each of these comes from the
checkpoint, the registry, the kernel package, command-line flags, or the
hardware at run time:

| Never hard-code | Take it from |
|---|---|
| Paths, hostnames, users, install locations | Flags, CMake cache variables, the environment |
| GPU count, device indexes, memory size, interconnect (NVLink, PCIe) | CUDA and NCCL queries at run time, `CUDA_VISIBLE_DEVICES` |
| GPU architecture | The build target and the package manifest (one package per architecture), never `if sm90` in runtime code |
| Model architecture, layer, head, expert and vocabulary sizes, dtypes, quantization | `config.json`, the checkpoint, the model registry |
| Tensor-parallel size, batch sizes, CUDA graph buckets, context length, cache sizes, sampling, speculative settings | Command-line flags named after upstream's server arguments |

- **Model code stays behind the model.** Model-specific logic lives in that
  architecture's `ModelAdapter` and model classes. Shared code (scheduler,
  memory pools, `ModelRunner`, HTTP, IPC, sampling) never branches on a model
  name.
- **Kernel specializations are data.** A kernel built for fixed shapes is
  listed in `kernels/specs/`, recorded in the package manifest with what it is
  specialized for, and selected at startup by matching the configuration.
  Runtime code does not hard-code a kernel file for one model, TP size or
  shape.
- **Unsupported means rejected, loudly.** If no package or code path covers a
  model, GPU, parallel layout or option, the server refuses to start, or
  rejects the request, with a message that names what is missing. It never
  silently takes a slower or less exact path, and never falls back to Python
  or in-process JIT compilation.
- **Runtime-compiled kernels stay out of packages.** FlashInfer, DeepGEMM and
  kernels whose compiler is Python (Triton, CuTe DSL, TileLang) are compiled
  at run time only, in a separate process, with the build's pinned toolchain
  ([details](docs/ARCHITECTURE.md#python-dsl-kernels-compiled-at-run-time)).
  Their shared libraries and cubins are never committed or packaged: packages
  carry pinned, hashed runtime recipes, every package declares
  `triton_runtime_compile`, and DeepGEMM instantiations are derived from the
  call and the device as upstream derives them.
- **Flags, not environment variables.** User-facing behavior is set with
  command-line flags that mirror upstream's. Environment variables locate files
  or enable debugging, and a debugging variable must not change results.
- **Do not add special cases.** Each package covers one GPU architecture, and
  most cover one tensor-parallel size (for example the TP2-only Qwen4Exp
  kernels on SM90). A change that touches one of these generalizes it, or at
  least leaves it no more specific than before.

## 3. Upstream's architecture as the base, the fastest design as the choice

The port has upstream's structure and is as generic as upstream. That
structure is the base, not a limit: where vLLM, another engine, or an opt-in
mode of upstream has a faster or better feature, kernel, schedule or behavior
for the same job, use it. Examples: prefill CUDA graphs where upstream runs
prefill eagerly, a lower-latency all-reduce (NVLS or symmetric memory), a
larger prefill batch, a better speculative verify policy. Build it into the
shared, upstream-shaped components (no model names in shared code), keep
outputs correct per section 1, measure it on the gate against both upstream
and the engine it comes from, and describe the deviation, its source and the
evidence in the pull request.

- **Same components, same boundaries.** Tokenizer manager, scheduler,
  `ScheduleBatch` to `ForwardBatch`, `ModelRunner`, model classes, the
  request-to-token, KV and recurrent-state pools, the radix cache, and the
  server arguments each correspond to their upstream counterpart and use the
  same names for the same concepts.
- **Port the abstraction, not the instance.** Where upstream handles a concern
  generically (the model registry, attention backends, forward modes,
  quantization methods, parallel groups, sampling and grammar backends), port
  that mechanism, not only the one case the current model uses.
- **Same API behavior.** API responses, sampling-parameter precedence, stop
  conditions, error handling and limits behave as upstream's do. Internal
  policies (scheduling, batching, preemption, graph capture, communication)
  follow upstream unless a faster or better design exists, per the rule above.
- **A new model follows upstream's model.** Add a registry entry, a
  `ModelAdapter`, model classes that follow the upstream model file, and an
  AOT kernel package. Supporting it must not require branches in shared code.
- **Deviations are justified.** Differ from upstream only where the no-Python,
  ahead-of-time design or C++ requires it, where a faster or better design
  exists, or for built-in per-model and per-GPU defaults. Each defaults entry
  in `configs/model_defaults/` states its measured reason, and any
  user-supplied flag overrides it. Upstream comparisons use identical explicit
  flags on both sides. Users see the same behavior either way.
- **Match the architecture, not the slowdowns.** Mirror upstream's components,
  boundaries and abstractions, but do not port an upstream choice whose only
  effect is to make serving slower (for example a scheduling delay, an extra
  synchronization, or disabling a graph or kernel path). Leaving it out is
  allowed when outputs stay correct per section 1 and the API behaves the
  same; measure the gain on the benchmark gate and describe the omission in
  the pull request. Anything that affects correctness, memory safety or the
  API is always ported.

## 4. Standing constraints

- **Runtime boundary.** The serving process runs no Python, no compiler, no
  NVRTC and no driver PTX JIT, and runs with `CUDA_DISABLE_PTX_JIT=1`
  ([runtime boundary](docs/ARCHITECTURE.md#runtime-boundary)). A separate
  compile sidecar process builds FlashInfer, DeepGEMM, Triton, TileLang and
  CuTe DSL kernels.
- **Upstream kernels.** Use upstream kernels by default. A first-party or
  compatibly licensed alternative is tested end to end on the target benchmark
  before adoption, which requires a measured gain and either a bit-identical
  CTest on captured operands or maintainer approval of the numerical change.
  Record its source, license and notices, and keep both implementations
  selectable by flag. The C++/CUDA kernels (sgl-kernel, SGLang's JIT kernels,
  FlashMLA) are compiled ahead of time from the pinned sources through
  `kernels/specs/` and verified by SHA-256 in the package manifest
  ([`kernels/BUILD.md`](kernels/BUILD.md)). Modules are compiled and loaded
  before CUDA graph capture. Generated FlashInfer binaries live only in an
  external cache, keyed by recipe, GPU architecture, upstream sources and
  toolchain, with verified SHA-256 provenance. Operations without a compiled
  kernel use LibTorch/ATen.
- **Tests.** New behavior comes with a test registered in CTest with the right
  labels. A test whose inputs are missing reports itself skipped, not failed
  ([`tests/README.md`](tests/README.md)).
- **Docs.** A change that alters behavior, build steps, flags or layout updates
  the affected docs in the same pull request. Docs describe the current state;
  history and measurements belong in pull requests.
- **Names.** First-party names use `qvac_grid`, `QVAC_GRID_` and `qvac-grid`.
  Names that belong to upstream (SGLang, sgl-kernel, their macros, operators,
  packages and environment variables) keep upstream's spelling.

## Before submitting

- [ ] Outputs match upstream for the affected paths.
- [ ] Performance is at least upstream's on every metric (within the 5%
      tolerance), with the evidence attached, or the change cannot affect
      execution. Any larger gap is listed in the pull request.
- [ ] Nothing assumes a particular machine, GPU layout, model or
      configuration; unsupported cases are rejected with a clear message.
- [ ] Where vLLM serves the same configuration, its numbers are reported too,
      and a faster vLLM design was considered.
- [ ] The design follows upstream's components, and any deviation (including
      designs taken from vLLM) is described with its source and evidence.
- [ ] Tests and docs are updated.
