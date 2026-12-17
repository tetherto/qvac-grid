# Refactor gate

The refactor gate compares a candidate QVAC Grid revision with an SGLang
reference server, and optionally with a base QVAC Grid revision, on one GPU
host. It builds the trees, runs the CPU CTest suite, launches the
production servers with identical explicit flags, and checks token and
logprob parity, HTTP performance and per-rank peak memory. `gate.py` only
orchestrates:
measurement uses the existing tools in [`tools/benchmark`](../benchmark/README.md)
and `tools/upstream_reference`, and no serving code changes. The gate is a
short check; it does not replace the full
[completion benchmark gate](../../docs/ARCHITECTURE.md#completion-benchmark-gate).

`refactor_gate.sh` runs `gate.py`, or `parallel.py` when `--placements` is
given.

## Modes

| Mode | Flags | What runs |
|---|---|---|
| Against the reference | `--vs-upstream --candidate REV` | Builds only the candidate and runs its CPU CTest, then compares candidate launches with cached reference launches for each model and TP size. No base build or launch |
| Quick | `--quick --base REV --candidate REV` | QVAC Grid only: base and candidate builds, CPU CTest on both, then short parity, performance and memory checks. No reference servers |
| Full | `--base REV --candidate REV` | Base and candidate launches in measurement windows between two reference launches, with parity, performance, performance against the reference, memory, HTTP traffic and shared-code checks |
| Reference only | `--upstream-only` | Fills the reference cache; builds and launches no QVAC Grid code |

`--vs-upstream` and `--upstream-only` use the quick cells and probes.
`--kernel-trace` adds a kernel-sequence comparison to the full mode.

```sh
tools/refactor_gate/refactor_gate.sh --vs-upstream \
  --repo <checkout> --candidate <commit> --slot <slot> \
  --models glm5_next --host-profile <profile> --gpus any:4 --out <new-directory>
```

## Options

`--models`, `--gpus` and `--out` are required. `--candidate` is required
except with `--upstream-only`, and `--base` except with `--vs-upstream` or
`--upstream-only`.

| Flag | Default | Meaning |
|---|---|---|
| `--models A,B` | | Profile names from `--profiles` |
| `--tp N` | every TP in the profile | Run only this TP size |
| `--gpus LIST` or `--gpus any:N` | | Explicit physical GPU indexes, or the first N idle, unclaimed GPUs |
| `--out DIR` | | Report directory; must not exist |
| `--candidate REV`, `--base REV` | | A Git revision of `--repo`, or a source directory |
| `--slot NAME` | | Keep an incremental candidate build tree per slot (below) |
| `--upstream-launches N` | profile `upstream_launches`, else 2 | Independent cached reference launches; at least 2 |
| `--candidate-repeats K` | profile `candidate_repeats`, else 1 | Independent candidate launches (`--vs-upstream` only) |
| `--upstream-start I`, `--upstream-stop J` | 0, all | Collect reference cache indexes `[I, J)` (`--upstream-only` only) |
| `--logprob-tol` | 0.05 | Logprob tolerance floor in `--vs-upstream` parity |
| `--memory-tol` | 1.05 | Maximum candidate-to-reference per-rank peak memory ratio in `--vs-upstream` |
| `--windows` | 2 | Full mode: measurement windows (base, candidate, candidate, base) |
| `--repeats` | 1 | Full mode: minimum repetitions per performance cell; each cell has at least 50 requests regardless |
| `--startup-timeout` | 1800 | Server readiness timeout in seconds, including cold reference compilation and autotuning |
| `--kernel-trace`, `--nsys PATH` | off, `nsys` | Full mode: Nsight kernel-sequence comparison |
| `--host-profile NAME` | | Entry in the host profile file |
| `--hosts FILE` | `hosts.json` next to `gate.py` | Host profile file |
| `--profiles FILE` | `profiles.json` next to `gate.py` | Model profile file |
| `--exact-profiles` | off | Use `profiles.json` as written: the host profile's `models` and `profiles` overrides do not apply |
| `--build-preset` | host `build_preset`, else `release-sm90` | CMake configure preset |
| `--upstream-revision` | `PIN` in `gate.py` | Full 40-character revision of the oracle |
| `--upstream-source`, `--upstream-venv` | | Reference source tree and its installed environment |
| `--upstream-tree-manifest` | | `git ls-tree -r` output of the oracle revision, for a source archive without Git |
| `--build-venv` | `--upstream-venv` | Environment for the build and the compile sidecar, with the same locked dependencies |
| `--toolchain` | | Toolchain directory; locates CUDA and the build dependencies |
| `--root` | `gate` in the home directory | Gate state: build trees, caches, reference cache, scratch |
| `--repo` | `repo` next to `gate.py` if present, else this checkout | Repository that resolves Git revisions |
| `--claims`, `--priority-dir` | host `claims`, `priority_dir` | GPU claims file and waiting-gate priority directory |
| `--owner` | | Owner label written in GPU claims |
| `--cpus` | 8 cores per claimed GPU in the host's `server_cpu_range` | Server CPU affinity |
| `--build-cpus` | host `build_cpus`, else `0-63` | CPUs for builds and CPU CTest |
| `--port` | 31940 | Server port; the full-mode traffic harness also uses the next port |

The defaults of `--toolchain`, `--upstream-source` and `--upstream-venv`
describe one deployment's layout; pass them explicitly.

## Deployment configuration

The host profile file (`--hosts`) maps profile names to machine resources.
The shipped `hosts.json` holds examples without SSH destinations: copy it to
a deployment-owned file, set each `host`, and adjust the CPU ranges, GPU
limits, CUDA location and checkpoint paths. Profile names identify
configurations, not network hosts.

| Host key | Meaning |
|---|---|
| `host` | SSH destination for parallel dispatch; an unset destination is rejected before dispatch |
| `models` | Checkpoint path per model (or per profile `checkpoint` alias) |
| `allowed_gpus` | GPUs the gate may claim; `any:N` picks only from these, and other explicit indexes are rejected before any build or claim |
| `server_cpu_range` | `[first, end)` cores for servers, 8 per GPU |
| `build_cpus` | Cores for builds and CPU CTest |
| `claims`, `priority_dir` | Claims file and priority directory |
| `build_preset` | CMake configure preset; the preset's `binaryDir` and `QVAC_GRID_CUDA_ARCH` select the build directory and the Torch architecture |
| `cuda_home` | CUDA toolkit root for builds and servers; without it, the build environment's `nvidia/cu13` wheel |
| `profiles` | Per-model overrides of `profiles.json` entries; applied only when `--profiles` is the checked-in `profiles.json` and `--exact-profiles` is off |
| `image_profiles` | Launch and workload settings for `image_probe.py` |

The model profile file (`--profiles`) defines each comparable launch.

| Profile key | Meaning |
|---|---|
| `model` | Checkpoint path; with the checked-in `profiles.json`, the host's `models` entry of the same name replaces it |
| `checkpoint` | Alias resolved through the host's `models`, so several profiles can share a checkpoint |
| `tp` | Supported TP sizes |
| `common`, `native`, `upstream` | Flags for both servers, for QVAC Grid only and for the reference only |
| `environment` | Extra server environment; may not set `CUDA_VISIBLE_DEVICES` |
| `spread` | Nondeterministic outputs: compare against the reference spread instead of exactly |
| `spread_tp` | TP sizes treated as `spread` in the full mode only |
| `upstream_launches`, `candidate_repeats` | Default launch counts |
| `parity_pass_rate` | `--vs-upstream`: use the leave-one-out pass-rate rule (below) |
| `parity_informational` | Record the token and logprob verdict without failing on it |
| `speculative_counters` | Require speculative acceptance counters in every probe cell |
| `oracle_revision` | The profile rejects any other `--upstream-revision` |

| File | Contents |
|---|---|
| `profiles.json` | Default profiles `qwen3_5` (TP1, TP2), `qwen4_exp` (TP2), `deepseek_v4` (TP4), `glm5_next` (TP4) and `deepseek_v41` (TP8), the NEXTN variants `qwen3_5_nextn`, `qwen4_exp_nextn` and `glm5_next_nextn`, and the DSpark variant `deepseek_v41_dspark` |
| `profiles-b300-nextn.json` | GLM-5.3-Flash TP2 NEXTN for an SM10x host, with no backend, cache or graph flags, so each server selects its own |
| `profiles-b300-v41.json` | DeepSeek V4.1 Flash TP4 on B300 (`--models deepseek_v41` or `deepseek_v41_dspark`) with the `deepseek_v4` gate flags; the host profile needs a `deepseek_v41` checkpoint and four GPUs |

The QVAC Grid launches of `profiles.json` pass `--disable-model-defaults`, so
both sides use only the profile's flags. The Qwen3.5 NEXTN profile sets
`--mem-fraction-static 0.90` on both sides: the reference server counts the
draft weights before sizing the KV cache, and its automatic fraction leaves
no usable TP1 cache for this checkpoint on H100. The Qwen4Exp profiles set
`QVAC_GRID_STARTUP_TIMEOUT_MS=3600000` for cold compile-sidecar
compilation; it changes no results or timed requests. A custom DeepSeek V4
DSpark profile keeps the `parity_pass_rate`, `upstream_launches` and
`candidate_repeats` entries of `deepseek_v4` and adds matched speculative
flags on both sides.

## Reference launches

Reference launches run SGLang through
`tools/upstream_reference/serve_upstream.sh` with `--upstream-venv`.
`--upstream-revision` selects the oracle; for a source archive, also pass
`--upstream-tree-manifest`, and every blob is checked against it. The
installed `sglang` package must point to `--upstream-source`.

The reference identity (`reference_identity.py`) covers the source tree,
the content of the installed kernel wheels, all distribution metadata, the
editable package files, Python, `nvcc`, `ptxas` and the C++ compiler, the
GPU and driver, the relevant environment variables and the harness files.
Reference launches are cached under
`<root>/upstream-cache/<model>-tp<N>-<key>/upstream-<index>/`, keyed by that
identity and by the model, flags, cells, probe prompts, parity schema,
profile environment and host profile. A cache entry with another identity is
collected again. Launch counts are not part of the key: raising
`--upstream-launches` reuses finished launches and starts only the missing
ones. Fresh and cached reference launches must have startup logs without
custom all-reduce or FlashInfer workspace initialization failures; server
health alone does not qualify a reference. After such a failure, repair the
reference environment and collect again.

QVAC Grid launches take the reference server's resolved pool and
scheduling values from its `/server_info`
(`traffic_parity.matched_native_args`): the Mamba cache size, the
prefill-decode interval and the effective KV-token capacity, including when
the reference sizes its pool automatically. Explicit QVAC Grid flags keep
precedence.

`--upstream-only` verifies the source and installed revision and fills the
cache without a candidate. `--upstream-start` and `--upstream-stop` select a
range of cache indexes without changing the key, so disjoint ranges on
separate GPU groups and ports can be collected concurrently:

```sh
python3 tools/refactor_gate/gate.py --upstream-only --models qwen3_5 --tp 1 \
  --gpus "$CLAIMED_GPUS" --host-profile <profile> \
  --exact-profiles \
  --upstream-revision "$UPSTREAM_REVISION" \
  --upstream-venv "$UPSTREAM_VENV" --upstream-source "$UPSTREAM_SOURCE" \
  --upstream-tree-manifest "$UPSTREAM_TREE_MANIFEST" \
  --upstream-start 0 --upstream-stop 5 \
  --root "$GATE_ROOT" --port 31551 --out "$RESULTS/reference-a"
```

A reference-only pass certifies cache collection only. Reference collection
records the probes, all quick performance cells, nonzero per-rank process
peaks and the physical GPU UUIDs. Compiler caches are kept per reference
revision, and incomplete memory sampling never produces a cached reference.

## Checks

### Build and CPU tests

Each tree builds with `build.sh` and runs `ctest -L cpu`. A test that passes
on the base and fails, skips or disappears on the candidate fails the gate,
as does a new failure. With `--vs-upstream`, any failing candidate test
fails. The full mode also checks that the shared-code policy count
(`tests/runtime/shared_code_policy_test.py`) does not rise.

### Token and logprob parity

`probe.py` sends ten fixed prompts, tokenized once per model with the
checkpoint's tokenizer in `--upstream-venv`, and requests 64 greedy tokens
with output-token and top-3 logprobs. It runs them sequentially (cell `1`),
as eight free-running concurrent requests (cell `8_async`), and as ordered
batched `/generate` requests, prompts 0–7 and then 8–9, each after the same
flush and warmup (cell `8`). The recorded batch partition must match across
all launches. `8_async` results are diagnostic, because identical outputs
do not establish identical scheduler partitions. Each prompt and field
records discrete mismatches and the maximum absolute logprob drift.

- Deterministic profiles require every output to match exactly.
- `spread` profiles compare every candidate field with the spread of the
  reference launches: the componentwise maximum of all reference-pair
  distances, per prompt and field. With `--vs-upstream`, the logprob limit is
  at least `--logprob-tol`. Ordered `8` fields whose references are
  identical count toward the verdict; fields with reference variation are
  informational, so noise cannot waive a stable token sequence.
- `parity_pass_rate` profiles, with `--vs-upstream`: a launch passes a prompt
  only if all three fields meet the criterion against every reference
  launch. Each reference launch is scored the same way against the others
  (leave-one-out, at least three launches). A sequential prompt passes when
  the candidate's pass fraction is at least the reference launches', compared
  by integer cross-multiplication; all ten must pass, and cell `8` rates are
  informational. `leave-one-out-<N>-<digest>.json` in the reference cache is
  keyed by all reference recordings and the tolerance, and is recomputed
  from the recordings on every run.
- Full mode, `spread` profiles: at least four launches per side. Every
  launch pair records mismatches, drift and first-divergence position. The
  candidate-to-base median outside the base-pair range is tested with all
  permutations of whole launch labels, using the maximum normalized field
  statistic to control all prompts and fields at 5%. A field fails only
  outside the base range with an adjusted p-value of at most 0.05. With
  `--windows 1`, four extra parity and traffic launches follow the
  performance window.

### Performance and memory

Performance cells use `benchmark_gate.py --http` on frozen prose: `C1`
(512 input and 256 output tokens, one request at a time), `C8` (the same,
eight concurrent) and `prefill4K` (4096 and 256, one at a time). Every
launch of a comparison must use the same workload and prompt hash.
`benchmark_gate.MemorySampler` samples GPU compute-process memory on the
claimed GPUs per rank from server launch to shutdown; missing or zero
samples fail.

| Mode | Throughput | Peak memory per rank |
|---|---|---|
| Quick | Median at least 0.95x base, 20 or more requests per cell | Maximum at most 1.01x base |
| Against the reference | Median at least 0.95x the reference | Maximum at most `--memory-tol` times the reference |
| Full | See below | Fails only beyond 5% and outside the base launches' spread |

In the full mode each cell has at least 50 measured requests after warmup.
For every metric, base and candidate values are the medians of their
launches. The base spread is the range of the base measurements; for p95
and p99 of TTFT, ITL and end-to-end latency it also includes the width of
the union of the base launches' 95% bootstrap intervals (2,000 draws of
whole benchmark rounds, fixed seed). A metric fails only when it is worse
than base by more than 5% and by more than that spread.
`qbench_record.py` adds a small informational throughput sample.

`perf-vs-upstream` (full mode) measures the reference server with the same
tokens, GPUs, flags and cells before and after the QVAC Grid windows, and
records candidate/base, candidate/reference and base/reference for every
metric, including per-rank peak memory. When base is within 5% of the
reference, a candidate that crosses the 5% threshold fails if its loss
against base is outside base's spread. When base is already beyond 5%, the
base regression rule applies.

### HTTP traffic (full mode)

Deterministic profiles run `tools/upstream_reference/traffic_parity.py` per
tree: the candidate's failing cases must be a subset of the base's.
`spread` profiles drive the same traffic on every QVAC Grid and reference
launch and compare response distances to the pooled reference recordings
with whole-launch permutations at 5% (`traffic_stats.py`). Coverage loss,
duplicates, nonfinite values and more request errors fail directly; the
reference's known nondeterministic cases stay visible and never excuse new
request errors.

### Kernel trace

`--kernel-trace --nsys PATH` (`trace.py`) records a warm request with one
prefill and exactly one decode step on each tree under Nsight Systems and
compares the complete kernel sequence per GPU, including prefill graph
segments, eager metadata and sampling kernels. Graph node tracing is
explicit, and empty traces fail. It cannot be combined with `--quick`.

### Reports

`gate.json` and `gate.md` hold each verdict, ratios, revisions, binary
hashes, profiles, commands and raw evidence locations; `gate.md` also lists
per-prompt pass rates. A run is PASS only when it completed and every check
passed; an incomplete run or an exception is FAIL, and a failing run exits
nonzero. Every check starts as FAIL, so an interrupted run cannot pass on the
checks it completed.

QVAC Grid launches run with CUDA graphs on, like the reference launches;
`--disable-cuda-graph` in a profile turns them off. For a custom profile
that still passes `--cuda-graph`, `gate.py` drops it when the candidate's
entrypoints reject it as a removed option.

## GPU claims and CPU placement

The gate locks the claims file, checks existing claims and GPU idleness,
adds its own line, and removes only that line in `finally`. A GPU is idle
with no compute process, 0% utilization and less than 512 MiB used. GPUs are
claimed per model and TP job, after the builds and CPU tests, and released
when the job finishes; all selected GPUs are claimed, even for a TP1 job.
Claims are rechecked around every GPU cell, and a removed or overlapping
claim fails the run. While the GPUs are busy the gate polls every 60 seconds
for up to six hours; a gate waiting for an explicit GPU list writes
`<priority-dir>/<pid>`, and `any:N` claims skip GPUs listed there. Build work
holds no claim. SIGTERM and interrupts run cleanup; SIGKILL cannot. If
`CUDA_VISIBLE_DEVICES` is already set by an outer GPU lease, every claimed
GPU must be inside it, and servers address the claimed GPUs by UUID.

Servers run on `--cpus` under `taskset`; builds and CPU CTest run under
`SCHED_IDLE` on `--build-cpus`. Before each launch and cell the gate records
the busy fraction of its server cores; it never waits on it. Server cleanup
stops every live process group in the server's session, compile sidecars
included, before the claim is released; zombies do not count and other
sessions are never signaled (`qvac_grid_traffic_parity_cleanup`). Give
concurrent runs distinct ports and disjoint GPU and CPU groups.

## Build trees and caching

A Git revision is exported with `git archive`; a directory input snapshots
its tracked and unignored files and hashes their names, modes and contents.
Trees live in `<root>/trees/{base,candidate}/<identity>`. A successful build
writes a marker with the hash of the build recipe (`build.sh`,
`build-env.sh`, `build_config.py`, toolchain and build environment paths,
preset, CUDA root, dependency prefix and its receipt); a changed recipe
rebuilds, and a failed build writes no marker. The toolchain is treated as
immutable: after changing it in place, delete the markers. Servers use their
own tree's artifacts. A per-root build lock serializes builds and CPU tests;
GPU work stays parallel.

`--slot NAME` keeps an incremental candidate tree for a Git revision in
`<root>/trees/slot-trees/<NAME>`, copies in only the files that differ from the
slot's last revision, and holds an exclusive lock on the slot for the whole
run. Each slot owns its tree.

Tests and servers use `<root>/scratch` as `TMPDIR`, because full-hash tree
paths exceed the Unix socket path limit. Compiler caches (Triton, DeepGEMM,
FlashInfer, Torch extensions, Inductor, CUDA and the QVAC Grid compile
sidecar) live under `<root>/cache/<reference revision>/`.

## Shared H100 build inputs

On Ubuntu 22.04 amd64 hosts without the development packages, the gate can
use a prefix with PCRE2 10.39, PNG 1.6.37 and JPEG-turbo 2.1.2. No network
client or TLS library is needed, and the toolchain stays read-only.
Provision the prefix once per host:

```sh
python3 tools/refactor_gate/provision_build_deps.py \
  --destination <deps> --cache <download-cache>
printf '%s\n' <deps>/usr > <installed-harness>/build-deps-prefix
```

`build-deps.lock.json` lists each Ubuntu archive URL and SHA-256, including
the matching versioned runtime libraries. All archives are verified before
any is extracted, and the receipt is written to
`<deps>/usr/qvac-grid-build-deps.json`.

`build-env.sh` reads the prefix from `QVAC_GRID_BUILD_DEPS_PREFIX` or, when
that is unset, from the `build-deps-prefix` file next to it. It prepends the
prefix's include, `lib`, `lib64` and multiarch directories to
`CMAKE_INCLUDE_PATH`, `CMAKE_LIBRARY_PATH` and `LD_LIBRARY_PATH`, keeping
existing entries. Without either setting, normal system dependency discovery
applies. The gate uses the same environment for configure, CPU tests and
servers, and the build-cache identity includes the prefix and its receipt.
With the prefix file installed, `bash build.sh <source> <toolchain>` builds
without extra flags; direct CTest runs should source `build-env.sh` and keep
the toolchain's runtime library paths.

`build.sh SOURCE TOOLCHAIN [PRESET] [CUDA_ROOT] [BUILD_VENV]` takes
LibTorch, TVM-FFI, NCCL, FlashInfer and DeepGEMM from the build
environment's site-packages, xgrammar from `TOOLCHAIN/xgrammar` and CUDA
from `CUDA_ROOT` or the `nvidia/cu13` wheel, adds the split CUDA wheel
library directories, and runs `cmake --preset PRESET` and a full build.

## Parallel dispatch

```sh
tools/refactor_gate/refactor_gate.sh --base <commit> --candidate <commit> \
  --placements placements.json --hosts <host-profile-file> --out <new-directory>
```

The placement file is a JSON array. Each entry gives `host` (a host profile
name with an SSH destination), `model`, `tp`, `gpus` (exactly `tp` distinct
indexes), `cpus` (a `taskset` list) and `port` (the job also uses the next
port):

```json
[
  {"host": "<profile-1>", "model": "qwen3_5", "tp": 1, "gpus": [0], "cpus": "64-79", "port": 31940},
  {"host": "<profile-1>", "model": "qwen4_exp", "tp": 2, "gpus": [1, 2], "cpus": "80-95", "port": 31950},
  {"host": "<profile-2>", "model": "deepseek_v4", "tp": 4, "gpus": [0, 1, 2, 3], "cpus": "64-127", "port": 31940}
]
```

Assignments are not reservations: check each host's claims and GPU use
first. Validation rejects overlapping GPUs, CPUs or ports on a host and
duplicate model and TP jobs. Each host needs the harness installed in
`gate/` under the remote user's home directory, with a checkout in
`gate/repo`. Every job runs detached on its host with the same gate and
owns its claim; results and logs stay in `gate/results/<out-name>/`. The
dispatcher forwards `--quick`, `--windows` and `--kernel-trace`, collects
each report, and writes an aggregate `gate.json` and `gate.md`; missing
reports, failed jobs and revisions that differ between hosts fail. Use
immutable revisions. A disconnected dispatcher leaves detached jobs running:
inspect their recorded PID and result before resuming, and stop only those
PIDs.

## Re-scoring tools

These tools reuse preserved evidence instead of repeating finished GPU
measurements. Each writes a new report that hashes its sources and leaves
the source reports and raw runs unchanged. Unrelated failures stay blocking.

| Tool | Purpose |
|---|---|
| `recheck.py --repo R --report OLD/gate.json --out NEW` | Recomputes only the statistics from preserved full-mode recordings after a statistics change. Unequal workloads, missing recordings, unfinished runs and non-statistical failures still block PASS. Runs no server |
| `extend_parity.py --report OLD/gate.json --out NEW` | Completes four-launch parity from a finished three-launch run: verifies the original binaries, claims the recorded GPUs, reuses the frozen prompts and launch commands, and adds only the fourth base and candidate launch. It cannot clear an execution, performance or traffic failure |
| `combine_repetitions.py --report A/gate.json --report B/gate.json --out NEW` | Pools complete, matched windows instead of choosing a passing rerun. Host, CPUs, checkpoint, GPUs, flags, revisions, binary hashes, workload and token hashes must agree |
| `repeat_cell.py --report OLD/gate.json --cell C1\|C8\|prefill4K --out NEW` | Adds one matched window (reference, base, candidate, candidate, base, reference) for one cell of a single-window, single-profile run, reusing its corpus, flags, binaries and CPU and GPU assignment. `--additional-measurements DIR` includes another finished cell repeat; nested or duplicate additions are refused. All original samples stay in the medians and spread |

## Image probe

`image_probe.py --host-profile NAME --model MODEL --corpus MANIFEST --url URL
--output DIR` replays a frozen image corpus against either production
server, using the host's `image_profiles` entry for the concurrency levels,
cases, request count, output tokens and warmup rounds. It keeps raw tokens
and logprobs, stream arrivals, throughput and end-to-end, TTFT and ITL
percentiles. Freeze large and cross-chunk cases with
`tools/upstream_reference/glm_vision_reference.py --processor-only
--large-images`; serving with that tool needs `--cuda-home`, `CUDA_HOME` or
`CUDA_PATH`. The owning controller collects compilation, startup and memory
evidence separately from client timings. Tokens are informational, and the
client alone does not decide a gate.

## Tests

Run `python3 tools/refactor_gate/test_gate.py`; CTest registers it as
`qvac_grid_refactor_gate` with the `cpu;tools` labels. It covers exact
tokens and logprobs, prompt-local spread bounds, nonfinite values,
incomplete probes, CPU test removal and skip regressions and the benchmark
CLI argument order. Parity scoring reads the score column of token and
top-logprob records as floating point, including integer JSON spellings
such as `0`; token IDs stay discrete. `test_reference_identity.py` is
registered as `qvac_grid_reference_identity`.
