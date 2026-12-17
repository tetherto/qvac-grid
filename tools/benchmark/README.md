# Benchmark tools

These development tools measure QVAC Grid against an SGLang reference
server on the same host, checkpoint and workload. They run Python on the
client side only; the QVAC Grid serving process stays Python-free. There
are two levels:

- `benchmark_gate.py`: one benchmark run against one server, written as a
  JSON report and optionally compared with a baseline report. The
  [refactor gate](../refactor_gate/README.md) builds on it.
- The campaign (`qualification_campaign.py`): a frozen matrix of fixed-shape and HTTP
  cells, an append-only evidence ledger, and audits that reject incomplete
  or statistically inconclusive evidence. Verdicts against the two
  reference revisions (the `pinned-*` and `latest-*` engines) are kept
  separate, as are production-default and matched-configuration settings
  and verdicts.

## `benchmark_gate.py`

```bash
python3 tools/benchmark/benchmark_gate.py --http \
  --prompt-token-file corpus.json --prompt-tokens 10000 --generated-tokens 1000 \
  --concurrency 1 --repeats 3 --gpu-indexes 7 \
  --url http://127.0.0.1:30000 --output report.json upstream
```

The positional backend (`native` for QVAC Grid, or `upstream` for the
reference server) comes after the options.

| Flag | Default | Meaning |
|---|---|---|
| `--http` | off | Drive the production HTTP server at `--url`, for either backend |
| `--prompt-token-file` | | Frozen token IDs from normal text: a list, or an object with `input_ids` or `tokens` (required with `--http`) |
| `--prompt-tokens`, `--generated-tokens` | 10000, 1000 | Prompt and output lengths; HTTP mode needs at least two output tokens |
| `--concurrency` | 1 | Concurrent requests (HTTP mode) |
| `--prompt-stride` | 257 | Offset between the token windows of concurrent requests; every runtime uses the same windows |
| `--repeats` | 3 | Measured repetitions after one excluded warmup |
| `--gpu-indexes` | `0,1` | GPUs whose peak memory is sampled |
| `--url` | `http://127.0.0.1:30000` | Server address |
| `--output` | | Report path (required) |
| `--baseline-json` | | Earlier report to compare against |
| `--minimum-ratio` | 0.95 | Single-request mode: minimum prefill and decode throughput ratio to the baseline |
| `--token-id` | 9419 | Single-request mode: the repeated prompt token |
| `--radix-off-concurrency-gate` | off | Single-request mode, `native` only: disable the radix cache and require a serial-to-concurrent throughput ratio of at least `--minimum-concurrent-speedup` (1.5) |

Without `--http`, the tool runs the fixed single-request workload (one
repeated token, greedy, EOS ignored). For `native` it runs the executable
given after `--`, for example `qvac_grid_qwen_single_request_benchmark`,
with `CUDA_DISABLE_PTX_JIT=1`, and records the environment variables that
select kernel paths in the report. For `upstream` it streams the request to
the server at `--url`. The report host name comes from
`QVAC_GRID_BENCHMARK_HOST` when set.

HTTP mode reports frontend- and scheduler-inclusive rates, not kernel
throughput. One warmup is excluded, and caches are flushed before each
measured repetition. Every report keeps the output IDs, per-chunk times,
per-request TTFT and end-to-end latency, token intervals, throughput,
p50/p95/p99 and sampled peak memory for every selected GPU. With
`--baseline-json`, HTTP mode rejects unequal inputs, reports every metric
ratio and exact greedy output hashes, and lists every regression with a
strict 1.0 threshold. The tool exits with status 3 when its gate fails. A
passing report alone is not a verdict: also check run-to-run correctness
stability and the traffic and sampling evidence.

`MemorySampler` samples memory with `nvidia-smi`. By default it reports
whole-device memory. With `compute_processes=True`, which the refactor gate
uses on its exclusively claimed GPUs, it sums compute-process memory per
GPU. This excludes device-wide driver bookkeeping and works in PID
namespaces, where NVML reports host PIDs that cannot be looked up locally.
Missing process samples stay zero, which fails the gate's memory check.

## Frozen inputs

| Tool | Purpose |
|---|---|
| `freeze_token_corpus.py` | Freeze a synthetic, varied token-ID corpus (prose, code, arithmetic, tables, several languages) with the checkpoint's tokenizer (`--tokenizer`, `--checkpoint-revision`, `--rows`, `--length`, `--seed`, `--output`) and record the tokenizer hashes. Every row has a distinct leading identifier, so cache workloads are derived explicitly rather than from accidental prompt overlap |
| `freeze_http_trace.py` | Freeze an arrival trace that references the corpus by hash (`--corpus-manifest`, `--calibration`, `--suite`, `--size`, `--input-tokens`, `--output-tokens`, `--cache`, `--output`). Arrivals derive from a separately recorded reference service-latency calibration. Nominal concurrency is offered load, not the server's batches; explicit-batch traces offer one batch per calibrated batch service interval |
| `replay_http_trace.py` | Expand the trace (`--trace`, `--corpus`) into ordinary streaming `/generate` requests against `--url`; explicit batches use lists of `input_ids`. Raw records are append-only, and failed or truncated responses are failures, never retried |
| `warmup_graph_shapes.py` | Library function `warmup(url, corpus, max_requests, prompt_tokens, output, timeout)` that sends untimed batch requests of every size from 1 to `max_requests` (the server's request limit), two output tokens each. Graph capture alone may never run the replay-input copies, including batches between graph buckets; this exercises them before measurement. Requests, responses and elapsed time are saved in the output directory (`requests.jsonl`, `result.json`). The scheduler still picks the actual batches, so the compilation audit stays mandatory during timing. A failed warmup is kept and never retried |

Frozen HTTP payloads carry unique explicit request IDs, so the reference
server's forward records join to requests without inferring identity from
arrival timing (`summarize_execution.py`). For explicit batch responses,
each request's end-to-end time is its own finish event, not the batch's
completion time, which is kept separately. QVAC Grid has no HTTP forward
observer: its HTTP diagnostics keep response IDs but do not infer internal
batch distributions or fixed-shape parity.

## Fixed-shape execution

Fixed-shape runs replay identical, explicit batches through both engines'
production model runners and graph runners, so shapes, outputs and timings
compare like for like. The suite measures execution with resident KV and
recurrent state; radix lookup, sharing, eviction and request lifecycle are
measured through the normal servers.

`fixed_shape_upstream.py --fixed-shape-job <job.json>` runs in the
reference environment. It reuses SGLang's `benchmark.one_batch` model loader
and production `ModelRunner` and graph runners, and launches rank workers
directly so the production graph inventory is preserved (`one_batch.main`
would replace the decode graph capacity with the benchmark's largest
batch). A job supplies `input_ids` (rows of equal length), `output_tokens`,
`resident_prefix_tokens`, `chunked_prefill_size`, `warmups`, `repetitions`
and `output`. A job that counts toward a verdict needs at least five
warmups and thirty repetitions; a job with `diagnostic_only: true` may use
fewer and never counts.

Resident-prefix seed forwards run before the measured suffix. The fixture
records real and padded shapes (the graph runner's actual padding, not the
requested batch size), input IDs, positions, KV write slots, recurrent
slots, sequence, prefix and extend lengths, the production graph and pool
inventory, the full final-prefill vocabulary logits (float32), and per
decode step the greedy IDs and selected logprobs. Every warmup and measured
repetition must reproduce the fixture shape. Physical KV allocations are
recorded as append deltas and checked against the reference's
request-to-token pool on every forward.

`qvac_grid_fixed_shape_native MODEL MANIFEST FIXTURE TP OUTPUT_JSONL`
replays a fixture through the production `Qwen3_5Model`, piecewise graphs
and `MultiDeviceCudaGraph`. It stages the same allocation history, verifies
the tensors passed to the model, allocates matching KV and recurrent
capacities, and captures the recorded graph inventory before warmup.
Decode buckets share the production graph memory pool and leader input
storage; collective workspaces use the resolved serving limits, not the
fixture's active token count. Weight loading scratch is released before
pool allocation, as in the production runtime. Allocator reserved and
allocated peaks are kept alongside device-wide memory observations. Inputs
are teacher-forced from the fixture, so any greedy-token or logprob
difference fails correctness instead of changing later shapes.

Both drivers accept a JSON array of jobs, which reuses one initialized
model and its graph inventory across shapes. Each job keeps its own
warmups and repetitions. All QVAC Grid jobs of one run must use the same
pool capacities and graph buckets, and an existing or duplicated output
path is rejected. Only the first job includes model initialization in its
cold-start cost.

`compare_fixed_shape.py FIXTURE NATIVE --output <file>` independently
checks the observed metadata and the full prefill logits before any timing
is accepted. Sampling is checked separately: `controlled_sampling_upstream.py`
and `qvac_grid_controlled_sampling_native MANIFEST FIXTURE OUTPUT_JSON`
feed each production sampler the fixture's logits and an explicit penalty
history at a controlled batch shape, outside the measured forwards.
`compare_controlled_sampling.py` compares per-row histograms with Holm
correction across cases and rows. Candidate model logits are not fed to
the sampler, which would confound the two checks.

CUDA-event timestamps are unreliable on some confidential-computing hosts,
so forward timings use FlashInfer's globaltimer kernel on both engines. The
QVAC Grid package must include the `flashinfer_globaltimer` recipe; a
missing timer rejects diagnostic tracing instead of substituting wall time.
Metadata transfers, correctness reads and file writes happen outside the
timed interval, and cold setup, compilation and capture are recorded
separately. Repetitions before warmup completes never enter performance
summaries, and concurrent diagnostic processes invalidate the timings.
`fixed_evidence.py` aggregates the fixed-runner observations and never
substitutes HTTP latencies.

## Reference observer

Add `upstream_observer/` to `PYTHONPATH` and set
`QVAC_GRID_UPSTREAM_TRACE_DIR` to an exclusive evidence directory. The
observer instruments an unmodified SGLang server and keeps its arguments,
returns, kernels and scheduler calls unchanged. It records request IDs,
every forward's batch and padding, graph replay calls, and the collective
calls kept in captured graphs. GPU timestamp copies are drained by a
background thread; no device-to-host copy or synchronization is added to
the serving thread. An observer error or an incomplete drain invalidates
the evidence. Enable the observer the same way in every compared run. The
fixed-shape driver uses one timer per forward and one allocator reset per
cell, and bypasses the HTTP forward observer while keeping the server's own
decorators and the graph and collective observers.

Collective observations cover the server's custom all-reduce, its v2
implementation and FlashInfer's unified all-reduce, with named call counts
kept through graph capture and replay. QVAC Grid fixed-shape records keep
their configured collective backend alongside the actual launches and
replayed collective nodes. Automatic backend choices are reported
explicitly: enabling custom all-reduce on both sides does not establish
identical algorithms.

The observer also counts FlashInfer candidate-profiler calls; a missing
counter or a profiling call inside a measured forward invalidates the cell.
A graph can capture an untuned default tactic and replay it without any
profiling call, so `autotune_coverage.py` also rejects startup logs with
FlashInfer's uncovered-shape warnings. To cover the observed shapes, run
`tools/upstream_reference/tune_observed_gemms.py` on the recorded cache and
logs: it searches all supported candidates at the observed token ceilings
and writes a new cache with provenance, keeping existing choices and never
overwriting existing caches or evidence. Runner names select the CUTLASS,
CuTe DSL or cuBLAS backend, and an unknown runner fails. Load that
cache before capture, in a new recorded run.
[`tools/aot/clone_autotune_package.py`](../aot/clone_autotune_package.py)
adds one GPU's choices to a QVAC Grid package; do not feed it a cache whose
CuTe tuple tactics the package's table cannot hold.
`flashinfer_autotune_probe.py` and `record_autotune_validation.py` run and
record a synchronized full-candidate probe.

`collect_upstream_metrics.py` (`--endpoint`, `--output`, `--ready-file`)
records the reference server's per-forward telemetry from its ZMQ
publisher; start the server with `--enable-forward-pass-metrics` and
`--forward-pass-metrics-ipc-name`, and include the DP-rank suffix in the
endpoint. Run it in the reference environment. These metrics are
supplementary: the server's asynchronous timer can skip individual
forwards, and a stream with counter gaps cannot establish a batch
distribution.

## Evidence audits

| Tool | Check |
|---|---|
| `evidence_contract.py` | Rejects changed autotuning records or raw logs, missing resolved runtime values, incomplete warmup outputs and missing per-request decode forwards on any TP rank. Resolved KV and recurrent capacities and dtypes come from the observed `ModelRunner`, not from `auto` or unset server arguments |
| `observe_gpu_memory.py` | Samples NVML device-global memory (`--devices`, `--interval-ms`, `--output`) on exclusively owned GPUs, including driver, collective and graph allocations outside Torch. Uses the installed NVML library through `ctypes` |
| `memory_evidence.py` | Selects the measurement window and reports GPU UUIDs, the requested interval, the largest sampling gap and the sampled maxima. Allocator peaks stay separate evidence; sampled maxima are not an exact allocation trace |
| `compilation_evidence.py` | Audits compiler outputs in the configured sidecar, Triton, Torch extension, FlashInfer and temporary cache directories after each cell. A compiled output written inside the measurement window, including recompilation of an existing one, leaves the cell unqualified; path, time and hash are kept. Warmup writes fall outside the window. It audits cache outputs and does not intercept compiler processes, so the frozen launch profile must name every compiler cache |
| `autotune_coverage.py` | Rejects reference startup logs with uncovered FlashInfer GEMM shapes |
| `trace_window.py` | Bounds each cell's trace reads without discarding the complete server log |
| `analyze_decode_window.py` | Explains a recorded explicit-batch HTTP decode window (from all rows reaching token 2 to all rows reaching the penultimate token) without changing its original score; reported only when arrivals establish full-batch lockstep |

Allocator peaks reset once per fixed-shape cell. HTTP observers reset only
allocator statistics before each forward and record its peak on every
rank; a cell reports the maximum across its forwards, including resident
weights, pools and graph allocations. The reset changes diagnostic
counters only, without freeing memory or changing scheduling.
Production-default baselines keep their own observed values and are not
labelled as matched configurations.

## Campaign

`qualification_campaign.py` freezes the matrix of cells into a hashed
`plan.json` with five warmups, thirty fixed repetitions, 1000 HTTP
completions and three rounds per cell. The plan requires the campaign
provenance: the QVAC Grid revision, both reference revisions, the
checkpoint revision, the corpus hash, the resolved settings, the images
and the dependency inventory hash. The evidence ledger is append-only:
failures are kept and never replaced. Every metric is compared across
three independently restarted rounds, with confidence intervals that
resample rounds rather than treating correlated requests as independent.
Missing observations never qualify. `initialize(..., diagnostic_cells=...)`
freezes an explicit subset for adapter development; such a plan and all
its observations are diagnostic and never qualify performance.

| Tool | Role |
|---|---|
| `build_campaign_profiles.py SPECIFICATION OUTPUT` | Builds fixed-runner commands and ordinary HTTP correctness-server launches from an explicit host specification; no host, checkpoint, device count, image or path is implicit. HTTP profiles contain no execution trace or settings-file paths |
| `campaign_host.py` | Verifies frozen input hashes and GPU availability, and after execution restores the recorded server launch and checks health and generation |
| `campaign_engine.py`, `campaign_cell.py` | Docker lifecycle and execution of fixed-shape cells. Commands, images, mounts, devices and paths come from the hashed plan, and fixed jobs run in sequence in one production model. The executor declares `supported_suites: ["fixed"]`, and the controller rejects an incompatible plan before host preparation |
| `run_campaign.py --root <dir>` | Runs the plan's command templates without a shell, rotates independently restarted engines, keeps command logs and exit codes, and restores the validated server in a `finally` block. On resumption an interrupted attempt is recorded as failed and the pending cells continue |
| `run_http_correctness_matrix.py` | Replays frozen arrivals, cache seeds and explicit batches on each server and keeps output IDs, finite aligned logprobs and cache-hit metadata. Results set `execution_observed=false` and `performance_qualified=false`: HTTP schedules may differ, so response differences are diagnostic. Use the fixed-shape runners for computational-shape parity |
| `run_correctness_matrix.py` | Resumable correctness-only matrix through the fixed runners; emits no performance metrics and keeps every attempted container and failed cell |

The built-in adapters support fixed-shape cells only. To exercise them,
freeze an explicit fixed-only diagnostic subset; it cannot qualify the
complete HTTP serving campaign. Fixed-runner runtime settings come from the
fixture and iteration records. Other adapters can use the full ledger if
they declare a compatible suite.

## Other tools

| Tool | Purpose |
|---|---|
| `qvac_grid_http_request_prompt_dump MODEL REQUEST_JSON` | Runs the production HTTP request parser on a chat-completions body without starting CUDA workers |
| `test_deepseek_concurrent_parity.py` | Compares serial and concurrent DeepSeek requests with nonrepeating prompts |
