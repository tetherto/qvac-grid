# Model and GPU defaults

This directory holds the built-in default flag values QVAC Grid applies per
model, quantization, tensor-parallel size and GPU. An entry applies only when
the launch matches its selectors, and any flag the user passes overrides it.
The resolution design is in
[`ARCHITECTURE.md`](../../docs/ARCHITECTURE.md#model-and-gpu-defaults).

## Location

The build copies the catalog to `<build>/artifacts/model_defaults`, and
`cmake --install` installs it in `<prefix>/lib/qvac-grid/model_defaults`.
The server looks for a `model_defaults` directory in the `--artifacts`
directory or in one of its first three parent directories. Without one, no
defaults apply.

| Flag | Effect |
|---|---|
| `--model-defaults-dir DIR` | Read the catalog from `DIR` instead |
| `--disable-model-defaults` | Apply no catalog entry or launch layout; every other default resolution is unchanged |

## File format

Every `*.json` file directly in the catalog directory is read, in sorted
order, and has the form `{"schema_version": 1, "entries": [...]}`.
`policies/` holds the speculative policy files that `adaptive_values` names.

| Entry key | Required | Contract |
|---|---|---|
| `id` | yes | Nonempty, unique across all files |
| `architecture` | yes | Must be one of the checkpoint's `architectures` |
| `model_type` | no | Exact checkpoint `model_type` |
| `quantization` | no | A string matches the checkpoint's `quant_method` (`none` for an unquantized checkpoint); an object must be a recursive subset of `quantization_config` |
| `tp_size` | no | A positive size, or a nonempty list of distinct positive sizes; omitted means any |
| `gpu` | no | Object with optional `compute_capability` (`[major, minor]`), exact `device_name`, and inclusive `memory_min_bytes` / `memory_max_bytes`; omitted fields match any GPU |
| `values` | yes | Nonempty object mapping CLI flags (with the leading `--`) to values |
| `launch_layout` | no | Parallel layout for launches that omit it (below); needs a `gpu` selector |
| `attn_dp_rank_values` | no | Values per attention-DP rank; only a positive `--chunked-prefill-size` |
| `speculative_expert_layout` | no | Expert-parallel layout applied with a speculative algorithm under attention DP (below) |
| `adaptive_values` | no | Adaptive DSpark policy and decode graph buckets (below) |
| `reason` | yes | Short summary of what the values achieve; measurements and history belong in the pull request |

The loader validates every entry, matched or not, and startup fails on an
unknown key, an invalid selector, a duplicate ID or an invalid value.

## Selection

GPU selectors are checked against every device of the TP group (from
`--base-gpu-id`), using driver metadata without creating a CUDA context.
Each matching entry scores one point for `model_type`, one for `tp_size`,
one per scalar leaf of `quantization` and one per `gpu` field. The highest
score wins; two entries with the same highest score fail startup, naming
both. File order never breaks a tie, and only the winning entry applies:
entries are not merged.

Launch layouts are selected first, the same way, among the entries with a
`launch_layout`: the checkpoint selectors are matched at the layout's
`tp_size`, and the GPU selector against the visible devices (after
`CUDA_VISIBLE_DEVICES`) from `--base-gpu-id` on. At least `tp_size` of them
must be visible and the first `tp_size` must match. With fewer visible or
matching devices no layout applies. A layout with `"exact_device_count": true`
also requires its `tp_size` to equal the explicit `--tp-size`, or the visible
device count from `--base-gpu-id` when the launch omits that flag. This lets
a catalog qualify a distinct layout for each group size.

## Applying values

Values are replayed through the CLI parser, so flag names, types, ranges and
choices are exactly those of the command line. Any flag the parser accepts
can be used without code changes.

| JSON value | CLI form |
|---|---|
| string or number | one value |
| object | one value, serialized as JSON |
| array | a list of values (`nargs`); elements may not be lists, booleans or null |
| `true` | a switch |
| `false`, `null`, empty array | rejected |

Flags that locate files or select the deployment are denied: model, package,
draft-model, corpus and policy paths, served model name, storage path, host,
port, API keys, CORS origins, `--base-gpu-id`, the tensor-, expert-, data-,
attention-data-, pipeline- and context-parallel sizes, `--trust-remote-code`,
the kernel-bundle flags, the compile sidecar flags (`--triton-compile-*`)
and the catalog's own flags.

Resolution order is: generic defaults, then the catalog's launch layout,
then the model's `ModelAdapter` overrides, then the catalog values, then
explicit user flags.
The automatic memory, context, speculative and graph derivations run
afterwards and take catalog values as inputs. A flag the user passes, under
any alias, is never overwritten; an explicit `--cuda-graph-max-bs-decode`
also suppresses a catalog `--cuda-graph-bs-decode`. An explicit
`--cuda-graph-max-bs-prefill` likewise overrides a catalog prefill bucket list.

Some catalog values are withdrawn instead of failing an explicit launch:

- If the launch's flags rule out the entry's speculative algorithm, every
  `--speculative-*` value of the entry is dropped, the server logs
  `speculative decoding not applied (<reason>)` and starts without
  speculation. An explicit `--speculative-algorithm` that is not supported
  is still rejected.
- With `--attn-dp-size` above 1, a catalog `--cuda-graph-backend-prefill
  breakable` on a model without attention-DP prefill graphs, and a catalog
  `--disable-overlap-after-prefill`, are dropped with a `not applied
  (unsupported by this launch)` log line. Passed explicitly, both
  are rejected at startup.
- A catalog `--enable-prefill-delayer` is dropped the same way on a launch
  without attention DP or without speculative decoding, and rejected there
  when passed explicitly. `--disable-prefill-delayer` is the same option's
  explicit off form, so it overrides the catalog.
- A catalog `--enable-split-k-qsa-decode` is dropped the same way under
  `--enable-deterministic-inference`, and rejected there when passed
  explicitly.

`launch_layout` has the keys `tp_size` (required; one of the entry's
`tp_size` values), optional `attn_dp_size` and `ep_size` (each must divide `tp_size`), and
`enable_dp_lm_head` (optional; `true`, with `attn_dp_size` above 1). The optional
boolean `exact_device_count` controls group matching as described above. The layout
supplies `--tp-size`, `--attn-dp-size`, `--ep-size` and `--enable-dp-lm-head` for a launch
that does not pass them, before the adapter overrides and entry matching, so
both see the layout as if it had been passed. Each flag the user passes, under
any alias, wins and the others still apply, with two limits: the
attention-DP values apply only when the resolved TP size is the layout's, and
an explicit `--dp-size` or `--enable-dp-attention` also counts as a DP choice.
`--enable-dp-lm-head` applies only with attention DP, so `--attn-dp-size 1`
omits the DP head. The expert default requires the entry’s TP size and, if
specified, its attention DP size. An explicit `--ep-size` takes precedence. The server logs the applied layout flags on
one line, `model defaults <file>:<id> launch layout: <flag>=<value> ...`,
and records each in `model_defaults.applied`.

`attn_dp_rank_values`: with `--attn-dp-size N` above 1, the launch gets the
entry's value times N. The attention-DP split divides it by N again, so
each rank uses the entry's value. Without attention DP, `values` applies.

`speculative_expert_layout` has the keys `algorithm`, `attn_dp_size`,
`ep_size`, `backend` and `values` (only `--mem-fraction-static`,
`--max-total-tokens`, `--enable-two-batch-overlap` and
`--enable-tbo-fused-moe-finalize`), and optionally `attn_dp_rank_values`, `overlap_rank_chunks` and `alternate_backends`. It applies when the resolved speculative
algorithm and attention-DP size match and `--enable-dp-lm-head` is set. It
then sets `--ep-size`, `--moe-runner-backend` (from `backend`) and its
values. An explicit runner named in `alternate_backends` keeps the layout.
A different expert count or an unlisted runner skips the layout. Other
explicit flags override individual values. The
layout's `attn_dp_rank_values` (same contract as the entry's) replaces the
entry's for the launches the layout serves. `overlap_rank_chunks` is a
nonempty list of distinct positive per-rank chunk sizes, required when
`values` sets either two-batch-overlap flag: those flags apply only when the
launch's per-rank chunked prefill size is in the list, and
`--enable-tbo-fused-moe-finalize` only with two-batch overlap and the
`humming_adaptive` backend.

`adaptive_values` has the keys `--speculative-adaptive` (true),
`--speculative-adaptive-policy` (`cost`), `--speculative-adaptive-config` (a
file name in `policies/`) and `--cuda-graph-bs-decode`, and requires a DSpark
entry. It applies when the resolved algorithm is the entry's, attention DP
is off, decode CUDA graphs and padding are enabled, the decode buckets cover
`--max-running-requests`, the user has not chosen another adaptive policy or
a fixed draft length, and, without an explicit policy file, the policy's
largest step equals the checkpoint's DSpark block size.

The server logs each applied value as `model defaults <file>:<id>
<flag>=<value>`. `/server_info` reports `model_defaults.enabled` and, in
`model_defaults.applied`, each flag with its entry ID, file and value.

## Shipped entries

| File | Entries |
|---|---|
| `qwen3_5.json` | Qwen3.8-27B ModelOpt mixed NVFP4 on DGX Spark (GB10) TP1 and H100 80GB TP1 (NEXTN, FP8 KV, four requests) and RTX 5090 TP1/TP2 (NEXTN, FP8 KV, eager prefill). BF16 on H100 80GB TP1/TP2 uses NEXTN with [ReplaySSM](../../docs/ARCHITECTURE.md#replayssm-verify) spec-verify. |
| `qwen4_exp.json` | Qwen3.8-Flash-Next (Qwen4Exp) FP8 and ModelOpt mixed NVFP4 on H100 80GB, TP2 (context 131072, memory fraction and Mamba/KV ratio, fused hyperconnection up projection and gate mix, and fused combine, norm and next gate; `--disable-fused-hc-up-mix` selects the GEMM and mean kernel, `--disable-fused-hc-combine-gate` the combine and norm kernels). NVFP4 also runs Humming routed experts, the Triton MoE for the block-FP8 MTP draft experts and split-K QSA decode; `--moe-runner-backend marlin` selects Marlin, `--speculative-moe-runner-backend` overrides the draft runner and `--disable-split-k-qsa-decode` selects the compacting FlashAttention-4 decode |
| `glm5_next.json` | GLM-5.3-Flash NVFP4 on H100 80GB, DP4/EP4 and DP8/EP8 (Humming routed experts, Marlin dense FP4 linears, DFlash2 width eight, FP8 target and draft KV); GLM-5.3-Flash NVFP4 and block FP8 on B300, DP4/EP4 and DP8/EP8 (DFLASH, ReplaySSM KDA verify, prefill delayer) |
| `deepseek_v4.json` | DeepSeek V4 FP8 on H100 80GB, TP4 (DSpark, Marlin MoE, breakable prefill graphs) |
| `deepseek_v41.json` | DeepSeek V4.1 fused dense prefill index scorer for every launch (`--disable-fused-indexer-prefill` selects the unfused scorer); H100 80GB TP8 profile (launch layout TP8 with attention DP 8 and the DP LM head, expert-parallel layout under attention DP 8, DSpark with the `v41-tp8-drafts.json` adaptive policy without attention DP, CPU Engram); B300 TP4 profile (launch layout TP4 on four visible GPUs, DSpark, text only, 512K context) and TP8 profile (launch layout TP8 on eight, DSpark, text only, 512K context, per-shard chunk under attention DP) |

## Adding an entry

Add an entry to the model's file with the selectors that bound the measured
configuration. For quantized variants, select both the method and the
algorithm when the method alone is shared, for example
`{"quant_method": "modelopt", "quant_algo": "NVFP4"}`. Set values by CLI
flag name, state the reason in `reason`, and run the catalog CPU test
`qvac_grid_model_defaults_smoke`.

For the mixed NVFP4 V4.1 checkpoint the H100 TP8 entry selects adaptive Humming W4A16
for target experts, with attention DP8, EP8, a DP LM head and DSpark. The
draft uses its checkpoint expert format. Select Marlin explicitly with
`--moe-runner-backend marlin`. Attention and shared-expert linears
retain their block FP8 weights. The CPU Engram lookup reads packed MXFP4 rows
and dequantizes only the selected embeddings.
