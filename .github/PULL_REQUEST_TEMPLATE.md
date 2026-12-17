<!--
Style guide for this PR description:
- Be concise; prefer bullet points.
- Delete sections that don't apply.
- Keep code examples minimal.
- Read AGENTS.md first: it lists the rules every change must follow.
-->

## What problem does this PR solve?

## How does it solve it?

## Evidence

<!--
QVAC Grid-to-upstream ratio for every metric (throughput, TTFT, ITL, E2E
percentiles, peak memory per rank), plus vLLM where it serves the same
configuration, with the exact commands, revisions, configuration and raw
result files. For docs, tests or build tooling only, say that the change
cannot affect execution.
-->

## Breaking changes

## Before submitting

- [ ] Outputs match upstream for the affected paths.
- [ ] Performance is at least upstream's on every metric (within the 5%
      tolerance), with the evidence attached, or the change cannot affect
      execution. Any larger gap is listed here.
- [ ] Nothing assumes a particular machine, GPU layout, model or
      configuration; unsupported cases are rejected with a clear message.
- [ ] Where vLLM serves the same configuration, its numbers are reported too,
      and a faster vLLM design was considered.
- [ ] The design follows upstream's components, and any deviation (including
      designs taken from vLLM) is described with its source and evidence.
- [ ] Tests and docs are updated.
