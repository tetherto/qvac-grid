# QVAC Grid documentation

For a first launch, check [supported models and GPUs](../README.md#supported-models)
and choose a Docker example for your hardware.

- [Serve DeepSeek V4.1 Flash on eight H100s](../README.md#quick-start)
- [Serve Qwen3.8-27B on two H100s](BUILD.md#quick-start-h100-with-docker)

| Task | Guide |
|---|---|
| Build for another GPU or without Docker | [GPU presets](BUILD.md#2-kernels-and-server) · [Native setup](BUILD.md#native-setup) |
| Start a model and check readiness | [Launch commands by model](RUNNING.md) · [First request](RUNNING.md#launching) |
| Connect a client | [HTTP endpoints](RUNNING.md#endpoints) · [Authentication](RUNNING.md#authentication) · [Responses API](RUNNING.md#responses-api) |
| Tune a deployment | [Model defaults](RUNNING.md#model-and-gpu-defaults) · [Memory limits](RUNNING.md#memory-and-capacity) · [Speculative decoding](RUNNING.md#speculative-decoding) |
| Deploy on another host | [Distribution modes](DISTRIBUTION.md#distribution-modes) · [Install tree](DISTRIBUTION.md#install-the-server) |
| Follow a request through the code | [Architecture](ARCHITECTURE.md) · [Request lifecycle](ARCHITECTURE.md#requests) |
| Test a change | [Local CI](BUILD.md#local-ci-and-parser-safety) · [Test suites](../tests/README.md) · [Benchmark gate](ARCHITECTURE.md#completion-benchmark-gate) |
