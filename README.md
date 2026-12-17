<h1 align="center" id="qvac-grid"><img src="docs/assets/qvac-grid.svg" alt="QVAC Grid"></h1>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/qvac-grid-dark.gif">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/qvac-grid-light.gif">
  <img src="docs/assets/qvac-grid-dark.gif" alt="QVAC Grid, an open-source C++ inference engine for NVIDIA GPUs with an OpenAI-compatible API">
</picture>

QVAC runs AI on whatever hardware you control. [QVAC Fabric](https://github.com/tetherto/qvac-fabric)
covers phones, laptops and desktops; QVAC Grid brings the same idea to GPU
servers, whether you run them on-prem or rent cloud GPU nodes with full
access to the hardware.

QVAC Grid is a high-performance inference engine for large language models.
It started as a C++ port of [SGLang](https://github.com/sgl-project/sglang):
the same scheduler, memory pools, prefix cache, speculative decoding and
kernels, rebuilt as a C++20/LibTorch server. The reasons for the port:

- **No Python in the serving process.** Scheduling, batching and kernel
  launches run as native code, without interpreter overhead or the GIL
  between GPU steps.
- **Kernels ship ahead of time.** Each GPU architecture gets a kernel
  package built and hashed before deployment; kernels that must be compiled
  at run time are compiled in a separate process, never inside the server.

QVAC Grid adds changes that make it faster than SGLang or fit more tokens
on each GPU:

- **Per-GPU defaults:** a catalog of measured memory fractions, pool sizes,
  speculative settings and CUDA graph buckets for each model and GPU, so a
  launch without tuning flags is already tuned.
- **Larger KV pools:** the MTP draft shares the target model's embedding and
  LM head instead of loading its own copy, so the same memory holds more
  tokens.
- **Faster kernels:** fused decode glue kernels, faster sparse-index scoring
  at long context, and bit-identical faster GEMMs, KV index gathers and FP8
  KV writes on RTX 5090.

## About

QVAC Grid serves LLMs on NVIDIA GPUs.

- **Fast:** optimized kernels (FlashInfer, FlashMLA, DeepGEMM, sgl-kernel,
  Triton), CUDA graphs, overlapped scheduling and speculative
  decoding (MTP, NEXTN, EAGLE trees, DSpark, DFLASH, NGRAM).
- **Multi-GPU:** tensor, expert and attention data parallelism, from one
  GPU to a full 8-GPU node.
- **Models:** DeepSeek V4.1 Flash, GLM-5.3, GLM-5.3-Flash,
  Qwen3.8-Flash-Next and Qwen3.8-27B, several with image input.
- **Hardware:** H100, B300, RTX 5090, DGX Spark.
- **OpenAI-compatible HTTP API**, plus native endpoints such as `/generate`
  and `/server_info`.

## Supported models

| Model | Input | GPU | GPUs per server |
|---|---|---|---|
| DeepSeek V4.1 Flash | Text, images | H100 | 8 |
| DeepSeek V4.1 Flash | Text, images | B300 | 4 or 8 |
| GLM-5.3-Flash | Text, images | H100 | 4 or 8 |
| GLM-5.3-Flash | Text, images | B300 | 4 or 8 |
| GLM-5.3 | Text | B300 | 8 |
| Qwen3.8-Flash-Next | Text, images | H100 | 2 |
| Qwen3.8-27B | Text, images | H100 | 1 |
| Qwen3.8-27B | Text, images | RTX 5090 | 1 or 2 |
| Qwen3.8-27B | Text, images | DGX Spark | 1 |

The [running guide](docs/RUNNING.md) gives each model's launch command,
defaults and limits.

## Quick start

This example serves DeepSeek V4.1 Flash on eight H100 80GB GPUs. Use an
x86_64 Linux host with an NVIDIA driver compatible with CUDA 13.0, Docker and
the NVIDIA Container Toolkit. Download the
[`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)
checkpoint (config, tokenizer and safetensors) to a local directory, then
replace `/absolute/path/to/DeepSeek-V4.1-Flash-1214` below.
The build needs network access to fetch pinned dependencies; no GPU is needed
until the server starts.

The Docker image pins the toolchain the server needs both to build and to
run: the CUDA 13.0 toolkit, and a Python environment with LibTorch, NCCL and
the kernel compilers that the server's compile sidecar uses at run time. Every
build then gets the same versions. To build without Docker, follow the
[native setup](docs/BUILD.md#native-setup).

Clone the source and enter the reference build container:

```bash
git clone https://github.com/tetherto/qvac-grid.git
cd qvac-grid
docker build -f docker/build.Dockerfile -t qvac-grid-build .
docker run --rm -it --gpus all --ipc=host -p 127.0.0.1:30000:30000 \
  -v "$PWD:/src" -v "/absolute/path/to/DeepSeek-V4.1-Flash-1214:/model:ro" \
  -v qvac-grid-cache:/root/.cache -w /src qvac-grid-build bash
```

In that container, build the kernels and server, then start it:

```bash
cmake --preset release-sm90
cmake --build --preset release-sm90 --target qvac_grid_server
./build-release-sm90/qvac_grid_server \
  --model /model --artifacts ./build-release-sm90/artifacts \
  --host 0.0.0.0 --port 30000
```

With eight H100s visible, the server enables DSpark with tensor parallelism,
attention data parallelism and expert parallelism all set to 8. Both MXFP4
and NVFP4 checkpoints default to a 1,048,576-token context.
See the [DeepSeek launch guide](docs/RUNNING.md#deepseek-v41-flash)
for memory and concurrency limits.

`--ipc=host` lets the GPU processes share memory. The first start can take
15 minutes or more while weights load and the compile sidecar fills the
persistent cache. Wait for `QVAC Grid server listening` before sending
OpenAI-compatible requests to `http://127.0.0.1:30000/v1`.

See the [build guide](docs/BUILD.md) for native setup, other GPUs, package
reuse and tests, and [runtime requirements](docs/RUNNING.md#runtime-requirements)
for deployment outside the build container.

## Project layout

```text
src/       Server, scheduler, shared runtime and model implementations
include/   C++ headers, laid out like src/
kernels/   Kernel specs, package templates and first-party kernel sources
registry/  Model architecture registry
configs/   Built-in per-model and per-GPU defaults
tools/     Kernel compilation, packaging, benchmarks and parity checks
tests/     CTest suites and integration tests
cmake/     CMake modules
docker/    Build image and pinned Python requirements
patches/   Patches applied to pinned dependencies
docs/      Guides
```

See the [full repository map](docs/ARCHITECTURE.md#repository-layout).

## Part of QVAC

QVAC is Tether's open-source AI platform, and it runs AI on whatever
hardware you control: [QVAC Fabric](https://github.com/tetherto/qvac-fabric)
on phones, laptops and desktops, and QVAC Grid on GPU servers, whether you
own them for on-prem AI or rent cloud GPU nodes with full access to the
hardware.

## Documentation

| Document | What it covers |
|---|---|
| [Build](docs/BUILD.md) | Toolchain, build presets, package reuse |
| [Distribution](docs/DISTRIBUTION.md) | Build pipeline, shipped kernels, bundles and user-installed dependencies |
| [Run](docs/RUNNING.md) | Server flags and per-model instructions |
| [Architecture](docs/ARCHITECTURE.md) | How the runtime is organized |
| [Tests](tests/README.md) | Running the test suites |
| [Security](SECURITY.md) | Reporting a vulnerability |

## License

[Apache License 2.0](LICENSE). Third-party notices are in [NOTICE](NOTICE).

## Acknowledgements

Thanks to the open-source projects QVAC Grid builds on:

<table>
  <tr><td><a href="https://github.com/sgl-project/sglang">SGLang</a></td><td><a href="https://github.com/Dao-AILab/flash-attention">FlashAttention</a></td><td><a href="https://github.com/NVIDIA/nccl">NCCL</a></td><td><a href="https://github.com/msgpack/msgpack-c">msgpack-c</a></td></tr>
  <tr><td><a href="https://github.com/vllm-project/vllm">vLLM</a></td><td><a href="https://github.com/fla-org/flash-linear-attention">Flash Linear Attention</a></td><td><a href="https://github.com/NVIDIA/TensorRT-LLM">TensorRT-LLM</a></td><td><a href="https://github.com/BLAKE3-team/BLAKE3">BLAKE3</a></td></tr>
  <tr><td><a href="https://github.com/deepseek-ai/DeepGEMM">DeepGEMM</a></td><td><a href="https://github.com/Dao-AILab/causal-conv1d">causal-conv1d</a></td><td><a href="https://github.com/IST-DASLab/marlin">Marlin</a></td><td><a href="https://github.com/python-pillow/Pillow">Pillow</a></td></tr>
  <tr><td><a href="https://github.com/deepseek-ai/DeepSelect">DeepSelect</a></td><td><a href="https://github.com/pytorch/pytorch">PyTorch</a></td><td><a href="https://github.com/vllm-project/humming">humming</a></td><td><a href="https://github.com/nlohmann/json">nlohmann/json</a></td></tr>
  <tr><td><a href="https://github.com/deepseek-ai/deepseek-recipe">deepseek-recipe</a></td><td><a href="https://github.com/pytorch/torchcodec">torchcodec</a></td><td><a href="https://github.com/mlc-ai/xgrammar">XGrammar</a></td><td><a href="https://github.com/kazuho/picojson">picojson</a></td></tr>
  <tr><td><a href="https://github.com/deepseek-ai/FlashMLA">FlashMLA</a></td><td><a href="https://github.com/triton-lang/triton">Triton</a></td><td><a href="https://github.com/apache/tvm-ffi">Apache TVM FFI</a></td><td></td></tr>
  <tr><td><a href="https://github.com/deepseek-ai/DeepEP">DeepEP</a></td><td><a href="https://github.com/tile-ai/tilelang">TileLang</a></td><td><a href="https://github.com/ggml-org/llama.cpp">llama.cpp</a></td><td></td></tr>
  <tr><td><a href="https://github.com/flashinfer-ai/flashinfer">FlashInfer</a></td><td><a href="https://github.com/NVIDIA/cutlass">CUTLASS</a></td><td><a href="https://github.com/zeromq/libzmq">ZeroMQ</a></td><td></td></tr>
</table>
