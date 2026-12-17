#!/usr/bin/env python3
"""Compile one DeepGEMM kernel the way sgl-deep-gemm's JIT does.

sgl-deep-gemm builds every DeepGEMM kernel on first use: each implementation
formats a kernel.cu that instantiates one template and hands it to DeepJIT,
which compiles it with nvcc (DeepJIT's flags plus DeepGEMM's own) and loads
the cubin's only kernel. This tool does the same for an entry the server
derived from its configuration:

  {"header": "deep_gemm/impls/<impl>.cuh", "function": "<impl>",
   "template_arguments": ["...", ...]}

The headers are the installed sgl-deep-gemm release's (deep_gemm/include,
which bundles its CuTe/CUTLASS); its version must be the one
kernels/specs/compiler_releases.json pins. Nothing is imported from it.

  deep_gemm_kernels.py compile-one --entry JSON --arch 90 --output DIR

writes DIR/kernel.cu and DIR/kernel.cubin and prints one JSON line:
  {"cubin": "<path>", "symbol": "<mangled name>", "nvcc": "<nvcc --version>",
   "sgl_deep_gemm": "<version>", "flags": [...]}
"""

from __future__ import annotations

import kernel_specs

import argparse
import importlib.metadata
import importlib.util
import json
import os
import re
import shutil
import struct
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
SPEC = kernel_specs.directory() / "compiler_releases.json"
DISTRIBUTION = "sgl-deep-gemm"


def pinned_version() -> str:
    return json.loads(SPEC.read_text())["sgl_deep_gemm_version"]


def include_dir() -> Path:
    """deep_gemm/include of the installed release, located without importing it."""
    version = importlib.metadata.version(DISTRIBUTION)
    if version != pinned_version():
        raise RuntimeError(f"{DISTRIBUTION} {version} is installed, "
                           f"kernels/specs/compiler_releases.json pins {pinned_version()}")
    spec = importlib.util.find_spec("deep_gemm")
    if spec is None or not spec.submodule_search_locations:
        raise RuntimeError(f"{DISTRIBUTION} {version} has no deep_gemm package")
    include = Path(list(spec.submodule_search_locations)[0]) / "include"
    if not (include / "deep_gemm").is_dir():
        raise RuntimeError(f"{include} has no deep_gemm headers")
    return include


def nvcc_path() -> str:
    """The toolkit's nvcc: CUDACXX, else the one next to the configured
    ptxas (the build's toolkit), else nvcc on PATH."""
    if os.environ.get("CUDACXX"):
        return os.environ["CUDACXX"]
    ptxas = os.environ.get("TRITON_PTXAS_BLACKWELL_PATH") or os.environ.get("TRITON_PTXAS_PATH")
    if ptxas and (Path(ptxas).parent / "nvcc").is_file():
        return str(Path(ptxas).parent / "nvcc")
    found = shutil.which("nvcc")
    if not found:
        raise RuntimeError("DeepGEMM runtime compiler not found: set CUDACXX or put nvcc on PATH")
    return found


def nvcc_version(nvcc: str) -> str:
    text = subprocess.run([nvcc, "--version"], capture_output=True, text=True,
                          check=True).stdout
    match = re.search(r"release (\d+)\.(\d+)", text)
    if not match:
        raise RuntimeError(f"cannot read the release of {nvcc}")
    # CUDA::get_compiler_info: DeepJIT needs the arch-family suffix.
    if (int(match.group(1)), int(match.group(2))) < (12, 9):
        raise RuntimeError(f"{nvcc} is {match.group(1)}.{match.group(2)}; "
                           "DeepGEMM needs NVCC >= 12.9")
    return text.strip()


def arch_name(arch: int) -> str:
    """The compile architecture: DeepJIT's Device::get_arch() (sm_90a,
    family suffix above SM90), with DeepGEMM's init_jit overrides (100f for
    SM100 other than SM101, 120f for every SM12x)."""
    major, minor = divmod(arch, 10)
    if major == 10 and minor != 1:
        return "100f"
    if major == 12:
        return "120f"
    if major < 9:
        return str(arch)
    return f"{arch}a" if major == 9 else f"{arch}f"


def nvcc_flags(arch: int, include: Path) -> list[str]:
    """CompilerOptions::get_flags for DeepJIT's default options (JIT_* debug
    switches off, JIT_CPP_STANDARD 20) and DeepGEMM's init_jit additions, then
    the include path, in DeepJIT's order."""
    flags = [f"--gpu-architecture=sm_{arch_name(arch)}", "-O3", "--compiler-options=-O3",
             "--ptxas-options=--register-usage-level=10", "-std=c++20",
             "--compiler-options=-fPIC", "--compiler-options=-fconcepts",
             "--expt-relaxed-constexpr", "--expt-extended-lambda",
             "--diag-suppress=39,161,174,177,186,940",
             "--compiler-options=-Wno-deprecated-declarations,-Wno-abi"]
    if arch // 10 == 12:
        flags.append("-gencode=arch=compute_120f,code=sm_120f")
    return [*flags, "--include-path", str(include)]


def kernel_source(entry: dict) -> str:
    """The translation unit an implementation formats: include its header and
    take the address of the instantiation."""
    arguments = ",\n".join(f"        {argument}" for argument in entry["template_arguments"])
    return (f"#include <{entry['header']}>\n\n"
            "using namespace deep_gemm;\n\n"
            "static void __instantiate_kernel() {\n"
            f"    auto ptr = reinterpret_cast<void*>(&{entry['function']}<\n"
            f"{arguments}\n"
            "    >);\n"
            "};\n")


def release_entry(entry: dict, version: str) -> dict:
    """Bind existing native calls to the entrypoints the DeepGEMM wheel uses.

    0.2.8's fp8_mqa_logits/fp8_paged_mqa_logits Python aliases explicitly
    select the legacy implementation (including compressed/clean output).
    The new BF16-output MQA API has a different contract and is not a
    substitute for these aliases.
    """
    entry = {**entry, "template_arguments": list(entry["template_arguments"])}
    if version == "0.2.8":
        if entry["function"] == "sm90_fp8_gemm_1d2d_impl":
            args = entry["template_arguments"]
            if len(args) == 21:
                if args[-2] != "epilogue::transform::EpilogueIdentity":
                    raise ValueError("DeepGEMM 0.2.8 SM90 FP8 supports the identity epilogue only")
                del args[-2]
        elif entry["function"] in {
                "sm90_fp8_mqa_logits", "sm90_fp8_paged_mqa_logits",
                "sm100_mqa_logits", "sm100_paged_mqa_logits",
                "sched::sm100_paged_mqa_logits_metadata"} and not (
                    # Unified sm100_mqa_logits in 0.2.8 has 13 template
                    # arguments, unlike the legacy 16-argument kernel.
                    # Its 0.2.3 name was sm100_bf16_mqa_logits.
                    entry["function"] == "sm100_mqa_logits" and len(entry["template_arguments"]) == 13):
            if not entry["header"].startswith("deep_gemm/legacy/"):
                entry["header"] = entry["header"].replace("deep_gemm/", "deep_gemm/legacy/", 1)
            entry["function"] = "legacy::" + entry["function"]
    return entry


def entry_functions(cubin: Path) -> list[str]:
    """Names of the cubin's kernel entry functions: the .symtab symbols that
    `cuobjdump -symbols` lists as STT_FUNC with STO_ENTRY (st_other bit
    0x10), read from the ELF directly so no cuobjdump is needed."""
    data = cubin.read_bytes()
    if data[:4] != b"\x7fELF" or data[4] != 2 or data[5] != 1:
        raise RuntimeError(f"{cubin} is not a little-endian ELF64 cubin")
    section_offset, = struct.unpack_from("<Q", data, 0x28)
    entry_size, count = struct.unpack_from("<HH", data, 0x3A)
    sections = [struct.unpack_from("<IIQQQQIIQQ", data, section_offset + i * entry_size)
                for i in range(count)]
    names = []
    for _, kind, _, _, offset, size, link, _, _, symbol_size in sections:
        if kind != 2:  # SHT_SYMTAB
            continue
        strings_offset = sections[link][4]
        for position in range(offset, offset + size, symbol_size):
            name, info, other = struct.unpack_from("<IBB", data, position)
            if info & 0xF != 2 or not other & 0x10:  # STT_FUNC, STO_ENTRY
                continue
            end = data.index(b"\0", strings_offset + name)
            names.append(data[strings_offset + name:end].decode())
    return names


def kernel_symbol(cubin: Path) -> str:
    """The cubin's only kernel, which Kernel::load requires
    (cuLibraryGetKernelCount == 1) and takes."""
    symbols = entry_functions(cubin)
    if len(symbols) != 1:
        raise RuntimeError(f"{cubin} has {len(symbols)} entry functions, expected one: {symbols}")
    return symbols[0]


def validate(entry: dict) -> None:
    if not isinstance(entry.get("header"), str) or not re.fullmatch(
            r"deep_gemm/(?:legacy/)?(?:impls|scheduler)/[A-Za-z0-9_]+\.cuh", entry["header"]):
        raise ValueError(f"invalid DeepGEMM header {entry.get('header')!r}")
    if not isinstance(entry.get("function"), str) or not re.fullmatch(
            r"[A-Za-z_][A-Za-z0-9_]*(?:::[A-Za-z_][A-Za-z0-9_]*)*", entry["function"]):
        raise ValueError(f"invalid DeepGEMM function {entry.get('function')!r}")
    arguments = entry.get("template_arguments")
    if not isinstance(arguments, list) or not arguments or not all(
            isinstance(a, str) and re.fullmatch(r"[A-Za-z0-9_:.\-]+", a) for a in arguments):
        raise ValueError(f"invalid DeepGEMM template arguments {arguments!r}")


def compile_one(entry: dict, arch: int, output: Path) -> dict:
    validate(entry)
    include = include_dir()
    entry = release_entry(entry, pinned_version())
    validate(entry)
    nvcc = nvcc_path()
    identity = nvcc_version(nvcc)
    flags = nvcc_flags(arch, include)
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    source = output / "kernel.cu"
    cubin = output / "kernel.cubin"
    source.write_text(kernel_source(entry))
    # CUDA::compile runs nvcc inside the kernel's own directory.
    run = subprocess.run([nvcc, str(source), "--cubin", "--output-file", str(cubin), *flags],
                         cwd=output, capture_output=True, text=True)
    if run.returncode != 0:
        raise RuntimeError(f"NVCC failed for {entry['function']}: "
                           f"{(run.stderr or run.stdout).strip()[-1200:]}")
    return {"cubin": str(cubin), "symbol": kernel_symbol(cubin), "nvcc": identity,
            "sgl_deep_gemm": importlib.metadata.version(DISTRIBUTION),
            "flags": flags[:-2]}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    one = sub.add_parser("compile-one", help="compile one entry into a directory")
    one.add_argument("--entry", required=True, help="the entry as JSON")
    one.add_argument("--arch", type=int, required=True, help="compute capability, e.g. 90")
    one.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(compile_one(json.loads(args.entry), args.arch, args.output)), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
