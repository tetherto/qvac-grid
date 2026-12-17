"""Triton kernels of the packages: specializations rebuilt from their keys.

No package ships Triton cubins: every package compiles its Triton kernels at
run time (tools/aot/triton_compile_sidecar.py). The server sends the kernel's
name and Triton's specialization key; the sidecar rebuilds Triton's own
serialized specialization from them (specialization_from_key: the JSON that
triton.runtime.jit.serialize_specialization_data produces and
JITFunction.preload consumes) and compiles it (compile_specialization) through
triton.compile(ASTSource(...), target=GPUTarget(...)); @gluon.jit uses
GluonASTSource. No GPU is needed. Kernel definitions are imported from the
qvac_grid_triton_kernels package that tools/aot/extract_python_kernels.py
generates from the downloaded source release (QVAC_GRID_PY_KERNELS_DIR); the
release itself is never imported.

The Triton version is pinned in docker/requirements-build.txt and in
kernels/specs/compiler_releases.json; the sidecar refuses a different
installed version.
"""

from __future__ import annotations

import kernel_specs

import importlib
import json

SPEC = kernel_specs.directory() / "compiler_releases.json"
# Source module prefix -> the generated standalone package.
MODULE_PREFIXES = (("sglang.", "qvac_grid_triton_kernels."),)


def pinned_version() -> str:
    return json.loads(SPEC.read_text())["triton_version"]


def drop_host_paths(data: dict) -> dict:
    """Removes the absolute libdevice path Triton records in the options.

    It names the compiling machine's Triton install; the building Triton
    supplies its own libdevice (the same file for the same Triton version)."""
    data.get("options", {}).pop("extern_libs", None)
    return data


def decode(data: dict):
    """Inverse of triton.runtime.jit.serialize_specialization_data."""
    import triton.language as tl
    from triton.runtime.jit import convert_to_tuple_if_list

    def constant(value):
        if isinstance(value, str) and tl.dtype.is_dtype(value):
            return tl.dtype(value)
        if isinstance(value, dict):
            if "constexpr" in value:
                return tl.constexpr(value["constexpr"])
            if "jit_function" in value:
                module, qualname = value["jit_function"].split(":")
                return getattr(import_kernel_module(module), qualname)
        return value

    constexprs = {tuple(k): constant(v)
                  for k, v in zip(data["constant_keys"], data["constant_vals"])}
    attrs = {tuple(k): v for k, v in zip(data["attrs_keys"], data["attrs_vals"])}
    signature = {k: convert_to_tuple_if_list(v) for k, v in data["signature"].items()}
    options = {k: tuple(v) if isinstance(v, list) else v
               for k, v in data["options"].items() if k != "extern_libs"}
    return constexprs, attrs, signature, options


def import_kernel_module(module: str):
    for upstream, local in MODULE_PREFIXES:
        if module.startswith(upstream):
            module = local + module[len(upstream):]
    return importlib.import_module(module)


def ast_source(fn):
    """Choose the compile source class for a JIT function.

    GluonJITFunction uses GluonASTSource with explicit layouts; Triton
    JITFunction uses ASTSource. Both pass through triton.compile.
    """
    if fn.is_gluon():
        from triton.experimental.gluon._runtime import GluonASTSource
        return GluonASTSource
    from triton.compiler.compiler import ASTSource
    return ASTSource


def resolve_kernel(full_name: str):
    module, _, name = full_name.rpartition(".")
    from triton.runtime.jit import JITFunction
    fn = getattr(import_kernel_module(module), name)
    # Autotuner and Heuristics wrap the JITFunction (and also expose
    # arg_names), possibly nested. GluonJITFunction subclasses JITFunction.
    while not isinstance(fn, JITFunction) and hasattr(fn, "fn"):
        fn = fn.fn
    return fn


PTXAS_OPTIONS = "-suppress-debug-info"


def split_key(key: str):
    """Triton's cache key, str(specialization) + str(options), parsed back.

    The specialization is the list of (type, attribute) pairs the kernel's
    binder produced per argument (("constexpr", value) for constexprs); the
    options are the launch keyword arguments (num_warps, launch_pdl, debug,
    instrumentation_mode, ...)."""
    import ast
    import re

    import triton.language as tl
    cut = key.rindex("]{")
    # Dtype constexprs print as `triton.language.<name>`; read them back as
    # the same tl.dtype objects.
    dtypes = {}

    def placeholder(match):
        dtypes[match.group(0)] = getattr(tl, match.group(1))
        return repr(match.group(0))

    text = re.sub(r"triton\.language\.(\w+)", placeholder, key[:cut + 1])

    def restore(value):
        if isinstance(value, str) and value in dtypes:
            return dtypes[value]
        if isinstance(value, (tuple, list)):
            return type(value)(restore(v) for v in value)
        return value

    return restore(ast.literal_eval(text)), ast.literal_eval(key[cut + 1:])


def bind_constexpr_defaults(fn, specialization):
    """Apply omitted trailing constexpr defaults, as JITFunction's binder does.

    These add no device arguments. Missing runtime or required parameters
    still mean that the native launch ABI does not match the source.
    """
    result = list(specialization)
    if len(result) > len(fn.params):
        raise ValueError(f"{fn.__name__}: too many native arguments")
    for param in fn.params[len(result):]:
        if not param.is_constexpr or not param.has_default:
            raise ValueError(f"{fn.__name__}: missing native argument {param.name}; "
                             "only constexpr defaults can be omitted")
        result.append(("constexpr", param.default))
    return result


def specialization_from_key(name: str, key: str, arch: int, warp_size: int = 32) -> dict:
    """Triton's serialized specialization for `key`.

    Reproduces JITFunction.run -> _pack_args on a cache miss: options from
    backend.parse_options(launch options); the signature pairs the kernel's
    argument names with the key's types; constexprs are the key's
    ("constexpr", value) entries; attributes parse each specialization string
    ('D' -> tt.divisibility 16), skipping do_not_specialize arguments
    (attribute None)."""
    from triton.backends.compiler import GPUTarget
    from triton.compiler.compiler import make_backend
    from triton.runtime.jit import (find_paths_if, get_iterable_path,
                                    serialize_specialization_data)
    specialization, launch_options = split_key(key)
    fn = resolve_kernel(name)
    specialization = bind_constexpr_defaults(fn, specialization)
    target = GPUTarget("cuda", arch, warp_size)
    backend = make_backend(target)
    options = backend.parse_options(dict(launch_options))
    sigvals = [entry[0] for entry in specialization]
    signature = dict(zip(fn.arg_names, sigvals))
    values = [entry[1] for entry in specialization]
    constexprs = {path: get_iterable_path(values, path)
                  for path in find_paths_if(sigvals, lambda _, v: v == "constexpr")}
    attrvals = ["" if entry[0] == "constexpr" else entry[1] for entry in specialization]
    attrs = {path: backend.parse_attr(get_iterable_path(attrvals, path))
             for path in find_paths_if(attrvals, lambda _, x: isinstance(x, str))}
    data = json.loads(serialize_specialization_data(
        name, signature, constexprs, attrs, options, key, target))
    return drop_host_paths(data)


def compile_specialization(data: dict):
    """triton.compile of a serialized specialization, as the sidecar compiles it.

    Returns (CompiledKernel, compile options)."""
    import triton
    from triton.backends.compiler import GPUTarget
    fn = resolve_kernel(data["name"])
    constexprs, attrs, signature, options = decode(data)
    # The cubin's debug sections record the kernel files' absolute paths
    # (and mtimes), which would make its bytes depend on where the build
    # ran; ptxas drops them. Line info itself stays enabled, since turning
    # it off changes LLVM's register allocation for some kernels.
    assert not options.get("ptx_options"), data["name"]
    options = dict(options, ptx_options=PTXAS_OPTIONS)
    kernel = triton.compile(ast_source(fn)(fn, signature, constexprs, attrs),
                            target=GPUTarget(**data["target"]), options=options)
    return kernel, options


def check_native_launch(name: str, signature: dict, metadata) -> None:
    """Rejects a compiled kernel the native launcher (src/kernels/triton_cubin.cpp)
    cannot launch the way Triton's own launcher would.

    Triton's CUDA launcher (triton/backends/nvidia/driver.py CudaLauncher and
    driver.c launch) expands host tensor descriptors, allocates the global
    and profile scratch buffers the metadata sizes, launches num_ctas-CTA
    clusters over gridX * num_ctas blocks, and launches cooperatively when
    asked. TritonCubin passes the kernel's own arguments followed by two null
    scratch pointers, with the PDL attribute only; anything else would run
    with a wrong argument list or a null scratch buffer."""
    unsupported = []
    if any(isinstance(t, str) and t.startswith("tensordesc") for t in signature.values()):
        unsupported.append("host tensor descriptor arguments")
    if metadata.global_scratch_size:
        unsupported.append(f"global_scratch_size {metadata.global_scratch_size}")
    if metadata.profile_scratch_size:
        unsupported.append(f"profile_scratch_size {metadata.profile_scratch_size}")
    if metadata.num_ctas != 1:
        unsupported.append(f"num_ctas {metadata.num_ctas}")
    if metadata.launch_cooperative_grid:
        unsupported.append("launch_cooperative_grid")
    if unsupported:
        raise ValueError(f"{name}: the native Triton launcher does not support "
                         f"{', '.join(unsupported)}")
