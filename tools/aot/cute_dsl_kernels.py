#!/usr/bin/env python3
"""Compile one CuTe DSL kernel module at run time.

No package ships CuTe DSL modules: the server's compile sidecar
(tools/aot/triton_compile_sidecar.py) runs `compile-one` for each module a
model needs, with the parameters the server derived from the model and the
device, on that device. kernels/specs/cute_dsl_kernels.json fixes, per
recipe, the releases it compiles with. Recipes compile kernels shipped by
those releases (flashinfer_python, flash-attn-4, nvidia-cutlass-dsl, and
the CuTe DSL kernel files of the downloaded SGLang release), export them
with export_to_c and link a TVM-FFI shared library. The serving process
never imports these modules. The compile subprocess loads kernel files from
QVAC_GRID_SGLANG_SOURCE_DIR; vendored FA4 keeps its own kernel namespace and
dispatch.

Recipes:
  flashinfer_norm     FlashInfer (fused add) RMSNorm with its cache parameters
  flashinfer_layernorm FlashInfer BF16-input/FP32-affine LayerNorm
  flashinfer_rmsnorm  FlashInfer strided BF16 RMSNorm, compiled for an explicit
                      SM arch
  fa4_varlen_decode   FlashAttention-4 varlen decode. Its compile is triggered
                      by launches on CUDA tensors, so it needs a GPU: one at
                      most BIN_BATCH_SEARCH_THRESH rows (exported as func) and
                      one above it, which also compiles FA4's tile cumsum
                      (func_tile_cumsum, tile_cumsum). The launches check the
                      tile height and PackGQA choice the caller sizes the
                      kernel's tensormap workspace with
  flashinfer_gdn_cp   FlashInfer's SM90 context-parallel gated-delta prefill
                      (delta_rule_cp_sm90.py): one CP run on an SM90 GPU
                      compiles its four kernels and a second run with state
                      checkpoints its checkpointing prefill variant; they are
                      exported and linked into one TVM-FFI library as
                      gdn_cp_{t_precompute,mn_precompute,fixup,prefill,
                      prefill_checkpoints}
  flashinfer_gdn_prefill
                      FlashInfer's SM90 (non-CP) gated-delta prefill
                      (delta_rule_sm90.delta_rule_prefill_dsl_sm90) with alpha,
                      beta and an initial state, without and with state
                      checkpoints: one run of each on an SM90 GPU compiles
                      them (FlashInfer compiles them with the TVM-FFI host
                      ABI), exported as gdn_prefill and gdn_prefill_checkpoints
  sglang_kda_mtp_verify
                      Fused KDA conv + recurrence speculative verify
                      (kernels/ops/attention/kda_decode_mtp.py,
                      fused_kda_decode_mtp_dspark) for the exact static
                      tensor layouts, batch and draft width of one call, as
                      the kernel's in-process cache keys it; SM10x only
  kda_qwen3x_nvfp4_gemm
                      Kernel Design Agents NVFP4 GEMM for SM120
                      (kda_kernels/qwen3x_nvfp4_gemm_sm120.py): the
                      specialization _compile_decode_kernel builds for one
                      (sf_m, sf_n, sf_k) and scheduler/epilogue/cache-policy
                      choice, compiled on the target GPU

Every module links NVIDIA's libcute_dsl_runtime.so from the nvidia-cutlass-dsl
release, located through cute.runtime.find_runtime_libraries and checked
against the SHA-256 the spec records (its cute_dsl_runtime entry).
compile-one keeps a copy under <output dir>/runtime-<sha256 prefix>/ and
reports it; NVIDIA's license does not allow shipping it, so deployments
either set QVAC_GRID_CUTE_DSL_RUNTIME or use that copy (both verified by the
C++ runtime).
"""

from __future__ import annotations

import kernel_specs

import argparse
import hashlib
import importlib.metadata
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SPEC = kernel_specs.directory() / "cute_dsl_kernels.json"


def exported(library: Path) -> set[str]:
    out = subprocess.run(["nm", "-D", "--defined-only", str(library)],
                         check=True, capture_output=True, text=True).stdout
    return {line.split()[-1] for line in out.splitlines() if line.split()}


def require_versions(expected: dict) -> dict:
    found = {name: importlib.metadata.version(name) for name in expected}
    if found != expected:
        raise SystemExit(f"CuTe DSL build dependencies differ from the spec: "
                         f"{found} != {expected}")
    return found


def cutlass_dsl_dir() -> Path:
    import nvidia_cutlass_dsl
    return Path(nvidia_cutlass_dsl.__path__[0])


def recipe_flashinfer_rmsnorm(entry: dict, output: Path, cuda_home: Path) -> None:
    from flashinfer.norm.kernels.rmsnorm import _get_compiled_rmsnorm_kernel
    p = entry["parameters"]
    # FlashInfer caches on (dtype, H, weight_bias, enable_pdl, sm_version,
    # contiguous); eps is a runtime argument.
    compiled = _get_compiled_rmsnorm_kernel(
        p["dtype"], p["hidden"], weight_bias=float(p["weight_bias"]),
        enable_pdl=bool(p["enable_pdl"]), sm_version=p["sm"],
        contiguous=p["contiguous"])
    with tempfile.TemporaryDirectory() as scratch:
        obj = Path(scratch) / "kernel.o"
        compiled.export_to_c(str(obj), p["function_name"], enable_pic=True,
                             export_only_tvm_ffi_symbols=False)
        # Dynamically, like FA4 and GDN CP: the module holds only the kernel,
        # and NVIDIA's runtime comes from the deployment.
        _link_cute_modules([obj], output)


def recipe_flashinfer_norm(entry: dict, output: Path, cuda_home: Path) -> None:
    """FlashInfer CuTe DSL (fused add) RMSNorm, exactly the specialization
    flashinfer.norm.kernels caches for (dtype, H, weight_bias, enable_pdl,
    sm_version, contiguous). eps and M stay runtime arguments."""
    from flashinfer.norm.kernels import fused_add_rmsnorm, rmsnorm
    p = entry["parameters"]
    compile_fn = {
        "rmsnorm": rmsnorm._get_compiled_rmsnorm_kernel,
        "fused_add_rmsnorm": fused_add_rmsnorm._get_compiled_fused_add_rmsnorm_kernel,
    }[p["kind"]]
    compiled = compile_fn(p["dtype"], p["hidden"], float(p["weight_bias"]),
                          bool(p["enable_pdl"]), p["sm"], contiguous=p["contiguous"])
    with tempfile.TemporaryDirectory() as scratch:
        obj = Path(scratch) / "kernel.o"
        compiled.export_to_c(str(obj), p["function_name"], enable_pic=True,
                             export_only_tvm_ffi_symbols=False)
        _link_cute_modules([obj], output)


def recipe_flashinfer_layernorm(entry: dict, output: Path, cuda_home: Path) -> None:
    from flashinfer.norm.kernels.layernorm import _get_compiled_layernorm_kernel
    p = entry["parameters"]
    compiled = _get_compiled_layernorm_kernel(
        p["dtype"], p["gamma_dtype"], p["hidden"], p["enable_pdl"])
    with tempfile.TemporaryDirectory() as scratch:
        obj = Path(scratch) / "kernel.o"
        compiled.export_to_c(str(obj), p["function_name"], enable_pic=True,
                             export_only_tvm_ffi_symbols=False)
        _link_cute_modules([obj], output)


def recipe_fa4_varlen_decode(entry: dict, output: Path, cuda_home: Path) -> None:
    import torch
    import flash_attn.cute.interface as fa
    p = entry["parameters"]
    if not torch.cuda.is_available():
        raise SystemExit(f"{entry['id']}: the FA4 recipe compiles through one launch "
                         "and needs a CUDA device")
    heads, kv_heads = p["query_heads"], p["kv_heads"]
    head_dim, selected = p["head_dim"], p["max_seqlen_k"]
    threshold = p["max_batch_without_tile_cumsum"]
    if fa.BIN_BATCH_SEARCH_THRESH != threshold:
        raise SystemExit(f"{entry['id']}: FA4 adds its tile cumsum above "
                         f"{fa.BIN_BATCH_SEARCH_THRESH} rows, the caller assumes {threshold}")
    if p["batch"] > threshold:
        raise SystemExit(f"{entry['id']}: batch {p['batch']} must be at most {threshold}")
    # The caller sizes the SM90/SM100 tensormap workspace the kernel takes
    # last (one 16 x int64 V-descriptor slot per CTA) as flash_attn.cute's
    # interface does, from the tile height and PackGQA choice; record what
    # FA4 chose and require the caller's values.
    chosen = []
    fwd_config = fa._get_fwd_config

    def observe_fwd_config(*args, **kwargs):
        config = fwd_config(*args, **kwargs)
        chosen.append(dict(tile_m=config.m_block_size, pack_gqa=bool(kwargs["pack_gqa"]),
                           num_splits=config.num_splits))
        return config

    def launch(batch):
        """One FA4 varlen decode of `batch` single-token sequences; returns
        the forward and tile-cumsum kernels it compiled."""
        query = torch.zeros((batch, heads, head_dim), dtype=torch.bfloat16, device="cuda")
        key = torch.zeros((batch * selected, kv_heads, head_dim), dtype=torch.bfloat16,
                          device="cuda")
        cu_q = torch.arange(batch + 1, dtype=torch.int32, device="cuda")
        fa._flash_attn_fwd.compile_cache.clear()
        fa._compute_tile_cumsum.compile_cache.clear()
        fa.flash_attn_varlen_func(query, key, torch.zeros_like(key), cu_seqlens_q=cu_q,
                                  cu_seqlens_k=cu_q * selected, max_seqlen_q=1,
                                  max_seqlen_k=selected, softmax_scale=head_dim ** -0.5,
                                  causal=p["causal"])
        torch.cuda.synchronize()
        forward = list(fa._flash_attn_fwd.compile_cache.cache.values())
        cumsum = list(fa._compute_tile_cumsum.compile_cache.cache.values())
        if len(forward) != 1:
            raise SystemExit(f"{entry['id']}: expected one FA4 specialization for "
                             f"{batch} rows, found {len(forward)}")
        return forward[0], cumsum

    # Up to BIN_BATCH_SEARCH_THRESH rows FA4 launches the kernel without a
    # tile cumsum; above it, _compute_tile_cumsum (CuSeqlensToBlocksKernel
    # over cu_seqlens_q) feeds the variant compiled to take cu_total_m_blocks.
    fa._get_fwd_config = observe_fwd_config
    try:
        plain, plain_cumsum = launch(p["batch"])
        tiled, tiled_cumsum = launch(threshold + 1)
    finally:
        fa._get_fwd_config = fwd_config
    expected = dict(tile_m=p["tile_m"], pack_gqa=p["pack_gqa"], num_splits=1)
    if chosen != [expected, expected]:
        raise SystemExit(f"{entry['id']}: FA4 chose {chosen}, the caller assumes {expected}")
    if plain_cumsum or len(tiled_cumsum) != 1:
        raise SystemExit(f"{entry['id']}: expected a tile cumsum only above {threshold} "
                         f"rows, got {len(plain_cumsum)} and {len(tiled_cumsum)}")
    exports = {"func": plain, "func_tile_cumsum": tiled, "tile_cumsum": tiled_cumsum[0]}
    objcopy = shutil.which("objcopy")
    if objcopy is None:
        raise SystemExit("objcopy (binutils) is required to link the FA4 decode module")
    with tempfile.TemporaryDirectory() as scratch:
        objects = []
        for export, function in exports.items():
            raw = Path(scratch) / f"{export}.raw.o"
            obj = Path(scratch) / f"{export}.o"
            function.export_to_c(str(raw), function_name=export, enable_pic=True)
            # Each export carries its own copy of CuTe's module-loading
            # helpers; keep only its entry point global (as for GDN CP).
            subprocess.run([objcopy, f"--keep-global-symbol=__tvm_ffi_{export}",
                            str(raw), str(obj)], check=True)
            objects.append(obj)
        _link_cute_modules(objects, output)


def recipe_sglang_fa4_varlen(entry: dict, output: Path, cuda_home: Path) -> None:
    """Compile the vendored FA4 for VisionFlash4Attention, using its
    device/config dispatch. The launch uses dense Q/K/V, for which
    flash_attention_v4.flash_attn_varlen_func passes its arguments unchanged.

    On SM10x interface._flash_attn_fwd keys its compile on dtype, head dims,
    Q/KV heads and q_stage; Q/K/V layouts are dynamic and sequence lengths
    reach the key only through q_stage. The caller derives q_stage as FA4 does
    and the launch is checked against FA4's own tile/q_stage choice.
    """
    import importlib
    import torch
    p = entry["parameters"]
    source = sglang_source(entry["source"])
    root = Path(os.environ["QVAC_GRID_SGLANG_SOURCE_DIR"]) / "python"
    sys.path.insert(0, str(root))
    # Compilation is process-local; only our verified external cache persists.
    os.environ["SGLANG_CUTE_AOT_CACHE_DIR"] = ""
    fa = importlib.import_module("sglang.kernels.ops.attention.flash_attn.cute.interface")
    if Path(fa.__file__).resolve() != source.resolve():
        raise SystemExit("FA4 must be imported from the pinned SGLang source")
    heads, kv_heads, tile_m = p["query_heads"], p["kv_heads"], p["tile_m"]
    if heads <= 0 or kv_heads <= 0 or heads % kv_heads or p["q_stage"] not in (1, 2):
        raise SystemExit("FA4 vision requires divisible Q/KV heads and q_stage 1 or 2")
    packed = heads // kv_heads
    # One sequence whose packed rows select the requested q_stage.
    length = max(1, tile_m // packed) + (p["q_stage"] - 1)
    if (2 if length * packed > tile_m else 1) != p["q_stage"]:
        raise SystemExit(f"no sequence length selects q_stage {p['q_stage']} for {packed} packed heads")
    dtype = getattr(torch, p["dtype"])
    tensors = [torch.zeros((length, n, dim), dtype=dtype, device="cuda")
               for n, dim in ((heads, p["head_dim"]), (kv_heads, p["head_dim"]),
                              (kv_heads, p["head_dim_v"]))]
    cu = torch.tensor([0, length], dtype=torch.int32, device="cuda")
    chosen = []
    classes = [fa.FlashAttentionForwardSm100, fa.BlackwellFusedMultiHeadAttentionForward]
    originals = [cls.__init__ for cls in classes]

    def observe(original):
        def init(self, *args, **kwargs):
            chosen.append(dict(tile_m=kwargs.get("m_block_size"), q_stage=kwargs.get("q_stage")))
            original(self, *args, **kwargs)
        return init

    fa._flash_attn_fwd.compile_cache.clear()
    try:
        for cls, original in zip(classes, originals):
            cls.__init__ = observe(original)
        with torch.inference_mode():
            fa.flash_attn_varlen_func(*tensors, cu_seqlens_q=cu, cu_seqlens_k=cu,
                max_seqlen_q=length, max_seqlen_k=length,
                softmax_scale=p["head_dim"] ** -.5, causal=False)
        torch.cuda.synchronize()
    finally:
        for cls, original in zip(classes, originals):
            cls.__init__ = original
    expected = dict(tile_m=tile_m, q_stage=p["q_stage"])
    if chosen != [expected]:
        raise SystemExit(f"FA4 chose {chosen}, the caller assumes {expected}")
    compiled = list(fa._flash_attn_fwd.compile_cache.cache.values())
    if len(compiled) != 1:
        raise SystemExit(f"expected one pinned FA4 varlen kernel, found {len(compiled)}")
    with tempfile.TemporaryDirectory() as scratch:
        obj = Path(scratch) / "kernel.o"
        compiled[0].export_to_c(str(obj), "func", enable_pic=True)
        _link_cute_modules([obj], output)


def sglang_source(relative: str) -> Path:
    """A file of the source tree that QVAC_GRID_SGLANG_SOURCE_DIR names."""
    root = os.environ.get("QVAC_GRID_SGLANG_SOURCE_DIR")
    if not root:
        raise SystemExit("QVAC_GRID_SGLANG_SOURCE_DIR must point at the SGLang release tree")
    path = Path(root) / relative
    if not path.is_file():
        raise SystemExit(f"SGLang release has no {relative}")
    return path


def recipe_kda_qwen3x_nvfp4_gemm(entry: dict, output: Path, cuda_home: Path) -> None:
    """The kernel qwen3x_nvfp4_gemm_sm120._run_qwen3x_nvfp4_gemm compiles for
    one call shape: M, N and K stay symbolic, the scale-factor tile counts
    and the three schedule choices are fixed at compile time."""
    import importlib.util
    import torch
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        raise SystemExit(f"{entry['id']}: compiles on an SM 12.0 GPU")
    path = sglang_source(entry["source"])
    spec = importlib.util.spec_from_file_location("qvac_grid_kda_" + path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    p = entry["parameters"]
    device = torch.cuda.current_device()
    print(f"{entry['id']}: max_active_clusters={module._max_active_clusters(device)} "
          f"on {torch.cuda.get_device_name(device)}")
    compiled = module._compile_decode_kernel(
        device, p["sf_m"], p["sf_n"], p["sf_k"],
        direct_scheduler=p["direct_scheduler"], m1_epilogue=p["m1_epilogue"],
        cache_policy=p["cache_policy"])
    with tempfile.TemporaryDirectory() as scratch:
        obj = Path(scratch) / "kernel.o"
        compiled.export_to_c(str(obj), p["function_name"], enable_pic=True,
                             export_only_tvm_ffi_symbols=False)
        _link_cute_modules([obj], output)


def _link_cute_modules(objects: list[Path], output: Path) -> None:
    """Link exported CuTe objects into one TVM-FFI library against
    libcute_dsl_runtime.so and libtvm_ffi. No RUNPATH: the C++ runtime loads
    the deployment's verified copy of NVIDIA's runtime globally first, and the
    module's dependency resolves to it by SONAME."""
    import tvm_ffi
    runtime = output.parent / "libcute_dsl_runtime.so"
    if not runtime.is_file():
        raise SystemExit("build cute_dsl_runtime before the modules that link it")
    subprocess.run([os.environ.get("CXX", "c++"), "-shared", *map(str, objects),
                    f"-L{output.parent}", "-lcute_dsl_runtime",
                    f"-L{Path(tvm_ffi.__file__).parent / 'lib'}", "-ltvm_ffi",
                    "-o", str(output)], check=True)


# (FlashInfer CP kernel class, needs_checkpointing) -> exported name the C++
# runtime loads (src/layers/attention/flashinfer_gdn_prefill.cpp).
# The fixup variant is the one FlashInfer selects for more than 16 value
# heads. Only the prefill kernel specializes on state checkpointing; the
# other kernels have no such attribute (None).
_GDN_CP_EXPORTS = {
    ("CPDeltaRuleTPrecomputeSm90", None): "gdn_cp_t_precompute",
    ("CPDeltaRuleMNPrecomputeSm90", None): "gdn_cp_mn_precompute",
    ("CPDeltaRuleFixupHmmaSm90", None): "gdn_cp_fixup",
    ("CPDeltaRulePrefillSm90", False): "gdn_cp_prefill",
    ("CPDeltaRulePrefillSm90", True): "gdn_cp_prefill_checkpoints",
}
# Checkpoint interval of the warm-up run; the kernels take it at run time.
_GDN_CP_CHECKPOINT_EVERY = 64


def _compiled_class_name(cache_key) -> str:
    """Kernel class of a FlashInfer cached_compile entry.

    Keys are (compile_key, options); compile_key starts with the kernel
    object's MRO, stored as the tuple itself or, for automatically generated
    keys, as its string form.
    """
    mro = cache_key[0][0]
    if isinstance(mro, tuple):
        return mro[0].__name__
    match = re.match(r"\(<class '([^']+)'", str(mro))
    return match.group(1).rsplit(".", 1)[-1] if match else ""


def _compiled_attribute(cache_key, name: str):
    """A kernel attribute recorded in a FlashInfer cached_compile key, after
    the MRO, as (name, value) pairs; None when the kernel has no such
    attribute."""
    for item in cache_key[0][1:]:
        if isinstance(item, tuple) and len(item) == 2 and item[0] == name:
            return item[1]
    return None


def recipe_flashinfer_gdn_cp(entry: dict, output: Path, cuda_home: Path) -> None:
    import torch
    from flashinfer.gdn_kernels.delta_rule_dsl import custom_compile_cache
    from flashinfer.gdn_kernels.delta_rule_dsl.delta_rule_cp_sm90 import (
        cp_delta_rule_dsl_sm90,
    )
    p = entry["parameters"]
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        raise SystemExit(f"{entry['id']}: FlashInfer compiles the SM90 CP kernels "
                         "on first use and needs an SM90 GPU")
    heads, value_heads, dim, chunk = p["H"], p["HV"], p["D"], p["cp_chunk_len"]
    if value_heads <= 16:
        raise SystemExit(f"{entry['id']}: the exported fixup is the hmma variant, "
                         "which FlashInfer selects only for more than 16 value heads")
    # Two CP chunks, an initial state and a final state: exactly the kernel
    # variants the runtime calls (it always passes and reads both states).
    # A second run adds state checkpoints, which FlashInfer 0.7.2 serves on
    # the CP path too (chunk_gated_delta_rule passes them to
    # cp_delta_rule_dsl_sm90); it compiles only the checkpointing prefill.
    tokens = 2 * chunk
    device = torch.device("cuda")
    generator = torch.Generator(device=device).manual_seed(0)
    bf16 = dict(dtype=torch.bfloat16, device=device)
    fp32 = dict(dtype=torch.float32, device=device)
    query = torch.randn((tokens, heads, dim), generator=generator, **bf16)
    key = torch.nn.functional.normalize(
        torch.randn((tokens, heads, dim), generator=generator, **fp32), dim=-1).to(torch.bfloat16)
    value = torch.randn((tokens, value_heads, dim), generator=generator, **bf16)
    alpha = torch.rand((tokens, value_heads), generator=generator, **fp32) * 0.5 + 0.5
    beta = torch.rand((tokens, value_heads), generator=generator, **fp32)
    cu_seqlens = torch.tensor([0, tokens], dtype=torch.int64, device=device)
    initial_state = torch.zeros((1, value_heads, dim, dim), **fp32)
    final_state = torch.empty_like(initial_state)
    out = torch.empty_like(value)

    every = _GDN_CP_CHECKPOINT_EVERY
    checkpoints = torch.empty((tokens // every, value_heads, dim, dim), **fp32)
    checkpoint_cu_starts = torch.tensor([0, tokens // every], dtype=torch.int64,
                                        device=device)

    custom_compile_cache._in_mem_compile_cache.clear()
    for checkpoint_args in ({}, dict(state_checkpoints=checkpoints,
                                     checkpoint_cu_starts=checkpoint_cu_starts,
                                     checkpoint_every_n_tokens=every)):
        cp_delta_rule_dsl_sm90(out, final_state, query, key, value, alpha, beta,
                               cu_seqlens, dim ** -0.5, initial_state=initial_state,
                               max_seqlen=tokens, cp_chunk_len=chunk,
                               **checkpoint_args)
        torch.cuda.synchronize()
        if not torch.isfinite(out).all() or not torch.isfinite(final_state).all():
            raise SystemExit(f"{entry['id']}: the warm-up CP run produced non-finite values")

    compiled = {}
    for cache_key, function in custom_compile_cache._in_mem_compile_cache.items():
        name = (_compiled_class_name(cache_key),
                _compiled_attribute(cache_key, "needs_checkpointing"))
        if name in _GDN_CP_EXPORTS:
            if name in compiled:
                raise SystemExit(f"{entry['id']}: more than one compiled {name}")
            compiled[name] = function
    missing = sorted(set(_GDN_CP_EXPORTS) - set(compiled))
    if missing:
        raise SystemExit(f"{entry['id']}: the CP run did not compile {missing}")

    objcopy = shutil.which("objcopy")
    if objcopy is None:
        raise SystemExit("objcopy (binutils) is required to link the GDN CP module")
    with tempfile.TemporaryDirectory() as scratch:
        objects = []
        for kernel, export in _GDN_CP_EXPORTS.items():
            raw = Path(scratch) / f"{export}.raw.o"
            obj = Path(scratch) / f"{export}.o"
            compiled[kernel].export_to_c(str(raw), function_name=export, enable_pic=True)
            # Each export carries its own copy of CuTe's module-loading helpers
            # under the same names; keep only this export's entry point global
            # so the four objects link into one library without clashes.
            subprocess.run([objcopy, f"--keep-global-symbol=__tvm_ffi_{export}",
                            str(raw), str(obj)], check=True)
            objects.append(obj)
        _link_cute_modules(objects, output)
    expected = entry.get("symbols", [f"__tvm_ffi_{e}" for e in _GDN_CP_EXPORTS.values()])
    extra = sorted(s for s in exported(output)
                   if s.startswith("__tvm_ffi_") and s not in expected)
    if extra:
        raise SystemExit(f"{entry['id']}: unexpected exports {extra}")


# Non-CP prefill variants the runtime calls: (export, checkpoint every N
# tokens). FlashInfer compiles one kernel per (alpha, beta, initial state,
# checkpointing) combination; chunk_gated_delta_rule always passes the first
# three.
_GDN_PREFILL_EXPORTS = (("gdn_prefill", 0), ("gdn_prefill_checkpoints", 64))


def recipe_flashinfer_gdn_prefill(entry: dict, output: Path, cuda_home: Path) -> None:
    import torch
    from flashinfer.gdn_kernels.delta_rule_dsl import custom_compile_cache
    from flashinfer.gdn_kernels.delta_rule_dsl.delta_rule_sm90 import (
        delta_rule_prefill_dsl_sm90,
    )
    # FlashInfer 0.7.2 compiles this kernel with the TVM-FFI host ABI
    # (_SM90_COMPILE_OPTIONS in delta_rule_sm90.py); the exported entry takes
    # the arguments delta_rule_prefill_dsl_sm90 passes.
    p = entry["parameters"]
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        raise SystemExit(f"{entry['id']}: FlashInfer compiles the SM90 prefill kernel "
                         "on first use and needs an SM90 GPU")
    heads, value_heads, dim = p["H"], p["HV"], p["D"]
    device = torch.device("cuda")
    generator = torch.Generator(device=device).manual_seed(0)
    bf16 = dict(dtype=torch.bfloat16, device=device)
    fp32 = dict(dtype=torch.float32, device=device)
    # Two sequences of two chunks each.
    lengths = (128, 128)
    tokens = sum(lengths)
    query = torch.randn((tokens, heads, dim), generator=generator, **bf16)
    key = torch.nn.functional.normalize(
        torch.randn((tokens, heads, dim), generator=generator, **fp32), dim=-1).to(torch.bfloat16)
    value = torch.randn((tokens, value_heads, dim), generator=generator, **bf16)
    alpha = torch.rand((tokens, value_heads), generator=generator, **fp32) * 0.5 + 0.5
    beta = torch.rand((tokens, value_heads), generator=generator, **fp32)
    cu_seqlens = torch.tensor([0, lengths[0], tokens], dtype=torch.int64, device=device)
    initial_state = torch.zeros((len(lengths), value_heads, dim, dim), **fp32)

    compiled = {}
    for export, every in _GDN_PREFILL_EXPORTS:
        final_state = torch.empty_like(initial_state)
        out = torch.empty_like(value)
        checkpoints = cu_starts = None
        if every:
            counts = [length // every for length in lengths]
            cu_starts = torch.tensor([0, counts[0], sum(counts)], dtype=torch.int64,
                                     device=device)
            checkpoints = torch.empty((sum(counts), value_heads, dim, dim), **fp32)
        custom_compile_cache._in_mem_compile_cache.clear()
        delta_rule_prefill_dsl_sm90(out, final_state, query, key, value, initial_state,
                                    alpha, beta, cu_seqlens, dim ** -0.5,
                                    state_checkpoints=checkpoints,
                                    checkpoint_cu_starts=cu_starts,
                                    checkpoint_every_n_tokens=every)
        torch.cuda.synchronize()
        if not torch.isfinite(out).all() or not torch.isfinite(final_state).all():
            raise SystemExit(f"{entry['id']}: the warm-up {export} run produced "
                             "non-finite values")
        functions = list(custom_compile_cache._in_mem_compile_cache.values())
        if len(functions) != 1:
            raise SystemExit(f"{entry['id']}: the {export} run compiled "
                             f"{len(functions)} kernels, expected one")
        compiled[export] = functions[0]

    with tempfile.TemporaryDirectory() as scratch:
        objects = []
        for export, function in compiled.items():
            obj = Path(scratch) / f"{export}.o"
            function.export_to_c(str(obj), function_name=export, enable_pic=True,
                                 export_only_tvm_ffi_symbols=True)
            objects.append(obj)
        _link_cute_modules(objects, output)
    expected = entry.get("symbols", [f"__tvm_ffi_{e}" for e, _ in _GDN_PREFILL_EXPORTS])
    missing = sorted(set(expected) - exported(output))
    if missing:
        raise SystemExit(f"{entry['id']}: missing exports {missing}")


def recipe_cute_dsl_runtime(entry: dict, output: Path, cuda_home: Path) -> None:
    # Find the runtime file through CuTe's own lookup.
    import cutlass.cute as cute
    matches = [Path(m) for m in cute.runtime.find_runtime_libraries(enable_tvm_ffi=True)
               if Path(m).name == "libcute_dsl_runtime.so"]
    matches = [m for m in matches if entry["parameters"]["cuda_major"] in m.parts] or matches
    if len(matches) != 1:
        raise SystemExit(f"expected one {entry['parameters']['cuda_major']} "
                         f"libcute_dsl_runtime.so, found {matches}")
    # The runtime accepts exactly this build (include/qvac_grid/kernels/cute_dsl_runtime.h).
    digest = hashlib.sha256(matches[0].read_bytes()).hexdigest()
    expected = pinned_runtime_sha256(entry)
    if digest != expected:
        raise SystemExit(f"{matches[0]} has sha256 {digest}, expected {expected}")
    # Copy, then rename, so a concurrent compile never links a partial file.
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output.parent, prefix=f".{output.name}.",
                                     delete=False) as partial:
        pass
    try:
        shutil.copyfile(matches[0], partial.name)
        os.replace(partial.name, output)
    except BaseException:
        Path(partial.name).unlink(missing_ok=True)
        raise


def pinned_runtime_sha256(entry: dict) -> str:
    """The SHA-256 the spec records for this CPU architecture's runtime."""
    expected = entry["sha256"]
    if isinstance(expected, dict):  # the wheel's runtime differs per CPU arch
        import platform
        expected = expected[platform.machine()]
    return expected


def recipe_flashinfer_gdn_mtp(entry: dict, output: Path, cuda_home: Path) -> None:
    """Export the exact kernel selected by FlashInfer's public batched MTP API.

    All shape and state-control parameters are part of the sidecar cache key.
    The FlashInfer wrapper chooses inline/warp, tile sizes and device options;
    intercept only its disk-cache wrapper to retain the exportable compilation.
    """
    import torch
    from flashinfer.gdn_decode import gated_delta_rule_mtp
    from flashinfer.gdn_kernels import gdn_decode_mtp

    p = entry["parameters"]
    batch, tokens, heads, value_heads, key_dim, value_dim = (
        int(p[k]) for k in ("B", "T", "H", "HV", "K", "V"))
    bf16 = dict(device="cuda", dtype=torch.bfloat16)
    fp32 = dict(device="cuda", dtype=torch.float32)
    q = torch.zeros((batch, tokens, heads, key_dim), **bf16)
    k = torch.zeros_like(q)
    v = torch.zeros((batch, tokens, value_heads, value_dim), **bf16)
    a = torch.zeros((batch, tokens, value_heads), **bf16)
    b = torch.zeros_like(a)
    a_log = torch.zeros((value_heads,), **fp32)
    dt_bias = torch.zeros((value_heads,), **bf16)
    state = torch.zeros((batch, value_heads, value_dim, key_dim), **fp32)
    indices = torch.arange(batch, device="cuda", dtype=torch.int32)
    intermediate = torch.empty((batch, int(p["cache_steps"]), value_heads,
                                value_dim, key_dim), **fp32)
    compiled = []
    original = gdn_decode_mtp.build_and_load_cute_dsl_kernel

    def capture(module, name, build, **kwargs):
        result = build()
        compiled.append(result)
        return result

    gdn_decode_mtp.build_and_load_cute_dsl_kernel = capture
    try:
        gated_delta_rule_mtp(q, k, v, state, indices, a_log, a, dt_bias, b,
            intermediate_states_buffer=intermediate,
            disable_state_update=bool(p["disable_state_update"]), use_qk_l2norm=True)
        torch.cuda.synchronize()
    finally:
        gdn_decode_mtp.build_and_load_cute_dsl_kernel = original
    if len(compiled) != 1:
        raise RuntimeError(f"expected one FlashInfer MTP compilation, got {len(compiled)}")
    with tempfile.TemporaryDirectory(dir=output.parent) as scratch:
        obj = Path(scratch) / "gdn_mtp.o"
        compiled[0].export_to_c(str(obj), function_name="gdn_mtp", enable_pic=True)
        _link_cute_modules([obj], output)


def recipe_flashinfer_gdn_decode(entry: dict, output: Path, cuda_home: Path) -> None:
    """Export FlashInfer's public FP32-state decode selection unchanged."""
    import torch
    from flashinfer.gdn_decode import gated_delta_rule_decode_pretranspose
    from flashinfer.gdn_kernels import gdn_decode_pretranspose

    p = entry["parameters"]
    batch, heads, value_heads, key_dim, value_dim = (
        int(p[k]) for k in ("B", "H", "HV", "K", "V"))
    bf16 = dict(device="cuda", dtype=torch.bfloat16)
    q = torch.zeros((batch, 1, heads, key_dim), **bf16)
    k = torch.zeros_like(q)
    v = torch.zeros((batch, 1, value_heads, value_dim), **bf16)
    a = torch.zeros((batch, 1, value_heads), **bf16)
    b = torch.zeros_like(a)
    a_log = torch.zeros(value_heads, device="cuda", dtype=torch.float32)
    dt_bias = torch.zeros(value_heads, **bf16)
    state = torch.zeros((batch, value_heads, value_dim, key_dim),
                        device="cuda", dtype=torch.float32)
    indices = torch.arange(batch, device="cuda", dtype=torch.int32)
    compiled = []
    original = gdn_decode_pretranspose.build_and_load_cute_dsl_kernel

    def capture(module, name, build, **kwargs):
        result = build()
        compiled.append(result)
        return result

    gdn_decode_pretranspose.build_and_load_cute_dsl_kernel = capture
    try:
        kwargs = dict(initial_state=state, initial_state_indices=indices) if p["state_pool"] else {}
        gated_delta_rule_decode_pretranspose(q, k, v,
            None if p["state_pool"] else state, a_log, a, dt_bias, b,
            use_qk_l2norm=True, **kwargs)
        torch.cuda.synchronize()
    finally:
        gdn_decode_pretranspose.build_and_load_cute_dsl_kernel = original
    if len(compiled) != 1:
        raise RuntimeError(f"expected one FlashInfer decode compilation, got {len(compiled)}")
    with tempfile.TemporaryDirectory(dir=output.parent) as scratch:
        obj = Path(scratch) / "gdn_decode.o"
        compiled[0].export_to_c(str(obj), function_name="gdn_decode", enable_pic=True)
        _link_cute_modules([obj], output)


def bf16_splitk_selector(path: Path) -> dict:
    """Extract both tactic tables and their unchanged shared selector.

    The selector reads _active_warp_splitk_tactics, the warp table
    initialize_bf16_gemm_config binds: the module default
    (_BF16_WARP_SPLITK_TUNED_TACTICS) on every device but SM107, which merges
    its own table. The module-level default is extracted with the tables."""
    import ast
    names = {"_BF16_SPLITK_TUNED_TACTICS", "_BF16_WARP_SPLITK_TUNED_TACTICS"}
    active = "_active_warp_splitk_tactics"
    def assigns(node, wanted):
        return isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id in wanted for target in node.targets)
    body = ast.parse(path.read_text()).body
    nodes = [node for node in body if assigns(node, names | {active}) or
        (isinstance(node, ast.FunctionDef) and node.name == "use_bf16_splitk_gemm")]
    if len([node for node in nodes if not assigns(node, {active})]) != 3:
        raise RuntimeError("pinned BF16 Split-K selector/tables missing")
    scope = {}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), scope)
    if active in scope and scope[active] is not scope["_BF16_WARP_SPLITK_TUNED_TACTICS"]:
        raise RuntimeError(f"pinned {active} default is not the warp Split-K table")
    return scope


def compile_with_tvm_ffi_stream(build, *args, **kwargs):
    """Adapt a stream-last CuTe builder to the native TVM-FFI ABI."""
    from cutlass.cute import experimental as cute_ext
    from cutlass.cute.runtime import make_fake_stream
    original = cute_ext.compile

    def compile_ffi(*compile_args, **compile_kwargs):
        compile_kwargs["options"] = (compile_kwargs.get("options", "") +
                                      " --enable-tvm-ffi").strip()
        return original(*compile_args[:-1],
                        make_fake_stream(use_tvm_ffi_env_stream=True), **compile_kwargs)

    cute_ext.compile = compile_ffi
    try:
        return build(*args, **kwargs)
    finally:
        cute_ext.compile = original


_BF16_MODULES: dict = {}


def bf16_gemm_module(device: dict | None):
    """The BF16 GEMM module and Split-K selector, its sglang.* imports bound.

    `device` None (compile child): CUDA supplies the SM/count values, as its
    platform helpers do. A resolver passes the requesting device's
    {"sm", "multiprocessors"} so selection runs without a CUDA context."""
    import ast
    import types
    import torch
    key = None if device is None else (device["sm"], device["multiprocessors"])
    if key in _BF16_MODULES:
        return _BF16_MODULES[key]
    path = sglang_source("python/sglang/kernels/ops/gemm/cutedsl_bf16_gemm.py")
    if device is None:
        core_count = lambda dev: torch.cuda.get_device_properties(dev).multi_processor_count
        device_sm = lambda: (lambda cap: cap[0] * 10 + cap[1])(torch.cuda.get_device_capability())
    else:
        core_count = lambda dev: int(device["multiprocessors"])
        device_sm = lambda: int(device["sm"])
    if device_sm() == 107:
        raise RuntimeError("CuTe DSL BF16 GEMM: SM107's merged warp Split-K table is not ported")
    # As with the standalone Triton extractor, adapt only the sglang.* imports.
    # Kernels, constants, heuristics and tactic functions remain unchanged.
    bindings = dict(
        debug_kernel_api=lambda fn: fn,
        get_device_core_count=core_count,
        get_device_sm=device_sm,
        is_sm100_supported=lambda: device_sm() // 10 == 10 and
            tuple(map(int, torch.version.cuda.split(".")[:2])) >= (12, 8),
        direct_register_custom_op=lambda **kwargs: None)
    # sglang.kernels.arch.current_arch(): only num_sms and the SM predicates
    # are read, from the same device values as the helpers above.
    def current_arch():
        sm = device_sm()
        major, minor = sm // 10, sm % 10
        return types.SimpleNamespace(
            num_sms=core_count(None if device is not None else torch.cuda.current_device()),
            is_sm=lambda a, b=None: major == a and (b is None or minor == b),
            is_sm_at_least=lambda a, b=0: (major, minor) >= (a, b))
    bindings["current_arch"] = current_arch
    tree = ast.parse(path.read_text(), filename=str(path))
    body = []
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("sglang."):
            for name in node.names:
                if name.name not in bindings:
                    raise RuntimeError(f"unsupported BF16 kernel dependency: {node.module}:{name.name}")
                if name.asname:
                    bindings[name.asname] = bindings[name.name]
        else:
            body.append(node)
    module = types.ModuleType("qvac_grid_bf16_gemm")
    module.__file__ = str(path)
    module.__dict__.update(bindings)
    sys.modules[module.__name__] = module
    exec(compile(ast.Module(body=body, type_ignores=[]), str(path), "exec"), module.__dict__)
    # The default dispatcher tries the tuned Split-K table before
    # TGV/cuBLAS. Extract that data and selector unchanged, never duplicate
    # shape allowlists in native code or select by a model/device name.
    selector = bf16_splitk_selector(sglang_source("python/sglang/srt/layers/quantization/unquant.py"))
    _BF16_MODULES[key] = module, selector
    return module, selector


def bf16_gemm_selection(module, selector, m: int, n: int, k: int, bias: bool) -> tuple:
    """The per-call BF16 GEMM dispatch for one (M, N, K, bias).

    Returns (identity, tactic): identity names the compiled kernel exactly as
    the builders' caches key it (M stays a runtime argument), or None when the
    dispatch selects ATen; tactic is the builder's tactic object."""
    splitk = selector["use_bf16_splitk_gemm"](m, n, k)
    if splitk:
        from flashinfer.gemm.kernels import dense_bf16_gemm_direct as direct
        from flashinfer.gemm.kernels import dense_bf16_gemm_sm100_splitk as split
        from flashinfer.gemm.kernels import dense_bf16_gemm_warp_splitk as warp
        warp_tactic = selector["_BF16_WARP_SPLITK_TUNED_TACTICS"].get((m, n, k))
        if warp_tactic is not None:
            tactic = warp.WarpSplitKTactic(*warp_tactic)
            warp.validate_tactic(tactic, m, n, k)
            return dict(backend="warp_splitk", N=n, K=k, bias=bias, tactic=repr(tactic)), tactic
        if not bias and direct.prefer_direct_bf16_gemm_sm100(m, n, k):
            tactic = direct.default_tactic(m, n, k)
            return dict(backend="direct", N=n, K=k, tactic=repr(tactic)), tactic
        tactic = split.SplitKTactic(*selector["_BF16_SPLITK_TUNED_TACTICS"][(m, n, k)])
        # FlashInfer's _arch/_smem_capacity_bytes from the module's device
        # SM, so a resolver without a CUDA context validates the same way.
        import cutlass.utils as cutlass_utils
        arch = "sm_107" if module.get_device_sm() == 107 else "sm_100"
        split.validate_tactic(tactic, m, n, k,
                              smem_capacity=cutlass_utils.get_smem_capacity_in_bytes(arch))
        return dict(backend="splitk", bias=bias, tactic=repr(tactic)), tactic
    if module.use_cutedsl_bf16_gemm(m, n, k):
        tactic = module._resolve_tactic(module._pick_tactic(m, n, k))
        return dict(backend="tgv", bias=bias, tactic=list(tactic)), tactic
    return None, None


def resolve_sglang_bf16_gemm(entry: dict, device: dict) -> tuple:
    module, selector = bf16_gemm_module(device)
    p = entry["parameters"]
    identity, _ = bf16_gemm_selection(module, selector, int(p["M"]), int(p["N"]), int(p["K"]),
                                      bool(p["bias"]))
    backend = identity["backend"] if identity else "torch"
    return {"selected": identity is not None, "backend": backend}, identity


def recipe_sglang_bf16_gemm(entry: dict, output: Path, cuda_home: Path) -> dict:
    """Use the complete shape heuristic and tactic selection unchanged."""
    import torch
    module, selector = bf16_gemm_module(None)
    p = entry["parameters"]
    m, n, k = (int(p[name]) for name in ("M", "N", "K"))
    identity, tactic = bf16_gemm_selection(module, selector, m, n, k, bool(p["bias"]))
    if identity is None:
        # The sidecar resolves ATen shapes without building a module.
        raise ValueError(f"upstream selects ATen for BF16 GEMM {(m, n, k)}; nothing to compile")
    backend = identity["backend"]
    with tempfile.TemporaryDirectory(dir=output.parent) as scratch:
        obj = Path(scratch) / "bf16.o"
        if backend == "warp_splitk":
            from flashinfer.gemm.kernels import dense_bf16_gemm_warp_splitk as warp
            compiled = compile_with_tvm_ffi_stream(warp._compile, torch.cuda.current_device(),
                torch.bfloat16, n, k, tactic, True, bool(p["bias"]))
        elif backend == "direct":
            from flashinfer.gemm.kernels import dense_bf16_gemm_direct as direct
            compiled = compile_with_tvm_ffi_stream(direct._get_compiled_direct_kernel,
                torch.cuda.current_device(), torch.bfloat16, n, k, tactic, True)
        elif backend == "splitk":
            from flashinfer.gemm.kernels import dense_bf16_gemm_sm100_splitk as split
            compiled = compile_with_tvm_ffi_stream(split._get_compiled_splitk_kernel,
                torch.cuda.current_device(), torch.bfloat16, tactic, True,
                bool(p["bias"]), (2, 1, 1))
        else:
            cta_m, cta_n, stages, two_cta = tactic
            # _to_cute_swap for K-major x/weight and row-major output.
            compiled = compile_with_tvm_ffi_stream(module._get_compiled_cute_ext_kernel,
                dtype=torch.bfloat16, c_dtype=torch.bfloat16,
                cta_m=cta_m, cta_n=cta_n, cta_k=module._TGV_CUTE_EXT_CTA_K,
                num_ab_stage=stages, use_2cta=two_cta, use_pdl=True,
                has_bias=bool(p["bias"]), a_leading=2, b_leading=1, c_leading=1)
        compiled.export_to_c(str(obj), function_name="bf16_gemm", enable_pic=True)
        _link_cute_modules([obj], output)
    return {"selected": True, "backend": backend}


def recipe_flashinfer_nvfp4_quantize(entry: dict, output: Path, cuda_home: Path) -> dict:
    """SM10x standard W4A4 quantizer; M remains a runtime argument."""
    from flashinfer.quantization.kernels import nvfp4_quantize as quant
    p = entry["parameters"]
    layout = {"128x4": quant.SF_LAYOUT_128x4, "linear": quant.SF_LAYOUT_LINEAR}[
        p.get("sf_layout", "128x4")]
    import torch
    if torch.cuda.get_device_capability() not in ((10, 0), (10, 3)):
        raise ValueError("NVFP4 vector quantizer requires SM100/SM103; other dispatch is unported")
    # The sidecar owns the persistent cache. FlashInfer's disk-cache hit is
    # a loaded callable without export_to_c, so use its original compiler
    # closure here, just as its own cold-cache path does.
    original = quant.build_and_load_cute_dsl_kernel
    quant.build_and_load_cute_dsl_kernel = lambda module, name, compile_fn, **kw: compile_fn()
    try:
        compiled, rows = quant._get_compiled_kernel_nvfp4(
            "bfloat16", p["K"], layout,
            enable_pdl=True, disable_fp4_quant_fast_math=False,
            nvfp4_4over6_config=None, global_scale_is_tensor=True)
    finally:
        quant.build_and_load_cute_dsl_kernel = original
    with tempfile.TemporaryDirectory(dir=output.parent) as scratch:
        obj = Path(scratch) / "quantize.o"
        compiled.export_to_c(str(obj), function_name="nvfp4_quantize", enable_pic=True)
        _link_cute_modules([obj], output)
    return {"block_unit": rows, "blocks_per_sm": quant._BLOCKS_PER_SM}


class _MmFp4Selected(Exception):
    """Stops FlashInfer's runner at its compile call during resolution."""


def mm_fp4_compile_call(entry: dict, device: dict | None) -> tuple:
    """Run FlashInfer's CuTe DSL FP4 runner for one call up to its compile.

    Returns (cache_key, compile kwargs, compiled or None): FlashInfer keys its
    module cache by cache_key alone (M, N, K stay runtime arguments), so the
    sidecar keys the compiled library the same way. `device` None compiles
    on the CUDA device; a resolver passes the requesting device's {"sm",
    "multiprocessors"} and the call runs on meta tensors, without CUDA."""
    import torch
    from flashinfer.gemm import gemm_base as gemm
    p = entry["parameters"]
    if device is None:
        major, minor = torch.cuda.get_device_capability()
        where = "cuda"
    else:
        major, minor = divmod(int(device["sm"]), 10)
        where = "meta"
    if (major, minor) not in ((10, 0), (10, 3)):
        raise ValueError("NVFP4 CuTe runner currently requires SM100/SM103")
    m, n, k = p["M"], p["N"], p["K"]
    byte = dict(device=where, dtype=torch.uint8)
    a, b = torch.empty((m, k // 2), **byte), torch.empty((n, k // 2), **byte)
    a_sf = torch.empty(((m + 127) // 128 * 128, (k // 16 + 3) // 4 * 4), **byte)
    b_sf = torch.empty(((n + 127) // 128 * 128, a_sf.shape[1]), **byte)
    alpha = torch.empty((1,), device=where, dtype=torch.float32)
    out = torch.empty((m, n), device=where, dtype=torch.bfloat16)
    captured = []
    original = gemm._compile_block_scaled_gemm
    patched = {"_compile_block_scaled_gemm": None}

    def capture(cache, cache_key, make_kernel, **kwargs):
        if device is not None:
            raise _MmFp4Selected(cache_key, kwargs)
        compiled, rest = original(cache, cache_key, make_kernel,
                                  **dict(kwargs, cache_module_name=None))
        captured.append((cache_key, kwargs, compiled))
        # Selection and compilation are FlashInfer's; no warmup arithmetic is
        # needed to export the function. The serving caller supplies tensors.
        return (lambda *args: None), rest

    gemm._compile_block_scaled_gemm = capture
    if device is not None:
        # Meta tensors carry no device: answer FlashInfer's device queries
        # from the requesting device's description.
        patched.update(get_device_sm_count=gemm.get_device_sm_count,
                       get_device_index=gemm.get_device_index)
        gemm.get_device_sm_count = lambda dev: int(device["multiprocessors"])
        gemm.get_device_index = lambda dev: 0
    try:
        runner = gemm._cute_dsl_gemm_fp4_runner(major, minor, True, torch.bfloat16, True)
        # JSON stores the runner's nested tactic tuples as lists. Restore the
        # tuple ABI before the runner validates it and keys its module cache.
        def tuple_tactic(value):
            return tuple(map(tuple_tactic, value)) if isinstance(value, list) else value

        runner.forward([a, b.T, a_sf, b_sf.T, alpha, None, out, None, None, None],
                       tactic=tuple_tactic(p.get("tactic", -1)))
    except _MmFp4Selected as selected:
        return selected.args[0], selected.args[1], None
    finally:
        for name, value in patched.items():
            setattr(gemm, name, original if value is None else value)
    if len(captured) != 1:
        raise RuntimeError(f"expected one NVFP4 GEMM compilation, got {len(captured)}")
    return captured[0]


def resolve_flashinfer_mm_fp4(entry: dict, device: dict) -> tuple:
    cache_key, kwargs, _ = mm_fp4_compile_call(entry, device)
    return ({"swap_ab": kwargs["swap_ab"], "sf_vec_size": 16},
            {"cache_key": repr(cache_key)})


def recipe_flashinfer_mm_fp4(entry: dict, output: Path, cuda_home: Path) -> dict:
    """Compile FlashInfer's replayed winner, or its default tactic on a miss."""
    _, launch, compiled = mm_fp4_compile_call(entry, None)
    with tempfile.TemporaryDirectory(dir=output.parent) as scratch:
        obj = Path(scratch) / "gemm.o"
        compiled.export_to_c(str(obj), function_name="mm_fp4", enable_pic=True)
        _link_cute_modules([obj], output)
    return {"swap_ab": launch["swap_ab"], "sf_vec_size": 16}


def recipe_flashinfer_mxfp8_quantize(entry: dict, output: Path, cuda_home: Path) -> dict:
    """Compile mxfp8_quantize(backend="cute-dsl") for BF16 [M, K].

    SM100/SM103 specialize K, scale layout, and threads per scale block.
    Two threads per scale block apply when M * K / 32 reaches MXFP8_2T_SF_THRESHOLD;
    M remains a runtime argument. PDL is enabled on SM10x. SM107 uses
    separate tile and small-block paths.
    """
    import torch
    from flashinfer.quantization import quantization_cute_dsl_utils as utils
    from flashinfer.quantization.kernels import mxfp8_quantize as quant
    if torch.cuda.get_device_capability() not in ((10, 0), (10, 3)):
        raise ValueError("MXFP8 CuTe DSL quantizer requires SM100/SM103; SM107 dispatch is unported")
    p = entry["parameters"]
    k, use_2t = int(p["K"]), bool(p["use_2t"])
    if k <= 0 or k % utils.SF_VEC_SIZE:
        raise ValueError(f"MXFP8 quantization needs K divisible by {utils.SF_VEC_SIZE}, got {k}")
    layout = p.get("sf_layout", "128x4")
    if layout == "linear":
        compiled, unit = quant._get_compiled_kernel_mxfp8_linear("bf16", k, True, use_2t)
    elif layout == "128x4":
        compiled, unit = quant._get_compiled_kernel_mxfp8_swizzled(
            "bf16", k, True, use_2t, quant.SF_LAYOUT_128x4, False)
    else:
        raise ValueError(f"MXFP8 scale layout {layout} is not ported")
    with tempfile.TemporaryDirectory(dir=output.parent) as scratch:
        obj = Path(scratch) / "quantize.o"
        compiled.export_to_c(str(obj), function_name="mxfp8_quantize", enable_pic=True)
        _link_cute_modules([obj], output)
    return {"block_unit": unit, "blocks_per_sm": quant._BLOCKS_PER_SM,
            "two_threads_threshold": utils.MXFP8_2T_SF_THRESHOLD}


class _MmMxfp8Selected(Exception):
    """Stops FlashInfer's MXFP8 runner at its compile call during resolution."""


def mm_mxfp8_compile_call(entry: dict, device: dict | None) -> tuple:
    """Run FlashInfer's CuteDSLMxfp8GemmRunner through compilation.

    Pass transposed weights and 128x4 swizzled scales to mm_mxfp8, as the
    MXFP8 block-scaled linear does. The module cache uses
    cache_key; M, N, and K remain runtime arguments. The runner uses M to
    resolve fallback and stale tactics, so the request includes M. Without
    `device`, compile on CUDA. The resolver passes the device's SM and SM
    count and uses meta tensors.
    """
    import torch
    from flashinfer.gemm import gemm_base as gemm
    p = entry["parameters"]
    if device is None:
        major, minor = torch.cuda.get_device_capability()
        where = "cuda"
    else:
        major, minor = divmod(int(device["sm"]), 10)
        where = "meta"
    if (major, minor) not in ((10, 0), (10, 3)):
        # SM107 uses Sm107BlockScaledPersistentDenseGemmKernel.
        raise ValueError("MXFP8 CuTe runner currently requires SM100/SM103")
    m, n, k = int(p["M"]), int(p["N"]), int(p["K"])
    fp8 = dict(device=where, dtype=torch.float8_e4m3fn)
    byte = dict(device=where, dtype=torch.uint8)
    sf_cols = (k // 32 + 3) // 4 * 4
    a, weight = torch.empty((m, k), **fp8), torch.empty((n, k), **fp8)
    a_sf = torch.empty(((m + 127) // 128 * 128 * sf_cols,), **byte)
    b_sf = torch.empty(((n + 127) // 128 * 128 * sf_cols,), **byte)
    out = torch.empty((m, n), device=where, dtype=torch.bfloat16)
    captured = []
    original = gemm._compile_block_scaled_gemm

    def capture(cache, cache_key, make_kernel, **kwargs):
        if device is not None:
            raise _MmMxfp8Selected(cache_key, kwargs)
        compiled, rest = original(cache, cache_key, make_kernel,
                                  **dict(kwargs, cache_module_name=None))
        captured.append((cache_key, kwargs, compiled))
        # Select and compile only; serving supplies tensors at launch.
        return (lambda *args: None), rest

    gemm._compile_block_scaled_gemm = capture
    try:
        runner = gemm._cute_dsl_gemm_mxfp8_runner(major, minor, True, torch.bfloat16)

        def tuple_tactic(value):
            return tuple(map(tuple_tactic, value)) if isinstance(value, list) else value

        tactic = tuple_tactic(p.get("tactic", -1))
        runner.forward([a, weight.t(), a_sf, b_sf, torch.bfloat16, out, None],
                       tactic=tactic)
    except _MmMxfp8Selected as selected:
        return selected.args[0], selected.args[1], None
    finally:
        gemm._compile_block_scaled_gemm = original
    if len(captured) != 1:
        raise RuntimeError(f"expected one MXFP8 GEMM compilation, got {len(captured)}")
    return captured[0]


def mm_mxfp8_warp_splitk(entry: dict) -> tuple:
    """CuteDSLMxfp8WarpSplitKRunner: one module per (N, K, tactic); M is a runtime argument."""
    from flashinfer.gemm.kernels import dense_mxfp8_gemm_warp_splitk as warp
    p = entry["parameters"]
    m, n, k = int(p["M"]), int(p["N"]), int(p["K"])
    tactic = warp.MxFp8WarpSplitKTactic(*p["tactic"])
    warp.validate_tactic(tactic, m, n, k)
    return dict(backend="warp_splitk", N=n, K=k, tactic=repr(tactic)), tactic


_MXFP8_WARP_METADATA = {"swap_ab": False, "sf_vec_size": 32, "warp_splitk": True}


def resolve_flashinfer_mm_mxfp8(entry: dict, device: dict) -> tuple:
    if entry["parameters"].get("runner") == "warp_splitk":
        return dict(_MXFP8_WARP_METADATA), mm_mxfp8_warp_splitk(entry)[0]
    cache_key, kwargs, _ = mm_mxfp8_compile_call(entry, device)
    return ({"swap_ab": kwargs["swap_ab"], "sf_vec_size": 32},
            {"cache_key": repr(cache_key)})


def recipe_flashinfer_mm_mxfp8(entry: dict, output: Path, cuda_home: Path) -> dict:
    """Compile the package's tuned tactic or the runner's fallback."""
    if entry["parameters"].get("runner") == "warp_splitk":
        import torch
        from flashinfer.gemm.kernels import dense_mxfp8_gemm_warp_splitk as warp
        identity, tactic = mm_mxfp8_warp_splitk(entry)
        compiled = compile_with_tvm_ffi_stream(warp._compile.__wrapped__, torch.cuda.current_device(),
            torch.bfloat16, identity["N"], identity["K"], tactic, True)
        with tempfile.TemporaryDirectory(dir=output.parent) as scratch:
            obj = Path(scratch) / "gemm.o"
            compiled.export_to_c(str(obj), function_name="mm_mxfp8", enable_pic=True)
            _link_cute_modules([obj], output)
        return dict(_MXFP8_WARP_METADATA)
    _, launch, compiled = mm_mxfp8_compile_call(entry, None)
    with tempfile.TemporaryDirectory(dir=output.parent) as scratch:
        obj = Path(scratch) / "gemm.o"
        compiled.export_to_c(str(obj), function_name="mm_mxfp8", enable_pic=True)
        _link_cute_modules([obj], output)
    return {"swap_ab": launch["swap_ab"], "sf_vec_size": 32}


def recipe_flashinfer_kda_prefill(entry: dict, output: Path, cuda_home: Path) -> dict:
    """Export FlashInfer's shape-generic host entry, including both SM10x routes."""
    import torch
    from flashinfer import kda_prefill_cute
    from flashinfer.kda_kernels import kda_chunked_bt16 as kernel
    if torch.cuda.get_device_capability() not in ((10, 0), (10, 3)):
        raise ValueError("FlashInfer KDA prefill requires SM100/SM103")
    p = entry["parameters"]
    captured = []
    original = kernel._make_call

    def capture(unified, spec):
        captured.append(unified)
        return original(unified, spec)

    kernel._make_call = capture
    try:
        kda_prefill_cute._get_compiled_cute_dsl_kda(
            lower_bound=float(p["lower_bound"]), state_dtype=torch.float32,
            has_state_in=True, has_state_out=True,
            has_state_ckpt=bool(p["checkpoints"]), has_state_indices=True,
            has_checkpoint_state_indices=bool(p["checkpoints"]))
    finally:
        kernel._make_call = original
    if len(captured) != 1:
        raise RuntimeError(f"expected one KDA unified host entry, got {len(captured)}")
    with tempfile.TemporaryDirectory(dir=output.parent) as scratch:
        obj = Path(scratch) / "kda.o"
        captured[0].export_to_c(str(obj), function_name="kda_prefill", enable_pic=True)
        _link_cute_modules([obj], output)
    return dict(tile=kernel.BT, dim=kernel.DK, qk_elements=kernel.QK_REC_ELEMS,
                diag_elements=kernel.DIAG_REC_ELEMS, chunks_per_cta=kernel.K1_CPC)


_KDA_MTP_MODULE: list = []


def kda_mtp_verify_module():
    """kda_decode_mtp.py with its two sglang.* imports bound.

    The in-process compile cache (get_jit_cache) is replaced: the sidecar
    owns the persistent cache, and current_arch() reads the compile device.
    Kernel, launch geometry and the block width heuristic stay unchanged."""
    import ast
    import types
    import torch
    if _KDA_MTP_MODULE:
        return _KDA_MTP_MODULE[0]
    path = sglang_source("python/sglang/kernels/ops/attention/kda_decode_mtp.py")

    # sglang.kernels.arch.current_arch(): _block_threads reads num_sms and
    # the call wrapper's cache key .cuda.capability, both from
    # torch.cuda.get_device_properties() of the current device.
    def current_arch():
        props = torch.cuda.get_device_properties(torch.cuda.current_device())
        arch = types.SimpleNamespace(num_sms=props.multi_processor_count,
                                     capability=(props.major, props.minor))
        arch.cuda = arch
        return arch
    bindings = dict(get_jit_cache=lambda *args, **kwargs: {}, current_arch=current_arch)
    tree = ast.parse(path.read_text(), filename=str(path))
    body = []
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("sglang."):
            for name in node.names:
                if name.name not in bindings:
                    raise RuntimeError(f"unsupported KDA MTP kernel dependency: {node.module}:{name.name}")
        else:
            body.append(node)
    module = types.ModuleType("qvac_grid_kda_decode_mtp")
    module.__file__ = str(path)
    module.__dict__.update(bindings)
    sys.modules[module.__name__] = module
    exec(compile(ast.Module(body=body, type_ignores=[]), str(path), "exec"), module.__dict__)
    _KDA_MTP_MODULE.append(module)
    return module


def recipe_sglang_kda_mtp_verify(entry: dict, output: Path, cuda_home: Path) -> dict:
    """fused_kda_decode_mtp_dspark's cute.compile for one call: every tensor
    static (dynamic=False, 16-byte aligned), the ReplaySSM
    ring (with rows of its own) on when the entry sets cache_ring, the fused
    output norm on when it carries onorm_eps, H/N/NUM_SPEC/scale/lower_bound as the native caller derived
    them, and the block width from the module's _block_threads on this device.
    Exported with the TVM-FFI ABI on the caller's environment stream."""
    import cutlass
    import torch
    from cutlass import cute
    if torch.cuda.get_device_capability()[0] != 10:
        raise ValueError("KDA nv_cutedsl verify requires an SM10x device (upstream contract)")
    module = kda_mtp_verify_module()
    p = entry["parameters"]
    dtypes = dict(bfloat16=cutlass.BFloat16, float32=cutlass.Float32,
                  int32=cutlass.Int32, int64=cutlass.Int64)
    tensors = [cute.runtime.make_fake_tensor(dtypes[t["dtype"]], tuple(t["shape"]),
                                             tuple(t["stride"]), assumed_align=16)
               for t in p["tensors"]]
    if len(tensors) != 29:
        raise ValueError(f"KDA nv_cutedsl verify takes 29 tensors, got {len(tensors)}")
    H, N, num_spec = int(p["H"]), int(p["N"]), int(p["num_spec"])
    block_threads = module._block_threads(H=H, N=N)
    compiled = cute.compile(
        module._run_kda_decode_mtp_dspark, *tensors,
        scale=float(p["scale"]), H=H, N=N, NUM_SPEC=num_spec,
        BLOCK_THREADS=block_threads, lower_bound=float(p["lower_bound"]),
        CACHE_RING=bool(p.get("cache_ring")), SEPARATE_RING_INDEX=bool(p.get("cache_ring")),
        APPLY_ONORM="onorm_eps" in p, onorm_eps=float(p.get("onorm_eps", 0.0)),
        stream=cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi")
    with tempfile.TemporaryDirectory(dir=output.parent) as scratch:
        obj = Path(scratch) / "kda_mtp.o"
        compiled.export_to_c(str(obj), function_name="kda_mtp_verify", enable_pic=True)
        _link_cute_modules([obj], output)
    return {"block_threads": block_threads}


# Recipes whose kernel M stays a runtime argument: the sidecar resolves each
# call (resolve-server) to the identity the kernel package's module cache
# keys the compiled kernel by, and builds one library per identity, not per M.
RESOLVERS = {
    "sglang_bf16_gemm": resolve_sglang_bf16_gemm,
    "flashinfer_mm_fp4": resolve_flashinfer_mm_fp4,
    "flashinfer_mm_mxfp8": resolve_flashinfer_mm_mxfp8,
}


RECIPES = {
    "sglang_bf16_gemm": recipe_sglang_bf16_gemm,
    "sglang_kda_mtp_verify": recipe_sglang_kda_mtp_verify,
    "flashinfer_kda_prefill": recipe_flashinfer_kda_prefill,
    "flashinfer_nvfp4_quantize": recipe_flashinfer_nvfp4_quantize,
    "flashinfer_mm_fp4": recipe_flashinfer_mm_fp4,
    "flashinfer_mxfp8_quantize": recipe_flashinfer_mxfp8_quantize,
    "flashinfer_mm_mxfp8": recipe_flashinfer_mm_mxfp8,
    "sglang_fa4_varlen": recipe_sglang_fa4_varlen,
    "flashinfer_gdn_decode": recipe_flashinfer_gdn_decode,
    "flashinfer_rmsnorm": recipe_flashinfer_rmsnorm,
    "flashinfer_norm": recipe_flashinfer_norm,
    "flashinfer_layernorm": recipe_flashinfer_layernorm,
    "fa4_varlen_decode": recipe_fa4_varlen_decode,
    "flashinfer_gdn_mtp": recipe_flashinfer_gdn_mtp,
    "flashinfer_gdn_cp": recipe_flashinfer_gdn_cp,
    "flashinfer_gdn_prefill": recipe_flashinfer_gdn_prefill,
    "kda_qwen3x_nvfp4_gemm": recipe_kda_qwen3x_nvfp4_gemm,
}


def pinned_dependencies(recipe: str) -> dict:
    """The release versions the spec fixes for a recipe's entries."""
    pins = [e["dependencies"] for e in json.loads(SPEC.read_text())["kernels"]
            if e["recipe"] == recipe]
    if not pins or any(p != pins[0] for p in pins):
        raise SystemExit(f"kernels/specs/cute_dsl_kernels.json pins no single dependency "
                         f"set for recipe {recipe}")
    return pins[0]


def compile_one(args) -> int:
    """Runtime compile (tools/aot/triton_compile_sidecar.py): build one module
    for the parameters the server derived from the model and the device, with
    the spec's releases, and print its exports as JSON. It runs in its own
    process, so a recipe's CUDA context ends with it."""
    entry = json.loads(args.entry)
    if entry["recipe"] not in RECIPES:
        raise SystemExit(f"unknown CuTe DSL recipe {entry['recipe']}")
    entry.setdefault("id", entry["parameters"].get("function_name", entry["recipe"]))
    recipe_spec = next(e for e in json.loads(SPEC.read_text())["kernels"]
                       if e["recipe"] == entry["recipe"])
    if "source" in recipe_spec:
        entry.setdefault("source", recipe_spec["source"])
    require_versions(pinned_dependencies(entry["recipe"]))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    # NVIDIA's runtime, kept per spec build: a version change never reuses an
    # older copy, and a damaged copy is replaced.
    spec_runtime = next(e for e in json.loads(SPEC.read_text())["kernels"]
                        if e["recipe"] == "cute_dsl_runtime")
    pinned = pinned_runtime_sha256(spec_runtime)
    runtime = output.parent / f"runtime-{pinned[:16]}" / "libcute_dsl_runtime.so"
    if not runtime.is_file() or hashlib.sha256(runtime.read_bytes()).hexdigest() != pinned:
        recipe_cute_dsl_runtime(spec_runtime, runtime, Path(args.cuda_home))
    with tempfile.TemporaryDirectory(dir=output.parent) as scratch:
        # Build next to the output, then rename, so a concurrent server never
        # loads a partial library.
        partial = Path(scratch) / output.name
        shutil.copyfile(runtime, Path(scratch) / runtime.name)
        metadata = RECIPES[entry["recipe"]](entry, partial, Path(args.cuda_home))
        symbols = sorted(s for s in exported(partial) if s.startswith("__tvm_ffi_"))
        partial.replace(output)
    print(json.dumps({"library": str(output), "symbols": symbols,
                      "cute_dsl_runtime": str(runtime), "metadata": metadata}), flush=True)
    return 0


def resolve_server() -> int:
    """Long-lived resolver for the sidecar: one JSON line per call,
    {"entry": ..., "device": {"sm", "multiprocessors"}}, answered with
    {"ok", "metadata", "identity"} (identity null: the call runs no module).
    It runs the selection only, without CUDA, so a new M costs a host-side
    selection, as the per-call dispatch does."""
    import torch
    # The selectors read the current device index; the device itself is
    # described by the request.
    torch.cuda.current_device = lambda: 0
    print(json.dumps({"ready": True}), flush=True)
    for line in sys.stdin:
        if not line.strip():
            continue
        request = json.loads(line)
        try:
            entry = request["entry"]
            require_versions(pinned_dependencies(entry["recipe"]))
            metadata, identity = RESOLVERS[entry["recipe"]](entry, request["device"])
            reply = {"ok": True, "metadata": metadata, "identity": identity}
        except BaseException as error:  # report, keep serving
            reply = {"ok": False, "error": f"{type(error).__name__}: {error}"}
        print(json.dumps(reply), flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command")
    one = sub.add_parser("compile-one", help="build one module at run time (JSON entry)")
    one.add_argument("--entry", required=True,
                     help='{"recipe": ..., "parameters": {...}[, "source": ...]}')
    one.add_argument("--output", required=True)
    one.add_argument("--cuda-home",
                     default=os.environ.get("QVAC_GRID_CUDA_ROOT", "/usr/local/cuda"))
    sub.add_parser("resolve-server",
                   help="resolve JSON-line requests {entry, device} to compile identities")
    args = parser.parse_args()
    if args.command == "resolve-server":
        return resolve_server()
    if args.command != "compile-one":
        parser.error("commands: compile-one, resolve-server")
    return compile_one(args)


if __name__ == "__main__":
    sys.exit(main())
