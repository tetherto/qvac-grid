"""SGLang's prefix writes: rejected rows, slot reuse and captured commits."""
from __future__ import annotations
import ast
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from typing import Optional


def main():
    source = os.environ.get("QVAC_GRID_TEST_UPSTREAM_SOURCE")
    venv = os.environ.get("QVAC_GRID_TEST_UPSTREAM_VENV")
    python = str(Path(venv, "bin/python")) if venv else None
    manifest = os.environ.get("QVAC_GRID_TEST_DFLASH_MANIFEST")
    if not all((source, python, manifest, os.environ.get("TMPDIR"))) or not all(
            Path(p).exists() for p in (source, python, manifest)):
        print("QVAC_GRID_TEST_SKIPPED: upstream source/venv/package/workspace TMPDIR required")
        return 77
    if Path(sys.prefix).resolve() != Path(venv).resolve():
        return subprocess.run([python, __file__, *sys.argv[1:]]).returncode
    import torch
    import triton
    from safetensors.torch import save_file
    if not torch.cuda.is_available():
        print("QVAC_GRID_TEST_SKIPPED: CUDA required")
        return 77
    path = Path(source) / "python/sglang/srt/mem_cache/memory_pool.py"
    kernel = Path(source) / "python/sglang/kernels/ops/kvcache/cache_move.py"
    if not path.is_file() or not kernel.is_file():
        print("QVAC_GRID_TEST_SKIPPED: T memory pool/kernel source required")
        return 77
    assert hashlib.sha256(path.read_bytes()).hexdigest() == "0c4461ec6ff14a02fa7b54da5e3c93fbd3b1b08f27ba2c26ac9e34c2f6c3a66a"
    assert hashlib.sha256(kernel.read_bytes()).hexdigest() == "8a345a31a71e12c0a8fe478e4d6f6b1a41ff191cc3cee25e7854c74eed8a1c25"
    quant = Path(source) / "python/sglang/kernels/ops/quantization/fp8_kernel.py"
    assert hashlib.sha256(quant.read_bytes()).hexdigest() == "bfe3c6545042967cb3b8638f8c75cc7303763c422c3bf40bb576f61dab5b1fa0"
    ordinary_kernel = Path(source) / "python/sglang/kernels/ops/kvcache/kvcache.py"
    assert hashlib.sha256(ordinary_kernel.read_bytes()).hexdigest() == "fe75ca2abad09ee4911f1049f1c054d93f0470578f2a3e234452d19980e0ad81"
    sys.path.insert(0, str(Path(source) / "python"))
    from sglang.kernels.ops.kvcache.cache_move import (
        set_kv_buffer_prefix_valid_tiled, set_kv_buffer_prefix_valid_tiled_fp8)
    from sglang.kernels.ops.quantization.fp8_kernel import saturate_to_fp8_range
    from sglang.kernels.ops.kvcache.kvcache import can_use_store_cache, store_cache
    # Execute the unchanged reference helper without importing the entire
    # serving pool.
    tree = ast.parse(path.read_text())
    body = [n for n in tree.body if isinstance(n, ast.FunctionDef)
            and n.name in ("_set_kv_buffer_prefix_valid_impl", "_set_kv_buffer_prefix_valid_impl_fp8",
                           "_resolve_fused_scale", "_set_mha_kv_buffer_prefix_valid")]
    scope = dict(torch=torch, triton=triton,
                 Optional=Optional, RadixAttention=object, _is_cuda=True, _is_hip=False,
                 fp8_dtype=torch.float8_e4m3fn, saturate_to_fp8_range=saturate_to_fp8_range,
                 set_kv_buffer_prefix_valid_tiled=set_kv_buffer_prefix_valid_tiled,
                 set_kv_buffer_prefix_valid_tiled_fp8=set_kv_buffer_prefix_valid_tiled_fp8)
    exec(compile(ast.Module(body=body, type_ignores=[]), str(path), "exec"), scope)
    ordinary = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "MHATokenToKVPool")
    methods = [n for n in ordinary.body if isinstance(n, ast.FunctionDef) and n.name in {"set_kv_buffer", "_store_kv_layer"}]
    functions = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in {"_set_kv_buffer_impl", "unwrap_write_loc", "_check_dense_loc"}]
    scope.update(can_use_store_cache=can_use_store_cache, store_cache=store_cache,
        _is_xpu=False, _is_cpu=False, _cpu_has_amx_support=False,
        KVWriteLoc=type("KVWriteLoc", (), {}), maybe_detect_oob=lambda *a: None)
    exec(compile(ast.Module(body=functions+methods, type_ignores=[]), str(path), "exec"), scope)
    write = scope["_set_kv_buffer_prefix_valid_impl"]
    torch.manual_seed(999)
    torch.set_grad_enabled(False)
    count = 0
    with tempfile.TemporaryDirectory(prefix="kv-prefix-") as directory:
        directory = Path(directory)
        # Byte widths straddle both launch-policy boundaries and tile tails;
        # 4x256 is the published GQA draft's TP1 KV geometry.
        for dtype in (torch.bfloat16, torch.float16, torch.float32, torch.uint8):
            for heads, dim in ((1, 37), (4, 256), (2, 1025), (4, 1024)):
                for bs, block in ((1, 8), (8, 8), (3, 1), (0, 8), (2, 0)):
                    values = dict(metadata=torch.tensor([heads, dim]))
                    capacity = 129
                    k_cache = torch.full((capacity, heads, dim), 7, device="cuda", dtype=dtype)
                    v_cache = torch.full_like(k_cache, 11)
                    rows = bs * block
                    for version in range(2):
                        # Distinct values and prefix lengths on replay; poison
                        # all uncommitted ids so an accidental write fails loudly.
                        k = torch.randint(0, 100, (rows, heads, dim), device="cuda").to(dtype)
                        v = torch.randint(0, 100, (rows, heads, dim), device="cuda").to(dtype)
                        loc = torch.randperm(capacity - 1, device="cuda")[:rows].reshape(bs, block) + 1
                        commit = (torch.arange(bs, device="cuda") + version * 3) % (block + 1)
                        if bs: commit[-1] = block if version else 0
                        live = torch.arange(block, device="cuda")[None, :] < commit[:, None]
                        loc = torch.where(live, loc, -1000000)
                        # Noncontiguous inputs and strided metadata exercise
                        # the reference contiguous conversion before byte
                        # addressing.
                        strided = lambda x: torch.stack((x, x), -1)[..., 0]
                        k, v, loc, commit = map(strided, (k, v, loc, commit))
                        write(k, v, k_cache, v_cache, loc, commit, heads * dim, dtype)
                        values.update({f"v{version}.{name}": x.detach().cpu().contiguous().clone()
                            for name, x in dict(k=k, v=v, loc=loc, commit=commit,
                                                expected_k=k_cache, expected_v=v_cache).items()})
                    save_file(values, str(directory / f"{count}.safetensors"))
                    count += 1
        # Execute the reference's full MHA conversion boundary, including
        # scale identity, saturating casts and input mutations. The caller owns
        # all scales.
        for dtype in (torch.bfloat16, torch.float16, torch.float32):
            for cache_dtype in (torch.float8_e4m3fn, torch.bfloat16):
                shapes = ((1, 37), (4, 256), (2, 1025), (4, 1024)) if cache_dtype == torch.float8_e4m3fn else ((4, 256),)
                for heads, dim in shapes:
                    for mode in range(6):
                        bs, block, capacity = 3, 8, 129
                        scales = torch.tensor([1.37, 0.73])
                        layer = SimpleNamespace(layer_id=17,
                            k_scale=scales[0].clone().cuda(), v_scale=scales[1].clone().cuda(),
                            k_scale_float=scales[0].item(), v_scale_float=scales[1].item())
                        def scale(which):
                            t = getattr(layer, which + "_scale")
                            return (None, t.item(), t.cpu(), t, t.clone(), t.reshape(1))[mode]
                        ks, vs = scale("k"), scale("v")
                        kc = torch.full((capacity, heads, dim), 7, device="cuda").to(cache_dtype)
                        vc = torch.full((capacity, heads, dim), 11, device="cuda").to(cache_dtype)
                        pool = SimpleNamespace(k_buffer=[kc], v_buffer=[vc], start_layer=0,
                            dtype=cache_dtype, store_dtype=cache_dtype, row_dim=heads * dim,
                            v_row_dim=heads * dim)
                        values = dict(metadata=torch.tensor([heads, dim, mode,
                            0 if cache_dtype == torch.float8_e4m3fn else 1]), scales=scales)
                        for version in range(2):
                            k = (torch.randn(bs * block, heads, dim, device="cuda") * 400).to(dtype)
                            v = (torch.randn_like(k.float()) * 400).to(dtype)
                            # Include saturation, subnormal/tie rounding and NaN.
                            k.flatten()[:8] = torch.tensor([float("nan"), float("inf"), -float("inf"),
                                0., -0., 0.00098, 0.00195, 464.], device="cuda").to(dtype)
                            loc = torch.randperm(capacity - 1, device="cuda")[:bs * block].reshape(bs, block) + 1
                            commit = torch.tensor([8, 0, 3] if not version else [1, 8, 5], device="cuda")
                            loc = torch.where(torch.arange(block, device="cuda")[None] < commit[:, None], loc, -1000000)
                            k, v, loc, commit = map(lambda x: torch.stack((x, x), -1)[..., 0], (k, v, loc, commit))
                            prefix = f"v{version}."
                            values.update({prefix + name: x.cpu().contiguous().clone()
                                for name, x in dict(k=k, v=v, loc=loc, commit=commit).items()})
                            scope["_set_mha_kv_buffer_prefix_valid"](pool, layer, loc, commit, k, v, ks, vs, layer_id_override=0)
                            values.update({prefix + name: x.cpu().contiguous().clone()
                                for name, x in dict(after_k=k, after_v=v,
                                    expected_k=kc.view(torch.uint8) if cache_dtype == torch.float8_e4m3fn else kc,
                                    expected_v=vc.view(torch.uint8) if cache_dtype == torch.float8_e4m3fn else vc).items()})
                        save_file(values, str(directory / f"{count}.safetensors"))
                        count += 1
        # Ordinary MHA writes have a distinct unsaturated conversion path and
        # use the reference store-cache kernel, including its reserved row
        # zero.
        for cache_dtype in (torch.bfloat16, torch.float8_e4m3fn):
            for dim in (128, 256):
                for mode in (0, 1, 3):
                    heads, rows, capacity = 4, 24, 129
                    scales = torch.tensor([1.37, 0.73])
                    layer = SimpleNamespace(layer_id=17, k_scale=scales[0].cuda(), v_scale=scales[1].cuda())
                    ks, vs = (None, None) if mode == 0 else (scales[0].item(), scales[1].item()) if mode == 1 else (layer.k_scale, layer.v_scale)
                    storage_dtype = torch.uint8 if cache_dtype == torch.float8_e4m3fn else cache_dtype
                    kc = torch.full((capacity, heads, dim), 7, device="cuda").to(cache_dtype).view(storage_dtype)
                    vc = torch.full((capacity, heads, dim), 11, device="cuda").to(cache_dtype).view(storage_dtype)
                    pool = SimpleNamespace(k_buffer=[kc], v_buffer=[vc], start_layer=0, dtype=cache_dtype,
                        store_dtype=storage_dtype, row_dim=heads*dim, v_row_dim=heads*dim,
                        is_quantized_kv_cache=False, kv_cache_layout="nhd", use_hnd=False,
                        size=128, page_size=1, device_module=torch.cuda, alt_stream=None,
                        _check_physical_write_loc=lambda *a: None)
                    from types import MethodType
                    pool._store_kv_layer = MethodType(scope["_store_kv_layer"], pool)
                    values = dict(metadata=torch.tensor([heads, dim, mode, 0 if cache_dtype == torch.float8_e4m3fn else 1, 1]), scales=scales)
                    for version in range(2):
                        k = (torch.randn(rows, heads, dim, device="cuda")*400).to(torch.bfloat16)
                        v = (torch.randn_like(k.float())*400).to(torch.bfloat16)
                        loc = torch.randperm(capacity-1, device="cuda")[:rows]+1
                        loc[0] = 0
                        prefix = f"v{version}."
                        values.update({prefix+n: x.cpu().contiguous().clone() for n,x in dict(k=k,v=v,loc=loc.reshape(3,8),commit=torch.full((3,),8,device="cuda")).items()})
                        scope["set_kv_buffer"](pool,layer,loc,k,v,ks,vs,layer_id_override=0)
                        values.update({prefix+n: x.cpu().contiguous().clone() for n,x in dict(after_k=k,after_v=v,expected_k=kc,expected_v=vc).items()})
                    save_file(values,str(directory/f"{count}.safetensors")); count+=1
        result = subprocess.run([sys.argv[1], manifest, str(directory)])
        print(f"{count} T prefix-write fixtures, changed-input replay and slot reuse")
        return result.returncode


if __name__ == "__main__":
    sys.exit(main())
