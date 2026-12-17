"""SGLang's hash-checked stacked context projection/norm/RoPE and workspace lifecycle."""
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace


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
    from safetensors.torch import save_file
    if not torch.cuda.is_available():
        print("QVAC_GRID_TEST_SKIPPED: CUDA required")
        return 77
    path = Path(source) / "python/sglang/kernels/ops/speculative/fused_kv_materialize.py"
    if not path.is_file():
        print("QVAC_GRID_TEST_SKIPPED: fused KV upstream source absent")
        return 77
    assert hashlib.sha256(path.read_bytes()).hexdigest() == "b8dd985b7764d3212e9e3045b2daa5be0c481215346ab28f2513f8201e9cbfeb"
    sys.path.insert(0, str(Path(source) / "python"))
    from sglang.kernels.ops.speculative.fused_kv_materialize import FusedKVMaterializeHelper
    from sglang.srt.layers.rotary_embedding import RotaryEmbedding
    torch.set_grad_enabled(False)
    # Use the CUDA model-loading scope. CPU-built rotary tables differ by
    # rounding even when moved onto the same GPU afterward.
    torch.set_default_device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(999)

    def save(path, values):
        save_file({k: v.detach().cpu().contiguous().clone() for k, v in values.items()}, str(path))

    with tempfile.TemporaryDirectory(prefix="fused-kv-") as directory:
        directory = Path(directory)
        cases = [(128, 2, 2, 64, 64), (256, 3, 2, 96, 48),
                 (128, 2, 1, 128, 64), (5120, 5, 4, 256, 256)]
        count = 0
        for width, layers, heads, dim, rotary_dim in cases:
            for dtype in (torch.bfloat16, torch.float16, torch.float32):
                # The full checkpoint geometry is BF16; smaller fixtures also
                # exercise the kernel's other dense dtypes without large files.
                if width == 5120 and dtype != torch.bfloat16:
                    continue
                folder = directory / str(count)
                folder.mkdir()
                rand = lambda *shape: torch.randn(*shape, device="cuda", dtype=dtype) * .1
                q_size = 2 * dim
                weight = rand(layers, q_size + 2 * heads * dim, width)
                norm = rand(layers, dim)
                eps = torch.tensor([1e-6 * (i + 1) for i in range(layers)], dtype=torch.float64)
                # A small initial cache forces the startup hint
                # expansion. Separate table per fixture: factory memoization
                # otherwise makes startup lengths depend on directory iteration
                # order.
                rope = RotaryEmbedding(dim, rotary_dim, 32, 10000, True, torch.float32)
                layer_views = [SimpleNamespace(self_attn=SimpleNamespace(
                    num_kv_heads=heads, head_dim=dim, q_size=q_size, kv_size=heads * dim,
                    qkv_proj=SimpleNamespace(weight=weight[i]), rotary_emb=rope,
                    k_norm=SimpleNamespace(weight=norm[i], variance_epsilon=eps[i].item())))
                    for i in range(layers)]
                helper = FusedKVMaterializeHelper(layer_views, rope, heads, dim,
                    torch.device("cuda"), max_position_hint=80)
                save(folder / "weights.safetensors", dict(weight=weight, norm=norm,
                    eps=eps.float(), table=rope.cos_sin_cache,
                    metadata=torch.tensor([layers, heads, dim, rotary_dim, q_size, width])))
                # Growth then shrinking must retain the workspace's layer pitch.
                for step, rows in enumerate((0, 1, 8, 3, 65, 7)):
                    values = {}
                    for version in range(2):
                        hidden = rand(rows, width).float() if version else rand(rows, width)
                        positions = torch.randint(0, 80, (1, rows), device="cuda", dtype=torch.int32)
                        output = {}
                        def write(i, k, v):
                            output[f"k.{i}"], output[f"v.{i}"] = k.clone(), v.clone()
                        helper.materialize(hidden, positions, write)
                        assert len(output) == (2 * layers if rows else 0)
                        values.update({f"v{version}.{k}": v for k, v in
                            dict(hidden=hidden, positions=positions, **output).items()})
                    # Each graph keeps its input dtype stable; conversion to the
                    # projection dtype is separately checked by eager version1.
                    save(folder / f"step-{step}.safetensors", values)
                # No-hint eager API must reserve according to actual positions.
                eager = FusedKVMaterializeHelper(layer_views, rope, heads, dim, torch.device("cuda"))
                hidden = rand(3, width)
                positions = torch.tensor([0, 1023, 510], device="cuda")
                output = {}
                eager.materialize(hidden, positions, lambda i, k, v: output.update(
                    {f"k.{i}": k.clone(), f"v.{i}": v.clone()}))
                save(folder / "eager.safetensors", dict(hidden=hidden, positions=positions,
                    table=rope.cos_sin_cache, **output))
                count += 1
        result = subprocess.run([sys.argv[1], manifest, str(directory)])
        print(f"{count} T helper fixtures: growing/shrinking workspaces, partial RoPE, dtype conversion and graph replay")
        return result.returncode


if __name__ == "__main__":
    sys.exit(main())
