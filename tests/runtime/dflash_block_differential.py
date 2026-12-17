"""Extract SGLang's block-preparation statements without rewriting their arithmetic."""
import ast
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import MethodType, SimpleNamespace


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
    root = Path(source) / "python/sglang"
    for name, sha in {
        "srt/speculative/dflash_worker_v2.py": "287f8ad21272e22d219b75e51472c98a571bb79029a663ee8a47e3680e02dc10",
        "kernels/ops/speculative/dflash.py": "d9708b44e7b03ad3fcf4a48f69387b1bedfad9565c6c10d5fd4ce8b7ec4adb7d",
        "kernels/ops/speculative/cache_locs.py": "d1afb001bbf89cf5e218af7941fce7248f06883a9ea986c8b35f6948588d3d78",
    }.items():
        if not (root / name).is_file():
            print(f"QVAC_GRID_TEST_SKIPPED: {name} absent")
            return 77
        assert hashlib.sha256((root / name).read_bytes()).hexdigest() == sha, name
    sys.path.insert(0, str(root.parent))
    from sglang.kernels.ops.speculative.dflash import _prepare_dflash_draft_block_unchecked
    from sglang.kernels.ops.speculative.cache_locs import assign_extend_cache_locs_func
    path = root / "srt/speculative/dflash_worker_v2.py"
    cls = next(n for n in ast.parse(path.read_text()).body if isinstance(n, ast.ClassDef) and n.name == "DFlashWorkerV2")
    ensure = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "_ensure_draft_block_buffers")
    forward = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "forward_batch_generation")
    begin = next(i for i, n in enumerate(forward.body) if isinstance(n, ast.Expr) and
                 isinstance(n.value, ast.Call) and isinstance(n.value.func, ast.Attribute) and
                 n.value.func.attr == "_ensure_draft_block_buffers")
    end = next(i for i, n in enumerate(forward.body) if isinstance(n, ast.If) and
               ast.unparse(n.test) == "self._full_embed_gpu is not None")
    wrapper = ast.parse("def prepare(self, batch, draft_input):\n bs = len(batch.seq_lens)\n device = self.device\n block_size = int(self.block_size)\n").body[0]
    wrapper.body += forward.body[begin:end]
    wrapper.body += ast.parse("return block_ids, positions_2d, verify_out_cache_loc_2d").body
    future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
    scope = dict(torch=torch, _prepare_dflash_draft_block_unchecked=_prepare_dflash_draft_block_unchecked,
                 assign_extend_cache_locs_func=assign_extend_cache_locs_func,
                 logger=SimpleNamespace(warning=lambda *a: None))
    exec(compile(ast.fix_missing_locations(ast.Module(body=[future, ensure, wrapper], type_ignores=[])), str(path), "exec"), scope)
    torch.manual_seed(999)
    device = torch.device("cuda:0")
    count = 0
    with tempfile.TemporaryDirectory(prefix="dflash-block-") as directory:
        directory = Path(directory)
        for block in (1, 8, 17, 33, 65):
            for dtype in (torch.int32, torch.int64):
                for layout in (0, 1, 2):
                    case = directory / str(count); case.mkdir(); count += 1
                    width, slots, mask_id = block * 3 + 19, 24, 123456
                    worker = SimpleNamespace(device=device, block_size=block, _mask_token_id=mask_id,
                        _draft_block_ids_buf=None, _use_triton_prepare_block=True,
                        _block_pos_offsets=torch.arange(block, device=device), model_runner=SimpleNamespace())
                    worker._ensure_draft_block_buffers = MethodType(scope["_ensure_draft_block_buffers"], worker)
                    for version, bs in enumerate((1, 8, 3, 17, 1, 0)):
                        table_stride = 2 if layout == 2 and version == 1 else 1
                        row_extra = 7 if layout == 1 else 0
                        # The failed fused case uses contiguous request vectors:
                        # the fallback kernel has no stride arguments.
                        vector_stride = 1 if layout == 2 else 2
                        for mutation in range(2):
                            table_storage = torch.randint(1, 200000, (slots, width * table_stride + row_extra), dtype=dtype, device=device)
                            table = table_storage[:, :width * table_stride:table_stride]
                            req_storage = torch.arange(bs * vector_stride, dtype=dtype, device=device) % slots
                            req_storage.add_(mutation * 3).remainder_(slots)
                            prefix_storage = torch.arange(bs * vector_stride, dtype=dtype, device=device) % (width - block)
                            prefix_storage.add_(mutation)
                            if layout != 2 and bs: prefix_storage[0] = width - 1
                            bonus_storage = torch.randint(0, 120000, (bs * vector_stride,), dtype=dtype, device=device)
                            reqs, prefix, bonus = (v[::vector_stride] for v in (req_storage, prefix_storage, bonus_storage))
                            worker.model_runner.req_to_token_pool = SimpleNamespace(req_to_token=table)
                            result = scope["prepare"](worker, SimpleNamespace(seq_lens=prefix, req_pool_indices=reqs),
                                                      SimpleNamespace(bonus_tokens=bonus))
                            values = dict(table_storage=table_storage, req_storage=req_storage,
                                prefix_storage=prefix_storage, bonus_storage=bonus_storage,
                                config=torch.tensor([block, bs, width, table_stride, vector_stride, mask_id,
                                    worker._use_triton_prepare_block, worker._draft_block_ids_buf.shape[0]], dtype=torch.int64))
                            values.update(zip(("ids", "positions", "locs"), result))
                            save_file({k: v.cpu().contiguous().clone() for k, v in values.items()}, str(case / f"{version}-{mutation}.safetensors"))
        result = subprocess.run([sys.argv[1], manifest, str(directory)])
    print(f"{count} block-preparation fixtures, six batch sizes and two mutations each")
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
