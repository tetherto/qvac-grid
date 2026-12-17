"""SGLang's hash-checked compact-cache worker and kernel, with persistent slot reuse."""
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
    hashes = {
        "srt/speculative/dflash_worker_v2.py": "287f8ad21272e22d219b75e51472c98a571bb79029a663ee8a47e3680e02dc10",
        "kernels/ops/speculative/cache_locs.py": "d1afb001bbf89cf5e218af7941fce7248f06883a9ea986c8b35f6948588d3d78",
    }
    for name, sha in hashes.items():
        if not (root / name).is_file():
            print(f"QVAC_GRID_TEST_SKIPPED: {name} absent")
            return 77
        assert hashlib.sha256((root / name).read_bytes()).hexdigest() == sha, name
    sys.path.insert(0, str(root.parent))
    from sglang.kernels.ops.speculative.cache_locs import rebuild_compact_draft_req_to_token_func
    path = root / "srt/speculative/dflash_worker_v2.py"
    cls = next(n for n in ast.parse(path.read_text()).body if isinstance(n, ast.ClassDef) and n.name == "DFlashWorkerV2")
    names = {"_compute_compact_draft_seq_lens", "_compute_compact_draft_seq_lens_host",
             "_fill_compact_seq_lens_cpu_bound", "_gather_req_to_token_masked",
             "_gather_req_to_token_segments", "_rebuild_compact_draft_cache"}
    methods = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert {n.name for n in methods} == names
    future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
    scope = dict(torch=torch, rebuild_compact_draft_req_to_token_func=rebuild_compact_draft_req_to_token_func)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[future, *methods], type_ignores=[])), str(path), "exec"), scope)
    torch.manual_seed(999)
    device = torch.device("cuda:0")
    count = 0
    with tempfile.TemporaryDirectory(prefix="dflash-compact-") as directory:
        directory = Path(directory)
        # Widths cross Triton's 256-row loop and the worker page sawtooth.
        for window, page in [(1, 1), (7, 1), (7, 16), (31, 32), (257, 64), (2048, 128)]:
            for mapped in (False, True):
                for bs in (0, 1, 8):
                    case = directory / str(count)
                    case.mkdir()
                    count += 1
                    block, slots = 8, 12
                    target_width, draft_width = window + 3 * page + 64, window + page + block + 9
                    dtype = torch.int32 if mapped else torch.int64
                    target = torch.randint(1, 16384, (slots, target_width), device=device, dtype=dtype)
                    draft = torch.full((slots, draft_width), -123, device=device, dtype=dtype)
                    mapping = torch.randperm(16384, device=device).to(dtype) if mapped else None
                    worker = SimpleNamespace(device=device, draft_window_size=window,
                        _draft_compact_page_size=page, _use_triton_compact_rebuild=True,
                        _draft_kv_full_to_swa_mapping=lambda: mapping,
                        model_runner=SimpleNamespace(req_to_token_pool=SimpleNamespace(req_to_token=target)),
                        draft_model_runner=SimpleNamespace(req_to_token_pool=SimpleNamespace(req_to_token=draft)))
                    for name in names: setattr(worker, name, MethodType(scope[name], worker))
                    for version in range(3):
                        # Reuse physical slots with shorter lengths and changed order.
                        reqs = torch.roll(torch.arange(slots, device=device), version * 3)[:bs].to(dtype)
                        choices = [0, 1, window - 1, window, window + page - 1,
                                   window + page, window + page + 1, window + 2 * page - 1]
                        prefix = torch.tensor(choices[:bs], dtype=torch.int64, device=device)
                        if version == 1: prefix = torch.clamp(prefix - 3, min=0)
                        if version == 2: prefix = prefix + page
                        verify_storage = torch.randint(1, 16384, (bs, block + 3), device=device, dtype=torch.int64)
                        verify = verify_storage[:, :block]
                        compact = worker._compute_compact_draft_seq_lens(prefix)
                        committed = prefix.cpu()
                        reserved = committed + 2 * block + page
                        values = dict(prefix=prefix, reqs=reqs, target=target, initial=draft.clone(),
                            verify_storage=verify_storage, compact=compact, committed=committed, reserved=reserved,
                            config=torch.tensor([window, page, block, mapped], dtype=torch.int64))
                        if mapped: values["mapping"] = mapping
                        for label, batch, nxt in [("batch", committed, reserved),
                                                   ("reserved", None, reserved), ("absent", None, None)]:
                            bound = torch.empty(bs, dtype=torch.int32)
                            worker._fill_compact_seq_lens_cpu_bound(batch_seq_lens_cpu=batch, nxt_kv_lens_cpu=nxt, out=bound)
                            assert bool((bound >= compact.cpu()).all())
                            values["bound_" + label] = bound
                        values["gather"] = worker._gather_req_to_token_segments(req_to_token=target,
                            req_pool_indices=reqs, start=prefix - compact, lengths=compact)
                        values["gather_origin"] = worker._gather_req_to_token_segments(req_to_token=target,
                            req_pool_indices=reqs, start=None, lengths=compact)
                        # Padding positions are deliberately far outside the table.
                        positions = torch.tensor([[0, target_width - 1, 1000000]], device=device).expand(bs, -1)
                        mask = torch.tensor([[1, 1, 0]], dtype=torch.int32, device=device).expand(bs, -1)
                        values["masked"] = worker._gather_req_to_token_masked(req_to_token=target,
                            req_pool_indices=reqs, pos2d=positions, mask=mask, context="test")
                        worker._rebuild_compact_draft_cache(req_pool_indices=reqs, prefix_lens=prefix,
                            draft_prefix_lens=compact, verify_out_cache_loc_2d=verify, bs=bs, block_size=block)
                        values["expected"] = draft
                        save_file({k: v.cpu().contiguous().clone() for k, v in values.items()}, str(case / f"{version}.safetensors"))
        result = subprocess.run([sys.argv[1], manifest, str(directory)])
    print(f"{count} compact-cache fixtures, three successive slot-reuse iterations each")
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
