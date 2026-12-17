"""SGLang's worker acceptance, buffer lifetime and original kernels as the oracle."""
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
    }.items():
        if not (root / name).is_file():
            print(f"QVAC_GRID_TEST_SKIPPED: {name} absent")
            return 77
        assert hashlib.sha256((root / name).read_bytes()).hexdigest() == sha, name
    sys.path.insert(0, str(root.parent))
    from sglang.kernels.ops.speculative.dflash import (
        _compute_dflash_accept_bonus_triton_unchecked,
        compute_dflash_correct_drafts_and_bonus,
    )
    path = root / "srt/speculative/dflash_worker_v2.py"
    tree = ast.parse(path.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "DFlashWorkerV2")
    names = {"_ensure_accept_bonus_buffers", "_next_accept_bonus_buffers", "_accept_block"}
    methods = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in names]
    helpers = [n for n in tree.body if isinstance(n, ast.FunctionDef) and
               n.name in {"_commit_accept", "_chain_accept_indices", "_is_all_greedy"}]
    assert len(methods) == 3 and len(helpers) == 3
    future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
    scope = dict(torch=torch, SIMULATE_ACC_LEN=0,
        _compute_dflash_accept_bonus_triton_unchecked=_compute_dflash_accept_bonus_triton_unchecked,
        compute_dflash_correct_drafts_and_bonus=compute_dflash_correct_drafts_and_bonus,
        SpecTpSyncSite=SimpleNamespace(DFLASH_ACCEPT_GREEDY="greedy"),
        logger=SimpleNamespace(warning=lambda *a: None))
    exec(compile(ast.fix_missing_locations(ast.Module(body=[future, *helpers, *methods], type_ignores=[])), str(path), "exec"), scope)
    device = torch.device("cuda:0")
    torch.manual_seed(999)
    count = 0
    with tempfile.TemporaryDirectory(prefix="dflash-accept-") as directory:
        directory = Path(directory)
        for block in (1, 2, 8, 17, 33, 65):
            for bs in (1, 8, 67):
                for dtype in (torch.int32, torch.int64):
                    for strided in (False, True):
                        case = directory / str(count)
                        case.mkdir()
                        count += 1
                        sync_count = [0]
                        def sync(site, ids):
                            assert site == "greedy"
                            sync_count[0] += 1
                            if bs > 1:
                                ids.copy_(ids.flip(0))
                        worker = SimpleNamespace(device=device, block_size=block,
                            _accept_bonus_buffer_cap=0, _accept_bonus_buffer_slot=0,
                            _accept_len_buf=None, _use_triton_accept_bonus=True,
                            _selector_sample=None, _tp_sync=SimpleNamespace(sync=sync))
                        for name in names: setattr(worker, name, MethodType(scope[name], worker))
                        for version in range(3):
                            # The second call forces the sticky fallback. The third
                            # returns to contiguous inputs but must stay on fallback.
                            width = block + (3 if strided and version == 1 else 0)
                            storage = torch.randint(0, 97, (bs, width), dtype=dtype, device=device)
                            candidates = storage[:, :block]
                            predict = torch.roll(candidates, -1, 1).clone()
                            for row in range(bs):
                                mismatch = (row + version * 5) % block
                                predict[row, mismatch] = (predict[row, mismatch] + 1) % 97
                            if bs > 1: predict = predict.flip(0)  # sync restores row ownership
                            logits = torch.zeros(bs * block, 97, dtype=torch.float32, device=device)
                            logits.scatter_(1, predict.reshape(-1, 1).long(), 3.)
                            if version == 2:
                                # Argmax tie/NaN behavior is owned by ATen on
                                # both sides.
                                logits[::3, 0] = 3.
                                logits[::7, 11] = float("nan")
                            prefix_storage = torch.arange(bs * 2, device=device, dtype=dtype) + 200
                            prefix = prefix_storage[::2]
                            if dtype == torch.int64: prefix.add_(2**33)
                            resolved = predict.clone() if version != 2 else None
                            values = dict(candidates_storage=storage, predict=predict, logits=logits,
                                prefix_storage=prefix_storage,
                                config=torch.tensor([block, strided, version, bs], dtype=torch.int64))
                            result = worker._accept_block(candidates=candidates, next_token_logits=logits,
                                sampling_info=None, draft_input=None, prefix_lens=prefix, bs=bs,
                                target_predict=resolved)
                            for key, value in zip(("accept", "commit", "bonus", "tokens", "next"), result):
                                if value is not None: values[key] = value
                            values["indices"] = scope["_chain_accept_indices"](result[1], block)
                            values["fused"] = torch.tensor([worker._use_triton_accept_bonus], dtype=torch.int64)
                            save_file({k: v.cpu().contiguous().clone() for k, v in values.items()}, str(case / f"{version}.safetensors"))
                        assert sync_count[0] == 3
        result = subprocess.run([sys.argv[1], manifest, str(directory)])
    print(f"{count} acceptance fixtures, three changed-input iterations each")
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
