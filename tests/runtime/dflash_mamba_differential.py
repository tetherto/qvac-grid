"""SGLang's DFlash recurrent commit through its real snapshot scatter kernels."""
import ast
import hashlib
import itertools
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
    root = Path(source) / "python/sglang"
    hashes = {
        "srt/speculative/dflash_worker_v2.py": "287f8ad21272e22d219b75e51472c98a571bb79029a663ee8a47e3680e02dc10",
        "srt/layers/attention/hybrid_linear_attn_backend.py": "9dc5162155733407afa9641aa26daa8339015fd227a1c40722503d69025c8fea",
        "kernels/ops/mamba/mamba_state_scatter_triton.py": "45f952a7904120ffaea6d3a6df1c13b6a558af8fce64610e172d77176ff26fab",
    }
    for name, sha in hashes.items():
        assert hashlib.sha256((root / name).read_bytes()).hexdigest() == sha, name
    sys.path.insert(0, str(root.parent))
    from sglang.kernels.ops.mamba.mamba_state_scatter_triton import scatter_mamba_states_after_mtp_verify

    def extract(path, cls_name, method, scope):
        cls = next(n for n in ast.parse(path.read_text()).body
                   if isinstance(n, ast.ClassDef) and n.name == cls_name)
        node = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == method)
        future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
        exec(compile(ast.fix_missing_locations(ast.Module(body=[future, node], type_ignores=[])),
                     str(path), "exec"), scope)
        return scope[method]

    scope = dict(torch=torch, pp_spec_stable_rows_enabled=lambda: False,
                 scatter_mamba_states_after_mtp_verify=scatter_mamba_states_after_mtp_verify)
    hybrid_commit = extract(root / "srt/layers/attention/hybrid_linear_attn_backend.py",
                            "HybridLinearAttnBackend", "update_mamba_state_after_mtp_verify", scope)
    # Interval resolution is the scheduler boundary; the original worker body
    # consumes the resolved grid returned here, without rewriting its statements.
    scope["mamba_track_grid"] = lambda page: page
    worker_commit = extract(root / "srt/speculative/dflash_worker_v2.py",
                            "DFlashWorkerV2", "_update_target_mamba_state_after_verify", scope)
    device = "cuda:0"
    torch.manual_seed(999)
    count = 0
    with tempfile.TemporaryDirectory(prefix="dflash-mamba-") as directory:
        directory = Path(directory)
        for kda, bs, block, tracking, wide in itertools.product(
                (False, True), (0, 1, 8), (1, 8, 17), (False, True), (False, True)):
            case = directory / str(count)
            case.mkdir()
            count += 1
            layers, channels, window, heads, vdim, kdim = 3, 19, 3, 2, 5, 7
            rows, capacity = max(bs, 1) + 2, 2 * max(bs, 1) + 3
            temporal = torch.empty(layers, capacity + 1, heads, vdim, kdim, device=device)
            conv = torch.empty(layers, capacity + 1, *( (window, channels) if kda else (channels, window)),
                               dtype=torch.bfloat16, device=device)
            scratch = torch.empty(layers, rows, block, heads, vdim, kdim, device=device)
            conv_storage = torch.empty(layers, rows, *( (block, window, channels) if kda else (channels, block + window - 1)),
                                       dtype=torch.bfloat16, device=device)
            conv_windows = conv_storage if kda else conv_storage.unfold(-1, window, 1).transpose(2, 3)
            caches = SimpleNamespace(temporal=temporal, intermediate_ssm=scratch,
                                     conv=[conv], intermediate_conv_window=[conv_windows])
            pool = SimpleNamespace(replayssm_is_kda=False, get_speculative_mamba2_params_all_layers=lambda: caches)
            linear = SimpleNamespace(state_pool=pool, accept_lens_pool=None)
            calls = []
            hybrid = SimpleNamespace(linear_attn_backend=linear,
                                     _update_ple_state_after_mtp_verify=lambda *args: None)
            slots = SimpleNamespace(working=None, track=None, ring=None)
            hybrid.forward_state_slots = lambda n, ids: slots
            def commit(**kwargs):
                calls.append(kwargs)
                return hybrid_commit(hybrid, **kwargs)
            hybrid.update_mamba_state_after_mtp_verify = commit
            runner = SimpleNamespace(attn_backend=hybrid, model=None)
            worker = SimpleNamespace(target_worker=SimpleNamespace(model_runner=runner))
            dtype = torch.int64 if wide else torch.int32
            for version in range(3):
                # Padding rows stay untouched; slot values change without
                # changing captured tensor addresses in the native replay.
                temporal.fill_(-19 - version); conv.fill_(-13 - version)
                scratch.copy_(torch.arange(scratch.numel(), device=device).reshape(scratch.shape) % 127 + version * 128)
                conv_storage.copy_(torch.arange(conv_storage.numel(), device=device).reshape(conv_storage.shape) % 97 + version * 99)
                working = torch.arange(bs + 2, device=device, dtype=dtype) + 1
                track = torch.arange(bs + 2, device=device, dtype=dtype) + max(bs, 1) + 1
                if bs:
                    working[:bs] = working[:bs].roll(version)
                    track[:bs] = track[:bs].roll(-version)
                    if version == 2:
                        working[0] = -1
                        track[-3] = -1
                slots.working, slots.track = working, track
                commit_lens = (torch.arange(bs, device=device, dtype=dtype) + version) % block + 1
                interval = (1, 16, 128)[(bs + block) % 3]
                before = torch.arange(bs, device=device, dtype=dtype) * interval + interval - 1 - version
                if wide: before += 2**33
                after = before + commit_lens
                # Include a multi-grid crossing and a sentinel on nonempty rows.
                if bs > 1:
                    before[1] = -2 if version == 2 else before[1] - 2
                    after[1] = before[1] + commit_lens[1]
                reqs = torch.arange(bs + 2, device=device, dtype=torch.int64) + 1000
                track_ids = torch.full((bs,), 9999, device=device, dtype=torch.int64) if tracking else None
                batch = SimpleNamespace(mamba_track_indices=track_ids, req_pool_indices=reqs,
                                        tree_cache=SimpleNamespace(page_size=interval))
                # Disabled call must neither inspect nor mutate the backend.
                worker._need_mamba_verify_commit = False
                worker_commit(worker, batch=None, seq_lens_pre_verify=None,
                              seq_lens_post_verify=None, commit_lens=None)
                worker._need_mamba_verify_commit = True
                values = dict(config=torch.tensor([kda, bs, block, tracking, wide, capacity, rows, interval]),
                              working=working, track=track, before=before, after=after, commit=commit_lens,
                              reqs=reqs, scratch=scratch, conv_scratch=conv_storage,
                              initial_temporal=temporal.clone(), initial_conv=conv.clone())
                worker_commit(worker, batch=batch, seq_lens_pre_verify=before,
                              seq_lens_post_verify=after, commit_lens=commit_lens)
                call = calls[-1]
                values.update(expected_temporal=temporal, expected_conv=conv,
                              last=call["last_correct_step_indices"], req_slice=call["req_pool_indices"])
                if tracking: values["track_steps"] = call["mamba_steps_to_track"]
                save_file({k: v.detach().cpu().contiguous().clone() for k, v in values.items()},
                          str(case / f"{version}.safetensors"))
            assert len(calls) == 3
        result = subprocess.run([sys.argv[1], manifest, str(directory)])
    print(f"{count} recurrent commit fixtures, three changed-input iterations each")
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
