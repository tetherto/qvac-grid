#!/usr/bin/env python3
"""Record SGLang's SM10x KDA prefill output, state-pool and radix snapshots."""
import argparse
import hashlib
import inspect
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace

import torch
from safetensors.torch import save_file
import sys
sys.path.append(str(Path(__file__).resolve().parents[2] / "tools"))
from sglang_commit import SGLANG_COMMIT  # noqa: E402

PIN = SGLANG_COMMIT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    import sglang
    from sglang.srt.layers.attention.linear.kernels import kda_flashinfer_prefill as upstream

    root = Path(sglang.__file__).resolve().parents[2]
    path = Path(inspect.getfile(upstream))
    rel = str(path.relative_to(root))
    source = subprocess.check_output(["git", "-C", str(root), "show", f"{PIN}:{rel}"])
    assert path.read_bytes() == source, f"modified pinned source: {path}"
    torch.manual_seed(96)
    bf16 = dict(device="cuda", dtype=torch.bfloat16)
    fp32 = dict(device="cuda", dtype=torch.float32)
    tensors, cases = {}, 0
    kernel = upstream.FlashInferKDAPrefillKernel()
    # Per-rank H16/H32 (TP4/TP2), short/chunk-boundary/long sequences,
    # multi-sequence engine dispatch and non-contiguous state-pool slots.
    for heads in (16, 32):
        for lens in ([2], [33], [257], [512, 257], [1024], [33] * 8):
            count, tokens = len(lens), sum(lens)
            slots = torch.arange(count, device="cuda", dtype=torch.int32) * 2 + 1
            offsets = [0]
            for length in lens:
                offsets.append(offsets[-1] + length)
            cu = torch.tensor(offsets, device="cuda", dtype=torch.int32)
            # Reference checkpoint plans select completed 256-token chunks for
            # unaligned tracked boundaries; aligned final states come from pool.
            tracked = [i for i, length in enumerate(lens) if length > 256]
            rows = torch.tensor(tracked, device="cuda", dtype=torch.int64)
            prefix = [i * 256 for i in range(count)]
            meta = SimpleNamespace(track_ssm_h_batch_src=rows)
            batch = SimpleNamespace(extend_seq_lens_cpu=lens,
                extend_prefix_lens_cpu=prefix,
                mamba_track_seqlens_cpu=[p + 257 if i in tracked else 0
                    for i, p in enumerate(prefix)],
                mamba_prefill_track_mask_cpu=[i in tracked for i in range(count)])
            upstream.build_flashinfer_kda_checkpoint_plan(batch, meta, torch.device("cuda"), 256)
            record = dict(meta=torch.tensor([heads, count, tokens, 256]),
                lower_bound=torch.tensor([-5.]), indices=slots, cu_seqlens=cu,
                track_rows=rows, checkpoint_cu_starts=meta.state_checkpoint_cu_starts,
                checkpoint_indices=meta.state_checkpoint_indices)
            for repeat in (0, 1):
                suffix = "2" if repeat else ""
                q = torch.randn((1, tokens, heads, 128), **bf16)
                k, v, gate = (torch.randn_like(q) for _ in range(3))
                beta = torch.randn((1, tokens, heads), **bf16)
                log = torch.randn((1, 1, heads, 1), **fp32) * .1
                bias = torch.randn((heads * 128,), **fp32) * .1
                state = torch.randn((2 * count + 2, heads, 128, 128), **fp32) * .01
                track = torch.full((count, heads, 128, 128), -17., **fp32)
                before, track_before = state.clone(), track.clone()
                output, intermediate = kernel.extend(q, k, v, gate, beta,
                    ssm_states=state, cache_indices=slots, query_start_loc=cu,
                    A_log=log, dt_bias=bias, lower_bound=-5.,
                    return_intermediate_states=True, track_state=track,
                    track_ssm_h_batch_src=rows,
                    state_checkpoint_cu_starts=meta.state_checkpoint_cu_starts,
                    num_state_checkpoints=meta.num_state_checkpoints,
                    state_checkpoint_every_n_tokens=meta.state_checkpoint_every_n_tokens,
                    state_checkpoint_indices=meta.state_checkpoint_indices)
                assert intermediate is None
                assert all(torch.isfinite(x).all() for x in (output, state, track))
                # Unused slots and non-tracked rows must remain untouched.
                unused = torch.ones(state.shape[0], device="cuda", dtype=torch.bool)
                unused[slots.long()] = False
                assert torch.equal(state[unused], before[unused])
                unused_rows = [i for i in range(count) if i not in tracked]
                assert torch.equal(track[unused_rows], track_before[unused_rows])
                for name, value in dict(q=q, k=k, v=v, gate=gate, beta=beta,
                        a_log=log, dt_bias=bias, state=before, track=track_before,
                        output=output, state_out=state, track_out=track).items():
                    record[name + suffix] = value
            for name, value in record.items():
                tensors[f"case{cases}." + name] = value.cpu().contiguous().clone()
            cases += 1
            print(f"recorded KDA case {cases}: H={heads} lengths={lens}", flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    target = args.output / "model.safetensors"
    save_file(tensors, str(target))
    (args.output / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": {name: target.name for name in tensors}}))
    (args.output / "source.json").write_text(json.dumps(dict(upstream=PIN,
        gpu=torch.cuda.get_device_name(), cases=cases,
        sources={rel: hashlib.sha256(source).hexdigest()},
        sha256=hashlib.sha256(target.read_bytes()).hexdigest()), indent=2))


if __name__ == "__main__":
    main()
