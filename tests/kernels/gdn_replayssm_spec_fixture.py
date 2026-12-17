"""Record SGLang's GDN ReplaySSM spec-verify (--enable-linear-replayssm-spec).

Runs the real gdn_replayssm_spec_decode(launch_mode="verify") per layer and
commit_gdn_replayssm_after_verify over several verify rounds, as
gdn_backend._replayssm_target_verify and the EAGLE (lazy fold, FP32
checkpoint) and DFLASH (fold every commit) commits call them: graph padding
rows, request rows reused by a new request (cursor reset), interval-crossing
track slots and the deduplicated convolution-window rollback. The replay
(gdn_replayssm_spec_replay.cpp) must reproduce every output, checkpoint, ring
record, cursor and convolution state bit for bit.

  python gdn_replayssm_spec_fixture.py OUT_DIR

Run in the reference environment (QVAC_GRID_TEST_UPSTREAM_SOURCE = its source tree).
"""
import hashlib
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import torch
import sglang
from safetensors.torch import save_file
from sglang.kernels.ops.attention.linear.gdn_replayssm_spec_decode import (
    commit_gdn_replayssm_after_verify,
    gdn_replayssm_spec_decode,
)

source = Path(sglang.__file__).resolve().parents[2]
if upstream := os.environ.get("QVAC_GRID_TEST_UPSTREAM_SOURCE"):
    assert source == Path(upstream).resolve(), "fixture must import the selected upstream source"
for rel, digest in {
    "python/sglang/kernels/ops/attention/linear/gdn_replayssm_spec_decode.py":
        "dc9c5e9638c91c0ee8823a77f8df7770987247094ef9c2f456f04b3174f7a3d9",
    "python/sglang/kernels/ops/mamba/mamba_state_scatter_triton.py":
        "45f952a7904120ffaea6d3a6df1c13b6a558af8fce64610e172d77176ff26fab",
}.items():
    assert hashlib.sha256((source / rel).read_bytes()).hexdigest() == digest, rel

root = Path(sys.argv[1])
root.mkdir(parents=True, exist_ok=True)
dev = torch.device("cuda")
bf16, f32, i32, i64 = torch.bfloat16, torch.float32, torch.int32, torch.int64

# Qwen3.5's per-rank head shape (K = V = 128), small layer/slot counts.
CASES = [
    # EAGLE/NEXTN: FP32 checkpoint -> lazy fold (fold when a next window could overflow).
    dict(name="nextn", draft=4, fold=False, rounds=9, batch=4, real=3, track=False, reset_round=5),
    # DFLASH: fold every commit, with interval-crossing track slots.
    dict(name="dflash", draft=8, fold=True, rounds=5, batch=3, real=2, track=True, reset_round=-1),
    # EAGLE with track slots: snapshot rows on top of the lazy ring.
    dict(name="nextn_track", draft=4, fold=False, rounds=7, batch=2, real=2, track=True, reset_round=3),
]
LAYERS, H, HV, K, V, CONV_C, CONV_W, CACHE_LEN = 2, 2, 4, 128, 128, 48, 3, 16
SLOTS, ROWS = 8, 6  # state slots (0 = padding) and request rows (0 = padding)

meta = []
for index, case in enumerate(CASES):
    torch.manual_seed(1234 + index)
    D, B, real = case["draft"], case["batch"], case["real"]
    T = B * D
    tensors = {}
    temporal = (0.1 * torch.randn(LAYERS, SLOTS, HV, V, K, device=dev)).to(f32)
    conv = torch.randn(LAYERS, SLOTS, CONV_C, CONV_W, device=dev).to(bf16)
    # MambaPool's deduplicated conv windows: [L, rows, C, D + W - 1] storage,
    # step t's window = columns t .. t + W - 1.
    phys = torch.zeros(LAYERS, ROWS, CONV_C, D + CONV_W - 1, device=dev, dtype=bf16)
    windows = phys.as_strided((LAYERS, ROWS, D, CONV_C, CONV_W),
                              (phys.stride(0), phys.stride(1), 1, phys.stride(2), 1))
    ring = NS(
        d=torch.zeros(LAYERS, ROWS, HV, CACHE_LEN, V, device=dev, dtype=bf16),
        k=torch.zeros(LAYERS, ROWS, H, CACHE_LEN, K, device=dev, dtype=bf16),
        g=torch.zeros(LAYERS, ROWS, HV, CACHE_LEN, device=dev, dtype=f32),
        d_low=torch.zeros(LAYERS, ROWS, HV, CACHE_LEN, V, device=dev, dtype=bf16),
        k_low=torch.zeros(LAYERS, ROWS, H, CACHE_LEN, K, device=dev, dtype=bf16),
        write_pos=torch.zeros(ROWS, device=dev, dtype=i32),
        cache_base=torch.zeros(ROWS, device=dev, dtype=i32),
        is_flush=torch.zeros(ROWS, device=dev, dtype=torch.int8),
    )
    a_log = torch.randn(LAYERS, HV, device=dev).to(f32)
    dt_bias = torch.randn(LAYERS, HV, device=dev).to(f32)
    tensors.update({"temporal": temporal.clone(), "conv": conv.clone(),
                    "a_log": a_log, "dt_bias": dt_bias})
    spec_state = NS(temporal=temporal, replayssm_d=ring.d, replayssm_k=ring.k,
                    replayssm_g=ring.g, replayssm_rawv=ring.d_low, replayssm_rawk=ring.k_low,
                    conv=[conv], intermediate_conv_window=[windows])
    rows = list(range(1, real + 1))
    slots = [r + 1 for r in rows]
    for rnd in range(case["rounds"]):
        p = f"r{rnd}."
        if rnd == case["reset_round"]:
            # A new request takes request row rows[0]: StateStorage.reset_request_rows.
            for t in (ring.write_pos, ring.cache_base, ring.is_flush):
                t[rows[0]] = 0
            tensors[p + "reset_row"] = torch.tensor([rows[0]], dtype=i32)
        state_idx = torch.tensor(slots + [-1] * (B - real), device=dev, dtype=i32)
        replay_idx = torch.tensor(rows + [-1] * (B - real), device=dev, dtype=i32)
        qsl = (torch.arange(B + 1, device=dev, dtype=i32) * D).clamp_max(real * D)
        tensors[p + "state"] = state_idx
        tensors[p + "ring"] = replay_idx
        tensors[p + "query_start"] = qsl
        for layer in range(LAYERS):
            lp = f"{p}l{layer}."
            # The backend's strided split views of the convolved mixed QKV.
            mixed = torch.randn(T, 2 * H * K + HV * V, device=dev).to(bf16)
            ab = torch.randn(T, 2 * HV, device=dev).to(bf16)
            q = mixed[:, : H * K].view(T, H, K)
            k = mixed[:, H * K: 2 * H * K].view(T, H, K)
            v = mixed[:, 2 * H * K:].view(T, HV, V)
            a, b = ab[:, :HV].contiguous(), ab[:, HV:].contiguous()
            out = q.new_empty(T, HV, V)
            gdn_replayssm_spec_decode(
                q=q, k=k, v=v, a=a, b=b, A_log=a_log[layer], dt_bias=dt_bias[layer],
                checkpoint_state=temporal[layer], d_cache=ring.d[layer], k_cache=ring.k[layer],
                g_cache=ring.g[layer], rawv_cache=ring.d_low[layer],
                rawk_cache=ring.k_low[layer], beta_cache=None, out=out,
                query_start_loc=qsl, ssm_state_indices=state_idx, replay_indices=replay_idx,
                write_pos=ring.write_pos, cache_base=ring.cache_base, is_flush=ring.is_flush,
                max_cache_len=CACHE_LEN, max_spec_len=D, scale=K ** -0.5,
                use_qk_l2norm_in_kernel=True, null_block_id=-1, launch_mode="verify")
            tensors[lp + "mixed"] = mixed
            tensors[lp + "a"] = a
            tensors[lp + "b"] = b
            tensors[lp + "out"] = out[: real * D].clone()
        phys.copy_(torch.randn_like(phys, dtype=f32).to(bf16))
        tensors[p + "windows"] = phys.clone()
        accept = torch.randint(1, D + 1, (real,), device=dev, dtype=i32)
        last = accept.to(i64) - 1
        track_idx = track_steps = None
        if case["track"] and rnd % 2 == 1:
            track_idx = torch.tensor([SLOTS - 1 - i for i in range(real)], device=dev, dtype=i32)
            track_steps = torch.where(torch.arange(real, device=dev) % 2 == 0,
                                      torch.minimum(accept.to(i64) - 1, torch.ones_like(last)),
                                      torch.full_like(last, -1))
            tensors[p + "track_slots"] = track_idx
            tensors[p + "track_steps"] = track_steps
        commit_gdn_replayssm_after_verify(
            spec_state=spec_state, write_pos=ring.write_pos, cache_base=ring.cache_base,
            is_flush=ring.is_flush, state_batch_indices=state_idx[:real],
            replay_indices=replay_idx[:real], accept_lens=accept if not case["fold"] else last + 1,
            last_correct_step_indices=last, fold_every_commit=case["fold"],
            max_spec_len=D, mamba_track_indices=track_idx, mamba_steps_to_track=track_steps,
            src_indices_raw=None, null_block_id=-1)
        tensors[p + "accept"] = accept if not case["fold"] else last + 1
        tensors[p + "last"] = last
        for name in ("temporal", "conv"):
            tensors[p + "after." + name] = (temporal if name == "temporal" else conv).clone()
        for name in ("d", "k", "g", "d_low", "k_low", "write_pos", "cache_base", "is_flush"):
            tensors[p + "after." + name] = getattr(ring, name).clone()
    torch.cuda.synchronize()
    save_file({k: v.contiguous().cpu() for k, v in tensors.items()}, str(root / f"case{index}.safetensors"))
    meta.append(dict(case, layers=LAYERS, heads=H, value_heads=HV, key=K, value=V,
                     conv_channels=CONV_C, conv_window=CONV_W, cache_len=CACHE_LEN,
                     slots=SLOTS, rows=ROWS))
(root / "cases.json").write_text(json.dumps(meta, indent=1))
print(f"wrote {len(meta)} cases to {root}")
