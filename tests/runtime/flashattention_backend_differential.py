#!/usr/bin/env python3
"""Execute SGLang's FlashAttentionBackend methods unchanged against native MHA.

CPU: metadata only. GPU: the reference FA3 kernels (the separate sgl-fa3
wheel, run from the reference virtualenv) versus the packaged native library.
Scratch and reference inputs are explicit; no operating-system temp directory.
"""
import ast
from dataclasses import dataclass
from enum import IntEnum, auto
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace as NS
import torch
sys.path.append(str(Path(__file__).resolve().parents[2] / "tools"))
from sglang_commit import SGLANG_COMMIT  # noqa: E402

PIN = SGLANG_COMMIT


def load_reference(root):
    def tree(path):
        return ast.parse(subprocess.check_output(["git", "-C", str(root), "show", f"{PIN}:python/sglang/{path}"]))
    mode = next(n for n in tree("srt/model_executor/forward_mode.py").body
                if isinstance(n, ast.ClassDef) and n.name == "ForwardMode")
    src = tree("srt/layers/attention/flashattention_backend.py")
    metadata = next(n for n in src.body if isinstance(n, ast.ClassDef) and n.name == "FlashAttentionMetadata")
    backend = next(n for n in src.body if isinstance(n, ast.ClassDef) and n.name == "FlashAttentionBackend")
    wanted = {"init_forward_metadata", "forward_extend", "forward_decode", "prepare_paged_mha_query",
              "get_paged_mha_kv_cache", "_mxfp8_sf_kwargs", "_compute_scheduler_metadata",
              "_init_full_cg_decode_metadata", "flash_attn_varlen_func", "flash_attn_with_kvcache",
              "_ver_for"}
    backend.bases = []
    backend.body = [n for n in backend.body if isinstance(n, ast.FunctionDef) and n.name in wanted]
    scope = dict(torch=torch, dataclass=dataclass, IntEnum=IntEnum, auto=auto,
                 is_cp_active=lambda b: False, is_cp_sharded_padded=lambda: False,
                 AttentionType=NS(DECODER=0, ENCODER_ONLY=1, DECODER_BIDIRECTIONAL=2),
                 paged_kv_view=lambda x, p, h, d: x.view(-1, p, h, d))
    module = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0),
                             mode, metadata, backend], type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), "pinned_flashattention_backend", "exec"), scope)
    return scope


def main():
    root = os.environ.get("QVAC_GRID_TEST_UPSTREAM_SOURCE")
    venv = os.environ.get("QVAC_GRID_TEST_UPSTREAM_VENV")
    gpu = "--gpu" in sys.argv
    selected_tp = int(sys.argv[sys.argv.index("--tp-size") + 1]) if "--tp-size" in sys.argv else None
    manifest = os.environ.get("QVAC_GRID_TEST_FA3_MANIFEST")
    scratch = os.environ.get("TMPDIR")
    if not root or (gpu and (not venv or not manifest or not scratch)):
        print("QVAC_GRID_TEST_SKIPPED: upstream source / upstream venv / FA3 manifest / TMPDIR missing")
        return
    if gpu and Path(sys.prefix).resolve() != Path(venv).resolve():
        # The FA3 kernels come from the reference virtualenv's sgl-fa3 wheel.
        os.execv(str(Path(venv, "bin/python")), [str(Path(venv, "bin/python")), *sys.argv])
    if gpu and not torch.cuda.is_available():
        print("QVAC_GRID_TEST_SKIPPED: GPU missing")
        return
    scope = load_reference(root)
    # Replay deliberately suppresses a published CPU mirror for ordinary MHA.
    # Its scheduler therefore receives the context bound, not a live CPU max.
    # Exercise the unchanged reference dispatch: a live-max substitution can
    # alter automatic SplitKV rounding even when the metadata tables are
    # correct.
    replay_args = {}
    replay_ref = scope["FlashAttentionBackend"]()
    replay_ref.__dict__.update(dict(use_sliding_window_kv_pool=False,
        needs_cpu_seq_lens=False, _capture_unified_verify_metadata=lambda b: False,
        _apply_cuda_graph_metadata=lambda **kw: replay_args.update(kw)))
    replay_batch = NS(batch_size=1, req_pool_indices=torch.tensor([0]),
        seq_lens=torch.tensor([513]), seq_lens_cpu=torch.tensor([513]),
        encoder_lens=None, forward_mode=scope["ForwardMode"].DECODE,
        spec_info=None, ragged_verify_layout=None, iteration_ids=None)
    replay_ref._init_full_cg_decode_metadata(replay_batch, False)
    assert replay_args["seq_lens_cpu"] is None, "pin ordinary FA3 replay unexpectedly uses CPU lengths"
    if gpu:
        # The kernels the backend selects for fa_impl_ver 3:
        # flash_attention_v3's wrappers over the sgl-fa3 wheel (the default,
        # SGLANG_USE_SGL_FA3_KERNEL), the source the native package builds,
        # and the wheel's get_scheduler_metadata.
        from sgl_fa3 import get_scheduler_metadata
        from sglang.kernels.ops.attention.flash_attention_v3 import (
            flash_attn_varlen_func, flash_attn_with_kvcache)
        assert importlib.metadata.version("sgl-fa3") == "0.1.0", "not the pinned FA3 wheel"
    device = "cuda" if gpu else "cpu"
    cases = []
    for page in (1, 16, 64, 128):
        for lengths, queries in (([1], [1]), ([17, 65], [17, 65]), ([65, 129], [3, 7]),
                                 ([17, 65], [1, 1]), ([1025], [1]), ([8193], [1])):
            for tp in (1, 2):
                cases.append(dict(page_size=page, lengths=lengths, queries=queries,
                                  decode=all(q == 1 for q in queries), heads=24 // tp, kv_heads=4 // tp,
                                  head_dim=256, deterministic=False))
    for mode in ("draft_decode", "verify", "draft_extend"):
        for tp in (1, 2):
            for lengths, queries in (([17, 65], [4, 4]), ([1025], [4])):
                if mode == "draft_decode": queries = [1] * len(lengths)
                cases.append(dict(page_size=1, lengths=lengths, queries=queries,
                    decode=mode == "draft_decode", mode=mode, heads=24 // tp,
                    kv_heads=4 // tp, head_dim=256, deterministic=False))
    if gpu:
        cases += [dict(case, deterministic=True) for case in cases]
        cases += [dict(cases[6], window=31), dict(cases[6], softcap=20.0)]
    if selected_tp is not None:
        cases = [case for case in cases if case["heads"] == 24 // selected_tp]
    proc = subprocess.Popen([sys.argv[1]] + ([manifest] if gpu else []), stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE, text=True)
    exact = 0
    try:
        for index, case in enumerate(cases):
            lens, qs, page = case["lengths"], case["queries"], case["page_size"]
            bs, max_k = len(lens), max(lens)
            width = (max_k + page - 1) // page
            table = torch.zeros((bs, max_k), dtype=torch.int32, device=device)
            for row, length in enumerate(lens):
                table[row, :length] = torch.arange((1 + row * width) * page,
                    (1 + row * width) * page + length, device=device, dtype=torch.int32)
            b = NS(batch_size=bs, seq_lens=torch.tensor(lens, dtype=torch.int64, device=device),
                   seq_lens_cpu=torch.tensor(lens), req_pool_indices=torch.arange(bs, device=device),
                   forward_mode=scope["ForwardMode"](2 if case["decode"] else 1), spec_info=None, encoder_lens=None,
                   extend_seq_lens=torch.tensor(qs, dtype=torch.int32, device=device),
                   extend_seq_lens_cpu=qs, extend_prefix_lens_cpu=[l-q for l,q in zip(lens,qs)])
            mode = case.get("mode")
            if mode:
                b.ragged_verify_layout = None
                b.spec_info = NS(ragged_verify_layout=None)
                if mode == "draft_decode":
                    b.seq_lens -= 2
                    b.seq_lens_cpu -= 2
                elif mode == "verify":
                    b.forward_mode = scope["ForwardMode"].TARGET_VERIFY
                    b.seq_lens -= 4
                    b.seq_lens_cpu -= 4
                else:
                    b.forward_mode = scope["ForwardMode"].DRAFT_EXTEND_V2
            ref = scope["FlashAttentionBackend"]()
            ref.__dict__.update(dict(max_context_len=max_k, device=device, page_size=page,
                req_to_token_pool=NS(req_to_token=table), req_to_token=table,
                is_prefill_aware_swa=False, has_swa=False, local_attn_builder=None,
                is_encoder_decoder=False, runner_ids=NS(is_translating=False),
                use_sliding_window_kv_pool=False, _kv_shard_pool=None, use_mla=False,
                _disable_scheduler_metadata_precompute=False, _get_scheduler_metadata=None,
                num_attention_heads=case["heads"], num_kv_heads=case["kv_heads"], head_dim=256,
                kv_cache_dtype=torch.bfloat16, kv_cache_dtype_str="auto", kv_cache_is_mxfp8=False,
                has_softcap=case.get("softcap", 0) > 0, num_splits=int(case["deterministic"]),
                decode_num_splits=int(case["deterministic"]), topk=1 if mode else 0,
                speculative_step_id=1, speculative_num_draft_tokens=4, fa_skip_kv_cache=False,
                fa_impl_ver=3, _decode_uses_static_max_seqlen_k=False,
                # __init__ upgrades FA3 to FA4 only above head_dim 256.
                fa3_upgrades_to_fa4=False,
                _maybe_init_local_attn_metadata=lambda *a: None))
            if gpu:
                ref._get_scheduler_metadata = get_scheduler_metadata
                ref._fa_kernels = {3: (flash_attn_varlen_func, flash_attn_with_kvcache)}
            ref.init_forward_metadata(b)
            m = ref.forward_metadata
            expected = dict(lengths=m.cache_seqlens_int32.tolist(), cu_q=m.cu_seqlens_q.tolist(),
                            cu_k=m.cu_seqlens_k.tolist(), pages=m.page_table.flatten().tolist(),
                            page_shape=list(m.page_table.shape), max_q=m.max_seq_len_q, max_k=m.max_seq_len_k)
            if gpu:
                generator = torch.Generator().manual_seed(731 + index)
                q = torch.randn((sum(qs), case["heads"], 256), generator=generator).bfloat16()
                k = torch.randn(((bs * width + 1) * page, case["kv_heads"], 256), generator=generator).bfloat16()
                v = torch.randn(k.shape, generator=generator).bfloat16()
                for name, tensor in (("q",q), ("k",k), ("v",v)):
                    path = Path(scratch) / f"fa3-{name}.bin"
                    path.write_bytes(tensor.view(torch.uint16).numpy().tobytes())
                    case[name] = str(path)
                case["output"] = str(Path(scratch) / "fa3-output.bin")
                key, value = k.to(device), v.to(device)
                ref.kv_layers = NS(read=lambda _: NS(kv=lambda: (key, value)))
                layer = NS(layer_id=0, tp_q_head_num=case["heads"], tp_k_head_num=case["kv_heads"],
                    tp_v_head_num=case["kv_heads"], head_dim=256, v_head_dim=256, scaling=256**-.5,
                    is_cross_attention=False, attn_type=0, sliding_window_size=case.get("window", -1),
                    logit_cap=case.get("softcap", 0.0), k_scale=None, v_scale=None)
                method = ref.forward_decode if case["decode"] else ref.forward_extend
                wanted = method(q.to(device), None, None, layer, b, save_kv_cache=False).cpu()
            proc.stdin.write(json.dumps(case) + "\n"); proc.stdin.flush()
            line = proc.stdout.readline()
            if not line: raise RuntimeError(f"native exited on case {index}: {case}")
            actual = json.loads(line)
            # Entries past each sequence's live pages are unused pool padding.
            for row, length in enumerate(lens):
                for col in range((length + page - 1)//page, width):
                    expected["pages"][row * width + col] = actual["pages"][row * width + col]
            assert actual == expected, (index, actual, expected)
            if gpu:
                actual_tensor = torch.frombuffer(bytearray(Path(case["output"]).read_bytes()), dtype=torch.bfloat16).view_as(wanted)
                assert torch.equal(actual_tensor, wanted), (index, (actual_tensor.float()-wanted.float()).abs().max().item())
                exact += 1
        proc.stdin.close()
        assert proc.wait() == 0
    finally:
        if proc.poll() is None:
            proc.terminate(); proc.wait()
    print(json.dumps(dict(upstream=PIN, cases=len(cases), exact_outputs=exact, gpu=gpu, tp_size=selected_tp,
                          graph_cases=sum(c["decode"] for c in cases) if gpu else 0)))

if __name__ == "__main__":
    main()
