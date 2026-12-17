"""SGLang's unchanged draft components and QK norm/RoPE; changed-input graphs."""
import ast
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from typing import Optional, Tuple


def main():
    source = os.environ.get("QVAC_GRID_TEST_UPSTREAM_SOURCE")
    venv = os.environ.get("QVAC_GRID_TEST_UPSTREAM_VENV")
    python = str(Path(venv, "bin/python")) if venv else None
    manifest = os.environ.get("QVAC_GRID_TEST_DFLASH_MANIFEST")
    if not all((source, python, manifest, os.environ.get("TMPDIR"))):
        print("QVAC_GRID_TEST_SKIPPED: upstream source/venv/DFLASH manifest/TMPDIR required")
        return 77
    if not Path(source).is_dir() or not Path(manifest).is_file() or not Path(python).is_file():
        print("QVAC_GRID_TEST_SKIPPED: target inputs absent")
        return 77
    if Path(sys.prefix).resolve() != Path(venv).resolve():
        return subprocess.run([python, __file__, *sys.argv[1:]]).returncode
    import torch
    from safetensors.torch import save_file
    if not torch.cuda.is_available():
        print("QVAC_GRID_TEST_SKIPPED: CUDA required")
        return 77
    sys.path.insert(0, str(Path(source) / "python"))
    for path, sha in [
        ("srt/models/dflash.py", "c7185b4fa1db2a97aa89d1c7df6f2d259c1d18bc8e3e02e906929103960410cc"),
        ("kernels/ops/speculative/dflash.py", "d9708b44e7b03ad3fcf4a48f69387b1bedfad9565c6c10d5fd4ce8b7ec4adb7d"),
        ("kernels/ops/sampling/topk.py", "9e5fa0c516f4e4cc8841e71b69208d5dbed557e440911626eb2a25a104a82fa8"),
        ("kernels/ops/attention/table_qk_norm_rope.py", "1d66821d2fee165f3fdedc81927e0953b8e1dafef1969885b21e666684b7a83f"),
        ("kernels/ops/attention/rope.py", "b31159b6ba527971a63ef5d59e4a42edae7a60dd1e7256fcd373c136e095b74a"),
    ]:
        file = Path(source) / "python/sglang" / path
        if not file.is_file():
            print(f"QVAC_GRID_TEST_SKIPPED: missing target {path}")
            return 77
        assert hashlib.sha256(file.read_bytes()).hexdigest() == sha
    from sglang.kernels.ops.speculative.dflash import dflash_grouped_conv, selector_walk_triton
    from sglang.kernels.ops.sampling.topk import radix_topk
    from sglang.kernels.ops.attention.table_qk_norm_rope import table_qk_norm_rope_
    model = Path(source) / "python/sglang/srt/models/dflash.py"
    nodes = [n for n in ast.parse(model.read_text()).body if isinstance(n, ast.FunctionDef) and n.name == "_score_edges"]
    assert len(nodes) == 1
    ns = dict(torch=torch, get_compiler_backend=lambda: "inductor",
              _RANK_IDENTICAL_COMPILE_OPTIONS=None, _is_npu=False)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(model), "exec"), ns)
    candidate_nodes = [n for n in ast.parse(model.read_text()).body if isinstance(n, ast.FunctionDef)
                       and n.name in ("_project_candidate_logits", "candidate_topk")]
    assert len(candidate_nodes) == 2
    candidate_ns = dict(torch=torch, nn=torch.nn, Optional=Optional, Tuple=Tuple,
        radix_topk=radix_topk, should_apply_lm_head_quant_method=lambda head, method: head.quantized,
        is_dense_head_weight=lambda w: w is not None and w.ndim == 2 and
            w.dtype in (torch.bfloat16, torch.float16, torch.float32),
        get_bf16_gemm_backend=lambda: SimpleNamespace(is_cutedsl=lambda: False, is_gemv=lambda: False))
    exec(compile(ast.Module(body=candidate_nodes, type_ignores=[]), str(model), "exec"), candidate_ns)
    model_node = next(n for n in ast.parse(model.read_text()).body
                      if isinstance(n, ast.ClassDef) and n.name == "DFlash2DraftModel")
    transform = next(n for n in model_node.body if isinstance(n, ast.FunctionDef)
                     and n.name == "_transform_unary_logits")
    exec(compile(ast.Module(body=[transform], type_ignores=[]), str(model), "exec"), candidate_ns)
    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(999)
    rand = lambda *shape, dtype=torch.bfloat16: torch.randn(*shape, device="cuda", dtype=dtype) * .1
    with tempfile.TemporaryDirectory(prefix="dflash-components-") as directory:
        count = 0

        def save(name, metadata, values):
            nonlocal count
            values["metadata"] = torch.tensor(metadata, dtype=torch.int64)
            save_file({k: v.cpu().contiguous() for k, v in values.items()}, str(Path(directory) / (name + ".safetensors")))
            count += 1

        if "--table-rope-only" in sys.argv:
            # Fused QKV rows, including TP-local head shapes, noncontiguous rows,
            # MRoPE and both launch policies. Compare V too: it must be untouched.
            for rows, nq, nk, dim, padding in [(0, 4, 2, 64, 0), (1, 4, 2, 64, 17),
                    (8, 24, 4, 256, 0), (64, 12, 2, 256, 23), (96, 24, 4, 128, 0)]:
                for match in (False, True):
                    for mrope in (False, True):
                        for dtype in (torch.float32, torch.bfloat16):
                            values = {}
                            for v in range(2):
                                width = (nq + 2 * nk) * dim
                                storage = rand(rows, width + padding)
                                qkv = storage[:, :width]
                                original = qkv.clone()
                                positions = torch.randint(0, 8192, ((3, rows) if mrope else (rows,)),
                                    device="cuda", dtype=torch.int64 if v == 0 else torch.int32)
                                # Keep position dtype fixed through a graph replay;
                                # alternate fixture families instead of the two inputs.
                                positions = positions.to(torch.int32 if padding else torch.int64)
                                table = rand(8192, dim, dtype=dtype)
                                qw, kw = rand(dim), rand(dim)
                                axes = torch.arange(dim // 2, device="cuda") % 3
                                table_qk_norm_rope_(qkv, positions, qw, kw, table, nq, nk, dim,
                                    1e-6, match_cuda=match, axis_map=axes if mrope else None)
                                values.update({f"v{v}.{name}": x for name, x in dict(input=original,
                                    output=qkv, positions=positions, table=table, qw=qw, kw=kw, axes=axes).items()})
                            save(f"table-rope-{rows}-{dim}-{padding}-{match}-{mrope}-{dtype}",
                                 [6, nq, nk, dim, padding, int(match), int(mrope)], values)
        elif "--rope-only" in sys.argv:
            from sglang.kernels.ops.attention.rope import apply_rope_inplace
            for dim in (32, 64, 128, 256, 512):
                for neox in (False, True):
                    for rows in (0, 1, 64):
                        values = {}
                        for version in range(2):
                            # Both whole-head and partial-rotary views; all
                            # untouched columns are part of the comparison.
                            padding = 0 if rows == 1 else 32
                            q = rand(rows, 4, dim + padding)
                            k = rand(rows, 2, dim + padding)
                            table = rand(512, dim, dtype=torch.float32)
                            positions = torch.randint(0, 512, (rows,), device="cuda",
                                dtype=torch.int32 if rows == 64 else torch.int64)
                            original_q, original_k = q.clone(), k.clone()
                            if rows:
                                apply_rope_inplace(q[..., :dim], k[..., :dim], table, positions, is_neox=neox)
                            values.update({f"v{version}.{name}": value for name, value in
                                dict(q=original_q, k=original_k, qo=q, ko=k, table=table, positions=positions).items()})
                        save(f"rope-{dim}-{neox}-{rows}", [7, dim, int(neox)], values)
        else:
            # Both launch-policy sides, partial rows/blocks, non-power-of-two blocks,
            # multiple channel tiles and the strided side-1 projection view.
            for tokens, hidden, block, taps, group in [
                (1, 96, 1, 1, 8), (7, 96, 3, 3, 8), (32, 128, 16, 4, 16),
                (255, 1152, 16, 4, 16), (256, 1152, 16, 4, 16), (384, 5120, 16, 4, 16),
            ]:
                for dtype in (torch.bfloat16, torch.float32):
                    values = {}
                    for v in range(2):
                        h = rand(tokens, hidden, dtype=dtype)
                        d = rand(tokens, 2, taps, hidden // group, dtype=dtype)[:, 1]
                        b = rand(taps, hidden, dtype=dtype)
                        out = dflash_grouped_conv(h, d, b, block, group, taps)
                        values.update({f"v{v}.{k}": x for k, x in dict(hidden=h, delta=d, base=b, output=out).items()})
                    save(f"conv-{tokens}-{hidden}-{dtype}", [0, block, taps, group], values)
            for batch, slots, k in [(1, 1, 1), (1, 15, 8), (8, 7, 16), (8, 15, 64)]:
                values = {}
                for v in range(2):
                    ids = torch.randint(0, 1000, (batch, slots, k), device="cuda")
                    scores = rand(batch, slots, k, k, dtype=torch.float32)
                    uniforms = torch.rand(batch, slots, device="cuda")
                    temps = torch.linspace(.1, 1.5, batch, device="cuda")
                    greedy = (torch.arange(batch, device="cuda") + v) % 2 == 0
                    # Tie/NaN precedence and edge uniforms are part of
                    # the reference walk.
                    if v == 0:
                        scores[0].zero_()
                        if k > 1:
                            scores[0, 0, 0, 1] = float("nan")
                    else:
                        uniforms[:, 0] = 0
                        uniforms[:, -1] = 1
                    tokens, q = selector_walk_triton(candidate_ids=ids, scores=scores, uniforms=uniforms,
                                                    temperatures=temps, greedy_mask=greedy)
                    values.update({f"v{v}.{name}": x for name, x in dict(ids=ids, scores=scores,
                        uniforms=uniforms, temperatures=temps, greedy=greedy, tokens=tokens, q=q).items()})
                save(f"walk-{batch}-{slots}-{k}", [1], values)
            for batch, slots, k, rank, width in [
                (1, 1, 4, 8, 128), (1, 15, 8, 16, 128), (8, 15, 16, 32, 128),
                (1, 7, 16, 256, 5120), (8, 7, 16, 256, 5120),
            ]:
                values = {}
                for v in range(2):
                    hidden = rand(batch, slots, width)
                    ids = torch.randint(0, 257, (batch, slots, k), device="cuda")
                    unary = rand(batch, slots, k, dtype=torch.float32)
                    anchors = torch.randint(0, 257, (batch,), device="cuda")
                    a, b, proj = rand(257, rank), rand(257, rank), rand(rank, width)
                    projected = torch.nn.functional.linear(hidden, proj)
                    for tensor in (ids, unary, projected):
                        torch._dynamo.mark_static(tensor, 1)
                        torch._dynamo.mark_static(tensor, 2)
                    scores = ns["_score_edges"](predecessor_table=a, successor_table=b, candidate_ids=ids,
                        unary_logits=unary, hidden=projected, anchor_token_ids=anchors, top_k=k)
                    values.update({f"v{v}.{name}": x for name, x in dict(hidden=hidden, ids=ids, unary=unary,
                        anchors=anchors, scores=scores, **{"selector.predecessor_codebook": a,
                        "selector.successor_codebook": b, "selector.hidden_projection.weight": proj}).items()})
                save(f"lattice-{batch}-{slots}-{k}", [2, 257, rank], values)
            for tokens, hidden, block, taps, group in [
                (32, 128, 16, 4, 16), (384, 512, 16, 4, 16),
                (8, 5120, 8, 2, 16), (64, 5120, 8, 2, 16),
            ]:
                values = {}
                for v in range(2):
                    h = rand(tokens, hidden)
                    base = rand(2, taps, hidden)
                    weight = rand(2 * taps * (hidden // group), hidden)
                    coefficients = torch.nn.functional.linear(h, weight).reshape(tokens, 2, taps, hidden // group)
                    prepared = dflash_grouped_conv(h, coefficients[:, 0], base[0], block, group, taps)
                    out = dflash_grouped_conv(prepared, coefficients[:, 1], base[1], block, group, taps)
                    values.update({f"v{v}.{name}": x for name, x in dict(hidden=h, prepared=prepared, output=out,
                        **{"conv.base_kernel": base, "conv.kernel_projection.weight": weight}).items()})
                save(f"model-conv-{tokens}-{hidden}", [3, block, taps, group], values)
            for rows, vocab, k in [(1, 96, 1), (7, 248320, 16), (56, 124160, 16), (2, 4096, 2049)]:
                for dtype in (torch.bfloat16, torch.float16, torch.float32):
                    values = {}
                    for v in range(2):
                        scores = rand(rows, vocab, dtype=dtype)
                        if v:
                            scores = (scores * 10).round()  # deterministic ties, including the cutoff
                            scores[:, -4:] = float("-inf")  # padded head tail
                        selected, ids = radix_topk(scores, k)
                        values.update({f"v{v}.{name}": x for name, x in dict(scores=scores, values=selected, ids=ids).items()})
                    save(f"radix-{rows}-{vocab}-{k}-{dtype}", [4, k], values)
            # Test the model's head projection and TP merge separately from the
            # collective transport. Both ranks' outputs are computed by the
            # reference; native replay substitutes its local shard into the
            # gathered tensor. Actual multi-process transport remains part of
            # the serving TP2 gate.
            for rows, vocab, width, k, tp in [(1, 257, 128, 16, 1), (7, 257, 128, 16, 2),
                                             (56, 248320, 128, 16, 1)]:
                for dtype in (torch.bfloat16, torch.float16, torch.float32):
                    for quantized in (False, True):
                        values = {}
                        padded = ((vocab + 63) // 64 * 64)
                        shard = padded // tp
                        candidate_ns["get_parallel"] = lambda: SimpleNamespace(tp_size=tp)
                        for v in range(2):
                            hidden = rand(rows, width, dtype=torch.float32)
                            weight = rand(padded, width, dtype=dtype)
                            # Cross-shard ties and poisoned padding must match
                            # the reference.
                            if v:
                                weight[1::2] = weight[0]
                            weight[vocab:] = 100
                            heads, projected, local = [], [], []
                            for rank in range(tp):
                                start, end = rank * shard, min((rank + 1) * shard, vocab)
                                head = SimpleNamespace(weight=weight[rank * shard:(rank + 1) * shard],
                                    tp_size=tp, org_vocab_size=vocab, quantized=quantized,
                                    shard_indices=SimpleNamespace(num_org_elements=end-start, org_vocab_start_index=start))
                                # Emulate a quant method's logical dense output to
                                # exercise the unsliceable-head path and padding
                                # mask.
                                head.quant_method = SimpleNamespace(apply=lambda layer, x, bias:
                                    torch.nn.functional.linear(x.to(layer.weight.dtype), layer.weight, bias))
                                heads.append(head)
                                projected.append(candidate_ns["_project_candidate_logits"](
                                    hidden, head, num_org=end-start, use_quant_head=quantized))
                                vals, ids = radix_topk(projected[-1], k)
                                local.append((vals.float(), ids.long() + start))
                            gathered_vals = torch.cat([item[0] for item in local], -1)
                            gathered_ids = torch.cat([item[1] for item in local], -1)
                            def gather(x, dim):
                                assert dim == -1
                                return gathered_ids if x.dtype == torch.int64 else gathered_vals
                            for rank, head in enumerate(heads):
                                head.tp_group = SimpleNamespace(all_gather=gather)
                                # A real quant method receives hidden in its input
                                # dtype; cast here exactly as the native fixture does.
                                h = hidden.to(dtype) if quantized else hidden
                                ids, vals, _ = candidate_ns["candidate_topk"](h, head, k)
                                multiplier, softcap = (1., None) if v == 0 else (-.75, 1.25)
                                unary = candidate_ns["_transform_unary_logits"](SimpleNamespace(
                                    draft_config=SimpleNamespace(output_multiplier=multiplier,
                                    final_logit_softcapping=softcap)), vals.clone())
                                p = f"v{v}.r{rank}."
                                values.update({p+name: x for name, x in dict(hidden=h, weight=head.weight,
                                    logits=projected[rank], ids=ids, unary=unary,
                                    gathered_values=gathered_vals, gathered_ids=gathered_ids).items()})
                        save(f"candidates-{rows}-{vocab}-{tp}-{dtype}-{quantized}",
                             [5, k, vocab, tp, int(quantized)], values)
        subprocess.run([sys.argv[1], manifest, directory], check=True)
        print(f"{count} T fixtures: exact eager, unchanged/changed graph replay and weight reload")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
