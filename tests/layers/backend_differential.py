"""Source-bound SGLang tiny-GEMM schedule/rounding and specialized MoE finalize oracle."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def main():
    venv = os.environ.get('QVAC_GRID_TEST_UPSTREAM_VENV')
    python = str(Path(venv, 'bin/python')) if venv else None
    artifacts = os.environ.get('QVAC_GRID_TEST_ARTIFACTS')
    source = os.environ.get('QVAC_GRID_TEST_UPSTREAM_SOURCE')
    if not python or not artifacts or not source or not os.environ.get('TMPDIR') or not os.environ.get('QVAC_GRID_KERNEL_SPECS_DIR'):
        print('QVAC_GRID_TEST_SKIPPED: upstream venv/artifacts/source/specs/TMPDIR missing')
        return 77
    cache = Path(os.environ['TMPDIR'])/'qvac-grid-target-reference-cache'
    os.environ.setdefault('SGLANG_CACHE_DIR', str(cache))
    os.environ.setdefault('SGLANG_JIT_CACHE_DIR', str(cache/'jit'))
    if Path(sys.prefix).resolve() != Path(venv).resolve():
        return subprocess.run([python, __file__, *sys.argv[1:]]).returncode
    import torch
    import sglang
    from safetensors.torch import save_file
    from sglang.kernels.ops.gemm import tiny_gemm as tiny
    from sglang.kernels.ops.gemm.bf16_fp32 import linear_bf16_fp32
    from sglang.kernels.ops.moe.moe_finalize_fuse_shared import moe_finalize_fuse_shared
    from sglang.kernels.ops.moe.moe_fused_gate import moe_fused_gate
    if not torch.cuda.is_available():
        return 77
    hashes = {}
    for rel in ['ops/gemm/tiny_gemm.py', 'ops/gemm/bf16_fp32.py', 'ops/moe/moe_finalize_fuse_shared.py',
                'jit/csrc/occupancy/cluster_probe.cuh', 'jit/csrc/gemm/tiny_gemm/simt.cuh',
                'jit/csrc/gemm/tiny_gemm/mma.cuh', 'jit/csrc/moe/moe_finalize_fuse_shared.cuh',
                'ops/moe/moe_fused_gate.py', 'ops/moe/moe_route_warp.py', 'jit/csrc/moe/route_warp.cuh',
                'ops/mamba/causal_conv1d_triton.py', 'ops/attention/triton_gdn_fused_proj.py',
                'ops/attention/fla/chunk_o.py',
                'ops/attention/linear/fused_sigmoid_gating_recurrent.py',
                'ops/mamba/qwen4_short_conv.py']:
        path = Path('kernels') / rel
        digest = hashlib.sha256((Path(sglang.__file__).parent/path).read_bytes()).hexdigest()
        assert hashlib.sha256((Path(source)/'python/sglang'/path).read_bytes()).hexdigest() == digest
        hashes[str(path)] = digest
    print(json.dumps(dict(source_sha256=hashes)), flush=True)
    torch.manual_seed(813)
    cases, tensors = [], {}
    def save(name, **values):
        tensors.update({name + '.' + k: v.cpu().contiguous() for k, v in values.items()})
    if sys.argv[2] == 'gdn_verify':
        from sglang.kernels.ops.attention.linear import fused_sigmoid_gating_recurrent as recurrent
        for heads, value_heads, dim in [(1, 1, 64), (2, 6, 128)]:
            for rows in (1, 3):
                for width in (1, 4, 8):
                    for tree in (False, True):
                        name = str(len(cases))
                        slots, pitch = 2*rows+3, width+3
                        total = rows*width+2  # unused graph tail must be zeroed
                        qshape = (1, total, heads, dim)
                        k = torch.randn(qshape, device='cuda', dtype=torch.bfloat16)
                        v = torch.randn(1, total, value_heads, dim, device='cuda', dtype=torch.bfloat16)
                        a, b = [torch.randn(total, value_heads, device='cuda', dtype=torch.bfloat16) for _ in range(2)]
                        a_log, dt_bias = [torch.randn(value_heads, device='cuda') for _ in range(2)]
                        storage = torch.randn(slots, 2, value_heads, dim, dim, device='cuda')
                        state = storage[:, 0]
                        indices = torch.arange(rows, device='cuda', dtype=torch.int32)*2+1
                        inter_indices = indices.flip(0).contiguous()
                        cu = torch.arange(rows+1, device='cuda', dtype=torch.int32)*width
                        # One padding request has zero length and no recurrent ownership.
                        cu = torch.cat([cu, cu[-1:]])
                        indices = torch.cat([indices, indices.new_tensor([-1])])
                        inter_indices = torch.cat([inter_indices, inter_indices.new_tensor([-1])])
                        parents = torch.zeros(rows+1, width, device='cuda', dtype=torch.int32)
                        if width > 2:
                            parents[:, 2:] = torch.arange(width-2, device='cuda')//2
                        pdl = bool(tree)
                        recurrent.is_arch_support_pdl = lambda: pdl
                        cases.append(dict(name=name, kind='gdn_verify', package='qwen3_5',
                                          width=width, tree=tree, pdl=pdl))
                        save(name, k=k, v=v, a=a, b=b, a_log=a_log, dt_bias=dt_bias,
                             state=state, indices=indices, inter_indices=inter_indices, cu=cu, parents=parents)
                        for i in range(3):
                            q = torch.randn(qshape, device='cuda', dtype=torch.bfloat16)
                            windows = torch.full((slots, pitch, value_heads, dim, dim), 42., device='cuda')
                            expected = recurrent.fused_sigmoid_gating_delta_rule_update(
                                a_log, a, dt_bias, 1., 20., q, k, v, b, state, indices,
                                use_qk_l2norm_in_kernel=True, cu_seqlens=cu,
                                disable_state_update=True,
                                intermediate_states_buffer=windows[:, :width],
                                intermediate_state_indices=inter_indices, cache_steps=width,
                                retrieve_parent_token=parents if tree else None)
                            save(name + '.' + str(i), x=q, expected=expected, state=state, windows=windows)
    elif sys.argv[2] == 'ple_varlen':
        from sglang.kernels.ops.mamba.qwen4_short_conv import fused_qwen4_varlen_conv
        for channels in (17, 128, 10240):
            for lengths in ([1], [3, 0, 17], [17, 65, 5]):
                for dtype in (torch.bfloat16, torch.float32):
                    for dilation, kernel_size in ((1, 3), (3, 4)):
                        for track in (False, True):
                            name = str(len(cases))
                            total, rows = sum(lengths), len(lengths)
                            cu = torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()], device='cuda')
                            requests = torch.repeat_interleave(torch.arange(rows, device='cuda'),
                                torch.tensor(lengths, device='cuda'))
                            offsets = torch.arange(total, device='cuda') - cu[requests]
                            # Include a zero-length dummy row; replay changes the
                            # physical slots independently of request order.
                            slots = torch.tensor([i+1 if n else 0 for i, n in enumerate(lengths)], device='cuda')
                            ts = torch.tensor([rows+i+1 if n else 0 for i, n in enumerate(lengths)], device='cuda')
                            to = torch.tensor([n//2 for n in lengths], device='cuda')
                            state = torch.randn(2*rows+2, channels, (kernel_size-1)*dilation,
                                                device='cuda', dtype=dtype)
                            weight = torch.randn(channels, 1, kernel_size, device='cuda', dtype=torch.bfloat16)
                            cases.append(dict(name=name, kind='ple_varlen', package='qwen4_exp',
                                              dilation=dilation, track=track))
                            save(name, weight=weight, state=state, cu=cu, slots=slots,
                                 requests=requests, offsets=offsets, track_slots=ts, track_offsets=to)
                            for i in range(3):
                                slots = torch.tensor([(rows-r if i % 2 else r+1) if n else 0
                                    for r, n in enumerate(lengths)], device='cuda')
                                ts = torch.tensor([(2*rows-r if i % 2 else rows+r+1) if n else 0
                                    for r, n in enumerate(lengths)], device='cuda')
                                to = torch.tensor([n//(i+1) for n in lengths], device='cuda')
                                x = torch.randn(total, channels, device='cuda', dtype=torch.bfloat16)
                                result_state = state.clone()
                                expected = fused_qwen4_varlen_conv(x, weight, result_state,
                                    slots, cu, requests, offsets, dilation,
                                    track_indices=ts if track else None, track_offsets=to if track else None)
                                save(name+'.'+str(i), x=x, expected=expected, state=result_state,
                                     slots=slots, track_slots=ts, track_offsets=to)
    elif sys.argv[2] == 'verify_plan':
        import flashinfer
        from sglang.srt.layers.attention.flashinfer_backend import _verify_plan_uniform_q_len
        from sglang.srt.speculative.spec_info import SpecInputType
        from types import SimpleNamespace as NS
        for width in (1, 2, 3, 4, 8):
            for rows in (1, 4):
                name = str(len(cases))
                qo = torch.arange(rows + 1, dtype=torch.int32) * width
                lengths = [31 + width + r*11 for r in range(rows)]
                kv = torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()], dtype=torch.int32)
                ids = torch.arange(kv[-1].item(), device='cuda', dtype=torch.int32)
                last = torch.ones(rows, device='cuda', dtype=torch.int32)
                kc, vc = [(torch.randn(ids.numel(), 1, 4, 256, device='cuda')*.1).to(
                    torch.bfloat16) for _ in range(2)]
                workspace = torch.empty(384*1024*1024, device='cuda', dtype=torch.uint8)
                wrapper = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
                    workspace, 'NHD', use_cuda_graph=True,
                    qo_indptr_buf=qo.cuda(), paged_kv_indptr_buf=kv.cuda(),
                    paged_kv_indices_buf=ids, paged_kv_last_page_len_buf=last,
                    backend='fa2')
                hint = _verify_plan_uniform_q_len(NS(
                    spec_input_type=SpecInputType.EAGLE_VERIFY, num_tokens_per_req=width))
                wrapper.plan(qo, kv, ids, last, 24, 4, 256, 1, causal=True,
                    q_data_type=torch.bfloat16, kv_data_type=kc.dtype, uniform_q_len=hint)
                cases.append(dict(name=name, kind='verify_plan', package='qwen3_5'))
                save(name, qo=qo, kv=kv, last=last, k=kc, v=vc)
                for i in range(3):
                    q = torch.randn(rows*width, 24, 256, device='cuda', dtype=torch.bfloat16)
                    expected = wrapper.run(q, (kc, vc))
                    save(name + '.' + str(i), x=q, expected=expected)
    elif sys.argv[2] in ('chunk_output', 'chunk_scatter'):
        from sglang.kernels.ops.attention.fla.chunk_o import chunk_fwd_o
        from sglang.kernels.ops.attention.fla.index import prepare_chunk_indices
        for heads, value_heads in [(1, 1), (4, 8), (16, 48)]:
            for lengths in ([1], [17], [65], [5, 70, 17]):
                for value_dim in (64, 128):
                    name = str(len(cases))
                    total = sum(lengths)
                    bt = min(64, max(16, 2**(total-1).bit_length()))
                    cu = torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()], device='cuda', dtype=torch.int32)
                    indices = prepare_chunk_indices(cu, bt)
                    chunks = sum((n+63)//64 for n in lengths)
                    k = torch.randn(1, total, heads, 128, device='cuda', dtype=torch.bfloat16)
                    v = torch.randn(1, total, value_heads, value_dim, device='cuda', dtype=torch.bfloat16)
                    h = torch.randn(1, chunks, value_heads, value_dim, 128, device='cuda', dtype=torch.bfloat16)
                    g = -torch.rand(1, total, value_heads, device='cuda')
                    scatter = sys.argv[2] == 'chunk_scatter'
                    cases.append(dict(name=name, kind=sys.argv[2], package='qwen3_5', bt=bt))
                    save(name, k=k, v=v, h=h, g=g, cu=cu, indices=indices)
                    for i in range(3):
                        q = torch.randn_like(k)
                        extra = {}
                        if scatter:
                            # Noncontiguous logical rows, changed device maps and
                            # untouched sentinels test the captured scatter itself.
                            row_map = (torch.randperm(total, device='cuda') * 2 + 1).to(
                                torch.int32 if value_dim == 64 else torch.int64)
                            output = torch.full((1, total*2+3, value_heads, value_dim),
                                                42, dtype=v.dtype, device='cuda')
                            extra = dict(out=output, output_indices=row_map)
                            save(name + '.' + str(i), row_map=row_map)
                        expected = chunk_fwd_o(q, k, v, h, g, cu_seqlens=cu,
                                               chunk_indices=indices, **extra)
                        save(name + '.' + str(i), x=q, expected=expected)
    elif sys.argv[2] == 'qkv_split':
        from sglang.kernels.ops.attention.triton_gdn_fused_proj import fused_qkv_split_gdn_prefill
        for h, hv, k, v in [(1, 1, 64, 64), (4, 8, 128, 128), (8, 24, 128, 128)]:
            for dtype in (torch.float32, torch.float16, torch.bfloat16):
                for m in (0, 1, 17):
                    for strided in (False, True):
                        name = str(len(cases))
                        cases.append(dict(name=name, kind='qkv_split', package='qwen3_5',
                            heads=h, value_heads=hv, key_dim=k, value_dim=v, strided=strided))
                        for i in range(3):
                            x = torch.randn(m, 2*h*k+hv*v, device='cuda', dtype=dtype)
                            if strided:
                                padded = torch.empty(m, x.shape[1]*2, device='cuda', dtype=dtype)
                                view = padded[:, ::2]; view.copy_(x); x = view
                            q, key, value = fused_qkv_split_gdn_prefill(x, h, h, hv, k, k, v)
                            save(name + '.' + str(i), x=x, expected=q, k=key, v=value)
    elif sys.argv[2] == 'convolution':
        from sglang.kernels.ops.mamba.causal_conv1d_triton import causal_conv1d_fn, causal_conv1d_update
        for width in (2, 3, 4):
            for channels in (128, 512):
                for length in (1, 5, 17):
                    for verify in (False, True):
                        name = str(len(cases))
                        cases.append(dict(name=name, kind='convolution', package='qwen3_5',
                                          length=length, verify=verify))
                        state = torch.randn(5, channels, width-1, device='cuda', dtype=torch.bfloat16)
                        weight = torch.randn(channels, width, device='cuda', dtype=torch.bfloat16)
                        indices = torch.tensor([1, 3], dtype=torch.int32, device='cuda')
                        cu = torch.tensor([0, length, 2*length], dtype=torch.int32, device='cuda')
                        initial = torch.tensor([False, True], device='cuda')
                        save(name, state=state, weight=weight, indices=indices, cu=cu, initial=initial)
                        for i in range(3):
                            x = torch.randn(2*length, channels, device='cuda', dtype=torch.bfloat16)
                            updated = state.clone()
                            if verify:
                                windows = torch.zeros(5, length, channels, width-1, device='cuda', dtype=torch.bfloat16)
                                out = causal_conv1d_update(x.view(2, length, channels).transpose(1, 2),
                                    updated, weight, activation='silu', conv_state_indices=indices,
                                    intermediate_conv_window=windows, intermediate_state_indices=indices)
                                out = out.transpose(1, 2).reshape(2*length, channels)
                                save(name + '.' + str(i), x=x, expected=out, state=updated, windows=windows)
                            else:
                                out = causal_conv1d_fn(x.transpose(0, 1), weight, bias=None,
                                    seq_lens_cpu=[length, length], activation='silu',
                                    conv_states=updated, cache_indices=indices,
                                    has_initial_state=initial, query_start_loc=cu)
                                save(name + '.' + str(i), x=x, expected=out.transpose(0, 1), state=updated)
    elif sys.argv[2] == 'tiny':
        profile = json.loads((Path(__file__).resolve().parents[2]/'kernels/specs/targets/production.json').read_text())
        for s, shape in enumerate(profile['tiny_gemm_shapes']):
            n, k = shape['n'], shape['k']
            dtype = torch.float32 if shape['out_dtype'] == 'fp32_t' else torch.bfloat16
            w = torch.randn(n, k, device='cuda', dtype=torch.bfloat16)
            save(str(s), weight=w)
            simt = tiny._simt_schedule(n, k)
            threshold = tiny._mma_min_m(n, k, w.dtype)
            mma = tiny._mma_schedule(n, k) if tiny._supports_mma(n, k, w.dtype) and threshold < 1 << 30 else None
            rows = sorted({0, 1, 2, 3, 16, 17, 65, *([threshold-1, threshold] if threshold < 1 << 30 else [])})
            for m in rows:
                name = str(len(cases))
                cases.append(dict(name=name, kind='tiny', package=shape['packages'][0], weight=str(s)+'.weight',
                    mma_min_m=threshold, simt_schedule='simt_'+'_'.join(map(str, simt)),
                    mma_schedule='mma_'+'_'.join(map(str, mma)) if mma else ''))
                for i in range(3):
                    x = torch.randn(m, k, device='cuda', dtype=torch.bfloat16)
                    expected = tiny.tiny_gemm_bf16(x, w, out_dtype=dtype)
                    values = dict(x=x, expected=expected)
                    if dtype == torch.float32:
                        values['gate_expected'] = expected if m <= 16 else linear_bf16_fp32(x, w)
                    save(name + '.' + str(i), **values)
    elif sys.argv[2] == 'route':
        profile = json.loads((Path(__file__).resolve().parents[2]/'kernels/specs/targets/production.json').read_text())
        for shape in profile['route_warp_shapes']:
            # Sqrtsoftplus/token-bias has its own eager/graph differential.
            if shape['scoring'] == 'sqrtsoftplus':
                continue
            e, k, scoring = shape['experts'], shape['routed_top_k'], shape['scoring']
            for dtype in (torch.float32, torch.bfloat16):
                for bias_dtype in ([None] if scoring == 'softmax' else [None, torch.float32, torch.bfloat16]):
                    for shared in ([0] if scoring == 'softmax' else [0, 1]):
                        for renorm in (False, True):
                            for m in (0, 1, 7, 33, 128):
                                name = str(len(cases))
                                bias = torch.randn(e, device='cuda', dtype=bias_dtype) if bias_dtype else None
                                live = m//2 if scoring == 'sigmoid' and m == 7 else None
                                cases.append(dict(name=name, kind='route', package=shape['packages'][0],
                                    top_k=k+shared, scoring=scoring, shared_slots=shared,
                                    renorm=renorm, scale=1.5 if scoring == 'sigmoid' else 1.0,
                                    bias=bias is not None, live=live))
                                if bias is not None: save(name, bias=bias)
                                for i in range(3):
                                    x = torch.randn(m, e, device='cuda', dtype=dtype)
                                    if i == 2: x.zero_()  # tied choices, lowest expert ID first
                                    actual_bias = bias if bias is not None or scoring == 'softmax' else torch.zeros(e, device='cuda')
                                    weights, ids = moe_fused_gate(x, actual_bias, k+shared,
                                        scoring_func=scoring, renormalize=renorm,
                                        num_fused_shared_experts=shared, routed_scaling_factor=cases[-1]['scale'],
                                        apply_routed_scaling_factor_on_output=scoring == 'sigmoid',
                                        num_token_non_padded=torch.tensor(live, dtype=torch.int32, device='cuda') if live is not None else None)
                                    save(name + '.' + str(i), x=x, expected=weights, ids=ids)
    else:
        # Every route width; vector/shared/dtype/PDL and persistent-wave controls
        # include the existing maximum and the launch's 8192-token PDL cutoff.
        shapes = [(top_k, 1, 72, shared, dtype) for top_k in range(1, 33)
                  for shared in (False, True) for dtype in (torch.float32, torch.bfloat16)]
        shapes += [(top_k, m, h, shared, dtype) for top_k in (1, 8, 16, 32)
                   for m, h in ((0, 66), (17, 66), (33, 68), (8192, 72), (8193, 72))
                   for shared in (False, True) for dtype in (torch.float32, torch.bfloat16)]
        for top_k, m, h, has_shared, dtype in shapes:
            name = str(len(cases))
            padded = (h + 7)//8*8
            count = max(1, m*top_k)
            idx = torch.randperm(count, device='cuda', dtype=torch.int32)[:m*top_k]
            idx[::7] = -1
            weights = torch.randn(m, top_k, device='cuda', dtype=dtype)
            shared = torch.randn(m, h, device='cuda', dtype=torch.bfloat16) if has_shared else None
            save(name, indices=idx, weights=weights, **({'shared': shared} if has_shared else {}))
            cases.append(dict(name=name, kind='finalize', package='glm5_next', top_k=top_k, shared=has_shared))
            for i in range(3):
                x = torch.randn(count, padded, device='cuda', dtype=torch.bfloat16)
                if not has_shared:
                    # Without a shared row, the padded width is the output width.
                    x = x[:, :h].contiguous()
                expected = moe_finalize_fuse_shared(x, idx, weights, shared, top_k, enable_pdl=m <= 8192)
                save(name + '.' + str(i), x=x, expected=expected)
    directory = Path(tempfile.mkdtemp(prefix='target-backend-', dir=os.environ['TMPDIR']))
    try:
        replay_artifacts = Path(artifacts)
        if sys.argv[2] == 'tiny':
            # Component-only specs have no production model template. Assemble
            # their already-built artifacts into a test-only package, retaining
            # the real exporter hashes/provenance rather than inventing records.
            replay_artifacts = directory/'artifacts'
            target = replay_artifacts/'sm90'
            target.mkdir(parents=True)
            available = Path(artifacts)/'sm90'
            for package in available.iterdir():
                if (package/'manifest.json').is_file():
                    (target/package.name).symlink_to(package.resolve(), target_is_directory=True)
            template = json.loads(next(available.glob('*/manifest.json')).read_text())
            repo = Path(__file__).resolve().parents[2]
            for package in sorted({c['package'] for c in cases}):
                if (target/package/'manifest.json').exists():
                    continue
                subprocess.run([sys.executable, str(repo/'tools/aot/assemble_package.py'),
                    '--package', package, '--target', 'sm90', '--manifest-id', 'target-test-'+package,
                    '--architecture', template['architectures'][0], '--tensor-parallel-size', '1',
                    '--upstream-commit', profile['upstream_revision'],
                    '--built', str(Path(artifacts).parent/'aot/sm90'), '--output', str(target/package)], check=True)
        save_file(tensors, str(directory/'model.safetensors'))
        (directory/'model.safetensors.index.json').write_text(json.dumps({
            'weight_map': {name: 'model.safetensors' for name in tensors}}))
        (directory/'cases.json').write_text(json.dumps(cases))
        rc = subprocess.run([sys.argv[1], str(directory), str(replay_artifacts)]).returncode
    except BaseException:
        print('Retained target backend fixture:', directory, flush=True)
        raise
    if rc:
        print('Retained target backend fixture:', directory, flush=True)
    else:
        shutil.rmtree(directory)
    return rc


if __name__ == '__main__':
    sys.exit(main())
