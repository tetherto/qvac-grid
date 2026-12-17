#!/usr/bin/env python3
"""Record SGLang's Triton KDA path and its actual autotuner choices on CUDA.

Run with the read-only reference checkout on PYTHONPATH. Raw artifacts belong
in the caller's remote evidence directory. No reference source is modified.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file
sys.path.append(str(Path(__file__).resolve().parents[2] / "tools"))
from sglang_commit import SGLANG_COMMIT  # noqa: E402

PIN = SGLANG_COMMIT


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--physical-padding", type=int, default=0, help="Exercise T backend trimming and zero-restoration of MLP padding")
    p.add_argument("--decode-padding-slot", type=int, choices=(-1, 0), default=-1,
                   help="Use T ordinary MLP padding slot 0 or graph discard slot -1")
    p.add_argument("--conv-width",type=int,choices=(2,3,4),default=4)
    p.add_argument("--large-batches",action="store_true",help="Safe-gate batches through 64 sequences, including checkpoint concurrency 26")
    p.add_argument("--shape",type=int,nargs=3,action="append",metavar=("HEADS","KEY","VALUE"))
    p.add_argument("--single-token-batches",action="store_true",help="All-single-token extends used by the FlashInfer dispatcher reroute")
    p.add_argument("--upstream-revision", default=PIN)
    p.add_argument("--upstream-tree-manifest", type=Path,
                   help="Verified git ls-tree for an archived oracle")
    args = p.parse_args()
    import sglang
    source = Path(sglang.__file__).resolve().parents[2]
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/refactor_gate"))
    from reference_identity import source_identity
    identity = source_identity(source, args.upstream_revision, args.upstream_tree_manifest)
    from sglang.srt.layers.attention.linear.kernels.kda_triton import TritonKDAKernel
    from sglang.kernels.ops.attention.fla import kda, chunk_intra, chunk_intra_token_parallel
    from sglang.kernels.ops.mamba.causal_conv1d_triton import causal_conv1d_fn, causal_conv1d_update
    kernels = {
        "kda_gate_chunk_cumsum_vector_kernel": kda.kda_gate_chunk_cumsum_vector_kernel,
        "chunk_kda_fwd_kernel_inter_solve_fused": chunk_intra.chunk_kda_fwd_kernel_inter_solve_fused,
        "chunk_kda_fwd_kernel_intra_sub_chunk": chunk_intra.chunk_kda_fwd_kernel_intra_sub_chunk,
        "chunk_kda_fwd_kernel_intra_token_parallel": chunk_intra_token_parallel.chunk_kda_fwd_kernel_intra_token_parallel,
        "_recompute_w_u_fwd_kernel": kda.recompute_w_u_fwd_kernel,
        "chunk_gla_fwd_kernel_o": kda.chunk_gla_fwd_kernel_o,
    }
    def tuning():
        rows = []
        for name, kernel in kernels.items():
            while not hasattr(kernel, "cache") and hasattr(kernel, "fn"):
                kernel = kernel.fn
            for key, config in getattr(kernel, "cache", {}).items():
                # Same numeric prefix as AutotuneTable; Triton appends dtypes.
                numeric = []
                for item in key:
                    if not isinstance(item, (int, bool)):
                        break
                    numeric.append(int(item))
                rows.append(dict(kernel=name, key=numeric,
                    config=dict(config.kwargs, num_warps=config.num_warps, num_stages=config.num_stages)))
        return rows

    args.output.mkdir(parents=True, exist_ok=True)
    tensor, cases = {}, []
    kernel = TritonKDAKernel()
    # Widths, batch sizes, both gate modes, partial chunks, prefixes, and the
    # small/large grid dispatch boundary. Actual checkpoint local heads=16.
    shapes = args.shape or [(2, 64, 64), (4, 128, 128), (16, 128, 128), (2, 256, 64)]
    for H, K, V in shapes:
        batches=([[1]*n for n in (1,8,16,64)] if args.single_token_batches else
                 [[1+(i%3) for i in range(n)] for n in (1,8,16,26,64)] if args.large_batches
                 else ([1], [63,64,65], [127,129], [257]*4, [1089]))
        for lengths in batches:
            for lower in ((-5.0,-2.0) if args.large_batches else (None,-5.0)):
                index = len(cases)
                torch.manual_seed(index + 43)
                T, N = sum(lengths), len(lengths)
                width = H*(2*K+V)
                def rand(*shape, dtype=torch.bfloat16):
                    return torch.randn(*shape, device="cuda", dtype=dtype)
                qkv = rand(T, width)
                a, b = rand(1, T, H*K), rand(1, T, H)
                al = rand(H, dtype=torch.float32) * 0.1
                dt = rand(H*K, dtype=torch.float32) * 0.1
                weight = rand(width, args.conv_width, dtype=torch.float32) * 0.1
                conv = rand(N+5, args.conv_width-1, width)
                initial = rand(N+5, H, V, K, dtype=torch.float32) * 0.1
                # Fresh requests have zero recurrent states before prefill;
                # prefix hits resume the existing convolution and SSM state.
                slots = torch.arange(1, N+1, device="cuda", dtype=torch.int32)
                prefixes = [0 if i % 2 == 0 else 64 for i in range(N)]
                for i, pre in enumerate(prefixes):
                    if not pre:
                        initial[i+1].zero_()
                cu = torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()], device="cuda", dtype=torch.int32)
                conv_after, state = conv.clone(), initial.clone()
                convolved = causal_conv1d_fn(qkv.T, weight, None, activation="silu",
                    conv_states=conv_after.transpose(-1,-2),
                    has_initial_state=torch.tensor(prefixes, device="cuda") > 0,
                    cache_indices=slots, query_start_loc=cu, seq_lens_cpu=lengths).T
                q, k, v = convolved.split([H*K,H*K,H*V], dim=-1)
                q, k, v = q.reshape(1,T,H,K), k.reshape(1,T,H,K), v.reshape(1,T,H,V)
                track_idx = torch.tensor([max(0, (n-1)//64) for n in lengths], device="cuda", dtype=torch.int64)
                track = torch.zeros(N,H,V,K,device="cuda",dtype=torch.float32)
                output, chunks = kernel.extend(q=q,k=k,v=v.clone(),g=a.reshape(1,T,H,K),beta=b,
                    ssm_states=state,cache_indices=slots,query_start_loc=cu,A_log=al,dt_bias=dt,
                    lower_bound=lower,beta_is_raw=True,return_intermediate_states=True,
                    track_state=track,track_chunk_idx=track_idx)
                rows = tuning()
                if (K,V)==(128,128):
                    static = kda._get_k3_recompute_w_u_config(k, a, cu, K,V,64)
                    rows.append(dict(kernel="_recompute_w_u_fwd_kernel",key=[H,K,V,64,1],config=static))
                prefix = f"case{index}."
                tensors = dict(qkv=qkv,a=a,b=b,a_log=al,dt_bias=dt,weight=weight,
                    conv=conv,initial_state=initial,indices=slots,cu=cu,
                    output=output,chunks=chunks,state=state,conv_after=conv_after,
                    track_idx=track_idx,track=track)
                if args.physical_padding:
                    from types import SimpleNamespace
                    from sglang.srt.layers.attention.linear.kda_backend import (
                        KDAAttnBackend, KDAKernelDispatcher, LinearAttnKernelBackend)
                    from sglang.srt.layers.attention.mamba.mamba2_metadata import ForwardMetadata
                    from sglang.srt.model_executor.forward_mode import ForwardMode
                    backend = KDAAttnBackend.__new__(KDAAttnBackend)
                    backend.prefill_graph_metadata = None
                    backend.accept_lens_pool = None
                    backend.kernel_dispatcher = KDAKernelDispatcher(*[LinearAttnKernelBackend.TRITON]*3)
                    backend.forward_metadata = ForwardMetadata(query_start_loc=cu,
                        mamba_cache_indices=slots, logical_num_tokens=T)
                    pc, ps = conv.clone(), initial.clone()
                    backend.state_layer_cache = lambda _: SimpleNamespace(conv=[pc], temporal=ps)
                    layer = SimpleNamespace(layer_id=0, q_dim=H*K, k_dim=H*K, v_dim=H*V,
                        head_q_dim=K, head_k_dim=K, head_v_dim=V, conv_weights=weight,
                        bias=None, A_log=al, dt_bias=dt, lower_bound=lower)
                    forward = SimpleNamespace(forward_mode=ForwardMode.EXTEND,
                        extend_prefix_lens=torch.tensor(prefixes, device="cuda"),
                        extend_seq_lens_cpu=list(lengths))
                    padding = args.physical_padding
                    padded_output = backend.forward_extend(layer, forward,
                        torch.cat((qkv, qkv.new_full((padding, width), float("nan")))),
                        torch.cat((a, a.new_full((1,padding,H*K), float("nan"))), dim=1),
                        torch.cat((b, b.new_full((1,padding,H), float("nan"))), dim=1))
                    assert torch.equal(padded_output[:, :T], output)
                    assert torch.count_nonzero(padded_output[:, T:]) == 0
                    assert torch.equal(pc, conv_after) and torch.equal(ps, state)
                    tensors.update(padded_output=padded_output)
                # Decode and multi-token recurrence after extend. Include a
                # graph discard row or ordinary MLP reserved slot zero.
                dec_qkv=rand(N+1,width)
                dec_a,dec_b=rand(N+1,H*K),rand(1,N+1,H)
                dec_indices=torch.cat((slots,slots.new_tensor([args.decode_padding_slot])))
                dec_cu=torch.arange(N+2,device="cuda",dtype=torch.int32)
                dc, ds=conv_after.clone(),state.clone()
                dqkv=causal_conv1d_update(dec_qkv,dc.transpose(-1,-2),weight,None,
                    activation="silu",conv_state_indices=dec_indices)
                dq,dk,dv=dqkv.split([H*K,H*K,H*V],dim=-1)
                decode=kernel.decode(dq.reshape(1,N+1,H,K),dk.reshape(1,N+1,H,K),dv.reshape(1,N+1,H,V),
                    dec_a,dec_b,A_log=al,dt_bias=dt,ssm_states=ds,cache_indices=dec_indices,
                    query_start_loc=dec_cu,lower_bound=lower)
                tensors.update(dec_qkv=dec_qkv,dec_a=dec_a,dec_b=dec_b,dec_indices=dec_indices,
                    dec_cu=dec_cu,decode=decode,dec_state=ds,dec_conv=dc)
                if lower is None:
                    ps=state.clone()
                    packed=kernel.packed_decode(dqkv,dec_a,dec_b,A_log=al,dt_bias=dt,
                        scale=K**-0.5,ssm_states=ps,cache_indices=dec_indices,
                        num_v_heads=H,head_v_dim=V)
                    tensors.update(packed=packed,packed_state=ps)
                for name,value in tensors.items():
                    tensor[prefix+name]=value.detach().contiguous().cpu()
                cases.append(dict(heads=H,key=K,value=V,lengths=lengths,prefixes=prefixes,lower=lower,tuning=rows,physical_padding=args.physical_padding))
                print(index,H,K,V,lengths,lower,flush=True)
    save_file(tensor, str(args.output / "fixture.safetensors"))
    (args.output / "cases.json").write_text(json.dumps(cases,indent=2)+"\n")
    files = [source / "python/sglang/kernels/ops/attention/fla/kda.py",
             source / "python/sglang/srt/layers/attention/linear/kernels/kda_triton.py"]
    if args.physical_padding:
        files.append(source / "python/sglang/srt/layers/attention/linear/kda_backend.py")
    (args.output / "identity.json").write_text(json.dumps(dict(upstream=args.upstream_revision, source=identity,
        physical_padding=args.physical_padding,decode_padding_slot=args.decode_padding_slot,
        conv_width=args.conv_width,large_batches=args.large_batches,single_token_batches=args.single_token_batches,
        shapes=shapes,torch=torch.__version__,gpu=torch.cuda.get_device_name(),
        source_sha256={str(f.relative_to(source)):hashlib.sha256(f.read_bytes()).hexdigest() for f in files},
        fixture_sha256=hashlib.sha256((args.output/"fixture.safetensors").read_bytes()).hexdigest()),indent=2)+"\n")
    print("recorded",len(cases),"cases",flush=True)


if __name__ == "__main__":
    main()
