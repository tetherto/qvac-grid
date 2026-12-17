"""Compose real target KDA projections, pinned verify dispatch and commit."""
from types import SimpleNamespace as NS
import torch
from sglang.srt.layers.attention.linear.kda_backend import KDAAttnBackend
from sglang.srt.layers.attention.linear.kernels.kda_triton import TritonKDAKernel
from sglang.kernels.ops.attention.linear.fused_kda_conv_recurrent_verify import fused_kda_conv_gating_verify
from sglang.kernels.ops.mamba.mamba_state_scatter_triton import (
    scatter_mamba_states_after_mtp_verify, fused_commit_track_indices,
)


def record(layer, cfg, rank, layer_id, data, cases):
    torch.set_grad_enabled(False)
    h = layer.local_num_heads
    d = cfg.linear_attn_config['head_dim']
    w = cfg.linear_attn_config['short_conv_kernel_size']
    channels = 3*h*d
    layer.attn.q_dim = layer.attn.k_dim = layer.attn.v_dim = h*d
    for name, p in layer.named_parameters():
        data[f'rank{rank}.param.{name}'] = p.detach().cpu().contiguous().clone()
    for n, width in ((1, 2), (3, 3), (8, 4)):
        index = len(cases)
        rows, slots = n+1, 2*n+3
        for variant in (0, 1):
            torch.manual_seed(24000 + 2*index + variant)
            req = torch.arange(1, n+1, device='cuda', dtype=torch.int64)
            if variant:
                req = req.flip(0)
            mapping = torch.tensor([0, *range(n, 0, -1)], device='cuda', dtype=torch.int64)
            ids = torch.cat([mapping[req].int(), torch.tensor([-1], device='cuda', dtype=torch.int32)])
            req = torch.cat([req, req.new_tensor([0])])
            intermediate = torch.arange(rows, device='cuda', dtype=torch.int32)
            cu = torch.arange(rows+1, device='cuda', dtype=torch.int32)*width
            cu[-1] = n*width
            state = torch.randn(slots, h, d, d, device='cuda', dtype=torch.float32)*0.1
            conv = torch.randn(slots, w-1, channels, device='cuda')*0.1
            initial_state, initial_conv = state.clone(), conv.clone()
            scratch = torch.full((rows, width, h, d, d), -7., device='cuda', dtype=torch.float32)
            windows = torch.full((rows, width, w-1, channels), -9., device='cuda')
            cache = NS(temporal=state, conv=[conv], intermediate_ssm=scratch, intermediate_conv_window=[windows])
            backend = object.__new__(KDAAttnBackend)
            backend.forward_metadata = NS(query_start_loc=cu, mamba_cache_indices=ids,
                retrieve_next_token=None, retrieve_next_sibling=None, retrieve_parent_token=None)
            backend.state_layer_cache = lambda _: cache
            backend.req_to_token_pool = NS(size=n)
            backend.verify_intermediate_state_indices = intermediate
            backend._fused_chain_verify_fn = fused_kda_conv_gating_verify
            backend._can_run_dspark_cutedsl_mtp = lambda **kw: False
            backend.accept_lens_pool = None
            backend.kernel_dispatcher = TritonKDAKernel()
            fb = NS(spec_info=NS(draft_token_num=width), ragged_verify_layout=None, req_pool_indices=req)
            hidden = torch.randn(rows*width, cfg.hidden_size, device='cuda')
            qkv, beta, a, g = layer.forward_qkvbfg_fused(hidden, fb)
            core = backend._forward_target_verify(layer.attn, fb, qkv, a.unsqueeze(0), beta.unsqueeze(0))
            # Padding has no output contract, as in CUDA graph replay.
            norm = layer.o_norm(core.clone(), g.reshape(rows*width, h, d))
            from sglang.srt.runtime_context import get_parallel
            with get_parallel().override(tp_group=None):
                output = layer.o_proj(norm.squeeze(0).flatten(-2))[0][:n*width]
            after_state, after_conv = state.clone(), conv.clone()
            accept_lens = torch.tensor([1+(i+variant)%width for i in range(n)]+[0], device='cuda', dtype=torch.int32)
            accept_index = torch.arange(rows*width, device='cuda', dtype=torch.int32).reshape(rows, width)
            accept_index[-1].fill_(-1)
            bases = torch.tensor([255-i%2 for i in range(n)]+[0], device='cuda', dtype=torch.int64)
            last, track = fused_commit_track_indices(accept_index, accept_lens, bases, width, 256)
            destinations = torch.tensor([n+1+i for i in range(n)]+[0], device='cuda', dtype=torch.int64)
            caches = NS(temporal=state.unsqueeze(0), conv=[conv.unsqueeze(0)],
                intermediate_ssm=scratch.unsqueeze(0), intermediate_conv_window=[windows.unsqueeze(0)])
            scatter_mamba_states_after_mtp_verify(caches, ids, last, destinations, track)
            values = dict(hidden=hidden, req=req, mapping=mapping, ids=ids, intermediate=intermediate, cu=cu,
                initial_state=initial_state, initial_conv=initial_conv, after_state=after_state, after_conv=after_conv,
                output=output, scratch=scratch, windows=windows, accept_lens=accept_lens, accept_index=accept_index,
                bases=bases, last=last, track=track, destinations=destinations, state=state, conv=conv)
            data.update({f'case{index}.v{variant}.{name}':x.detach().cpu().contiguous().clone()
                         for name,x in values.items()})
        cases.append(dict(rank=rank, tp_size=cfg.linear_attn_config['num_heads']//h, n=n, width=width, layer_id=layer_id))
        print('verify layer', index, rank, n, width, flush=True)
