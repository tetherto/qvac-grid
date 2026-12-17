"""Record SGLang KDA backend dispatch, verify scratch and accepted-state scatter.

With --nv-cutedsl (SM10x only), record the fused CuTe DSL verify instead:
the backend's live _can_run_dspark_cutedsl_mtp must accept every case and
_run_dspark_cutedsl_mtp must run (--linear-attn-verify-backend nv_cutedsl).
"""
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import torch
import sglang
from safetensors.torch import save_file
from sglang.srt.layers.attention.linear.kda_backend import KDAAttnBackend
from sglang.srt.layers.attention.linear.kernels.kda_triton import TritonKDAKernel
from sglang.srt.layers.attention.linear.utils import LinearAttnKernelBackend
from sglang.srt.environ import envs
from sglang.kernels.ops.mamba.mamba_state_scatter_triton import scatter_mamba_states_after_mtp_verify
sys.path.append(str(Path(__file__).resolve().parents[2] / "tools"))
from sglang_commit import SGLANG_COMMIT  # noqa: E402

pin = SGLANG_COMMIT
source = Path(sglang.__file__).resolve().parents[2]
assert source == Path(os.environ["QVAC_GRID_TEST_UPSTREAM_SOURCE"]).resolve(), "fixture must import the pinned checkout"
assert subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip() == pin
relative = "python/sglang/srt/layers/attention/linear/kda_backend.py"
assert (source/relative).read_bytes() == subprocess.check_output(["git", "-C", str(source), "show", f"{pin}:{relative}"])
assert not envs.SGLANG_OPT_FUSED_KDA_VERIFY.get(), "fixture requires pinned default KDA verification"
physical_padding = "--physical-padding" in sys.argv[2:]
nv_cutedsl = "--nv-cutedsl" in sys.argv[2:]
if nv_cutedsl:
    assert torch.cuda.get_device_capability()[0] == 10, "--nv-cutedsl records the SM10x CuTe path"
root = Path(sys.argv[1]); root.mkdir(parents=True, exist_ok=True)
cases = []
# Synthetic dimensions exercise both gates, short-chain reference dispatch,
# dense chains, trees and graph padding; include the checkpoint TP4 head shape.
shapes = [(n, t, w, 2, 64, 64, lower, False)
          for n in (1, 3) for t, w in ((2, 4), (3, 4), (4, 4), (8, 4), (4, 2), (4, 3))
          for lower in (None, -5.0)]
shapes += [(n, 4, 4, 2, 64, 64, lower, True) for n in (1, 3) for lower in (None, -5.0)]
shapes += [(n, 4, 4, 16, 128, 128, -5.0, False) for n in (1, 8)]
if nv_cutedsl:
    # Contract domain only: 128-wide heads, width 4, lower bound, chains, 2..8 drafts.
    shapes = [(n, t, 4, h, 128, 128, -5.0, False) for n in (1, 3, 8) for t in (2, 3, 4, 8) for h in (2, 16)]
for n, t, w, h, k, v, lower, tree in shapes:
    index = len(cases); layers = 2; rows = n + 1; slots = 2 * n + 3; channels = h * (2*k+v)
    record = dict(n=n, steps=t, width=w, heads=h, key=k, value=v, lower=lower,
                  tree=tree, layers=layers, variants=2)
    tensors = {}
    for variant in range(2):
        torch.manual_seed(19000 + 2*index + variant)
        def rand(*size, dtype=torch.bfloat16):
            return torch.randn(*size, device="cuda", dtype=dtype) * 0.1
        ids = torch.arange(1, n+1, device="cuda", dtype=torch.int32)
        if variant: ids = ids.flip(0)
        ids = torch.cat((ids, ids.new_tensor([-1])))
        inter_ids = torch.arange(rows, device="cuda", dtype=torch.int32)
        cu = torch.arange(rows+1, device="cuda", dtype=torch.int32) * t
        cu[-1] = n*t  # the reference graph padding has an empty query range
        state = rand(layers, slots, h, v, k, dtype=torch.float32)
        conv = rand(layers, slots, w-1, channels)
        initial_state, initial_conv = state.clone(), conv.clone()
        scratch = torch.full((layers, rows, t, h, v, k), -7.0, device="cuda", dtype=torch.float32)
        windows = torch.full((layers, rows, t, w-1, channels), -9.0, device="cuda", dtype=torch.bfloat16)
        qkv = rand(layers, rows*t, channels); a = rand(layers, rows*t, h*k); b = rand(layers, rows*t, h)
        weights = rand(layers, channels, w, dtype=torch.float32)
        al = rand(layers, h, dtype=torch.float32); dt = rand(layers, h*k, dtype=torch.float32)
        next_token = sibling = parent = None
        if tree:
            # Root 0 has children 1,2; node 1 has child 3.
            next_token = ids.new_tensor([[1,3,-1,-1]]).repeat(rows,1)
            sibling = ids.new_tensor([[-1,2,-1,-1]]).repeat(rows,1)
            parent = ids.new_full((rows,t),-1)
        caches = NS(temporal=state, conv=[conv], intermediate_ssm=scratch, intermediate_conv_window=[windows])
        per_layer = [NS(temporal=state[l], conv=[conv[l]], intermediate_ssm=scratch[l],
                        intermediate_conv_window=[windows[l]]) for l in range(layers)]
        backend = object.__new__(KDAAttnBackend)
        backend.forward_metadata = NS(query_start_loc=cu, mamba_cache_indices=ids,
            retrieve_next_token=next_token, retrieve_next_sibling=sibling, retrieve_parent_token=parent)
        backend.state_layer_cache = lambda l: per_layer[l]
        backend.req_to_token_pool = NS(size=n)
        backend.verify_intermediate_state_indices = inter_ids
        backend._fused_chain_verify_fn = None
        backend.accept_lens_pool = None
        if nv_cutedsl:
            ran = []
            run_cute = KDAAttnBackend._run_dspark_cutedsl_mtp
            backend._run_dspark_cutedsl_mtp = lambda **kw: ran.append(1) or run_cute(**kw)
            backend.kernel_dispatcher = NS(verify_backend=LinearAttnKernelBackend.NV_CUTEDSL,
                                           target_verify=TritonKDAKernel().target_verify)
        else:
            backend._can_run_dspark_cutedsl_mtp = lambda **kw: False
            backend.kernel_dispatcher = TritonKDAKernel()
        fb = NS(spec_info=NS(draft_token_num=t), ragged_verify_layout=None, req_pool_indices=inter_ids)
        outputs = []
        for l in range(layers):
            layer = NS(layer_id=l, conv_weights=weights[l], bias=None, q_dim=h*k, k_dim=h*k, v_dim=h*v,
                       num_q_heads=h, num_k_heads=h, num_v_heads=h, head_q_dim=k, head_k_dim=k,
                       head_v_dim=v, A_log=al[l], dt_bias=dt[l], lower_bound=lower)
            if physical_padding:
                from sglang.srt.model_executor.forward_mode import ForwardMode
                fb.forward_mode = ForwardMode.TARGET_VERIFY
                pad = t + 1
                padded = backend.forward_extend(layer, fb,
                    torch.cat((qkv[l], qkv.new_full((pad,channels),123))),
                    torch.cat((a[l], a.new_full((pad,h*k),123))).unsqueeze(0),
                    torch.cat((b[l], b.new_full((pad,h),123))).unsqueeze(0))
                assert torch.count_nonzero(padded[:, rows*t:]) == 0
                outputs.append(padded[:, :rows*t])
            else:
                outputs.append(backend._forward_target_verify(layer, fb, qkv[l], a[l], b[l]))
        if nv_cutedsl:
            assert len(ran) == layers, f"case {index}: pinned CuTe verify did not run"
        # Never inspect discarded padded-row output or parent links.
        output = torch.stack(outputs)[:, :, :n*t].contiguous()
        after_state, after_conv = state.clone(), conv.clone()
        last = torch.tensor([(i+variant) % t for i in range(n)] + [-1], device="cuda", dtype=torch.int64)
        track = torch.tensor([0 if (i+variant)%2 == 0 else -1 for i in range(n)] + [-1], device="cuda", dtype=torch.int64)
        dst = torch.arange(n+1, 2*n+2, device="cuda", dtype=torch.int64)
        scatter_mamba_states_after_mtp_verify(caches, ids, last, dst, track)
        data = dict(ids=ids, inter_ids=inter_ids, cu=cu, initial_state=initial_state, initial_conv=initial_conv,
                    qkv=qkv, a=a, b=b, weights=weights, al=al, dt=dt, output=output, scratch=scratch,
                    windows=windows, after_state=after_state, after_conv=after_conv, state=state, conv=conv,
                    last=last, track=track, dst=dst)
        if tree: data.update(next_token=next_token, sibling=sibling, parent=parent)
        tensors.update({f"v{variant}.{name}": x.cpu().contiguous() for name, x in data.items()})
    file = root / f"case{index}.safetensors"
    save_file(tensors, file)
    record["sha256"] = hashlib.sha256(file.read_bytes()).hexdigest()
    cases.append(record)
    print(index, record, flush=True)
(root / "cases.json").write_text(json.dumps(cases, indent=2) + "\n")
files = ["srt/environ.py", "srt/layers/attention/linear/kda_backend.py", "srt/layers/attention/linear/kernels/kda_triton.py",
         "kernels/ops/attention/linear/fused_kda_conv_recurrent_verify.py", "kernels/ops/mamba/mamba_state_scatter_triton.py",
         "kernels/ops/attention/kda_decode_mtp.py"]
(root / "identity.json").write_text(json.dumps(dict(pin=pin, torch=torch.__version__, gpu=torch.cuda.get_device_name(),
    physical_padding=physical_padding,nv_cutedsl=nv_cutedsl,
    cases=len(cases), source_sha256={f: hashlib.sha256((source/"python/sglang"/f).read_bytes()).hexdigest() for f in files}), indent=2) + "\n")
print("PASS", len(cases), "pinned KDA", "nv_cutedsl" if nv_cutedsl else "triton", "verify/commit fixtures", flush=True)
