"""Record SGLang's static KDA bucket chain, including changing prefix snapshots."""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
import torch
from safetensors.torch import save_file
import sglang
from sglang.srt.layers.attention.linear.kda_prefill_graph import (
    KDAPrefillGraphMetadata, KDAPrefillTrackRows, kda_extend_in_graph)
from sglang.srt.layers.attention.linear.kernels.kda_triton import TritonKDAKernel
from sglang.kernels.ops.attention.fla import kda, chunk_intra
sys.path.append(str(Path(__file__).resolve().parents[2] / "tools"))
from sglang_commit import SGLANG_COMMIT  # noqa: E402

pin = SGLANG_COMMIT
source = Path(sglang.__file__).resolve().parents[2]
assert subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip() == pin
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("output",type=Path)
parser.add_argument("--flashinfer",action="store_true")
args=parser.parse_args()
wrapper=None
if args.flashinfer:
    from flashinfer.kda import RecurrentKDAPrefillWrapper
    wrapper=RecurrentKDAPrefillWrapper
root = args.output; root.mkdir(parents=True, exist_ok=True)
torch.manual_seed(621)
saved, cases = {}, []
kernels = {
    "kda_gate_chunk_cumsum_vector_kernel": kda.kda_gate_chunk_cumsum_vector_kernel,
    "chunk_kda_fwd_kernel_inter_solve_fused": chunk_intra.chunk_kda_fwd_kernel_inter_solve_fused,
    "chunk_kda_fwd_kernel_intra_sub_chunk": chunk_intra.chunk_kda_fwd_kernel_intra_sub_chunk,
    "_recompute_w_u_fwd_kernel": kda.recompute_w_u_fwd_kernel,
    "chunk_gla_fwd_kernel_o": kda.chunk_gla_fwd_kernel_o,
}
def tuning():
    records = []
    for name, kernel in kernels.items():
        while not hasattr(kernel, "cache") and hasattr(kernel, "fn"): kernel = kernel.fn
        for key, config in getattr(kernel, "cache", {}).items():
            numeric = []
            for value in key:
                if not isinstance(value, (int, bool)): break
                numeric.append(int(value))
            records.append(dict(kernel=name, key=numeric,
                config=dict(config.kwargs, num_warps=config.num_warps, num_stages=config.num_stages)))
    return records
for H, bucket, variants in [(h,b,v) for h in ((16,32) if args.flashinfer else (16,))
        for b,v in [(8, [[5], [3, 4]]), (128, [[63, 64], [65, 31]]),
                    (512, [[257, 129], [64, 65, 127]]), (1024, [[513, 257], [257, 63, 64]])]]:
    K = V = 128; C = H * (2*K+V)
    meta = KDAPrefillGraphMetadata.allocate(num_tokens=bucket, max_seqs_cap=128,
        track=True, cache_index_dtype=torch.int32, device="cuda",flashinfer_wrapper_cls=wrapper)
    for lengths in variants:
        n = len(lengths); total = sum(lengths); prefixes = [0 if i % 2 == 0 else 256 for i in range(n)]
        def rand(*shape, dtype=torch.bfloat16): return torch.randn(*shape, dtype=dtype, device="cuda") * 0.1
        inp = rand(bucket, C); a = rand(1, bucket, H*K); b = rand(1, bucket, H)
        al = rand(H, dtype=torch.float32); dt = rand(H*K, dtype=torch.float32)
        weight = rand(C, 4, dtype=torch.float32)
        conv = rand(10, 3, C); state = rand(10, H, V, K, dtype=torch.float32)
        for i, prefix in enumerate(prefixes):
            if not prefix: state[i+1].zero_()
        slots = torch.arange(1, n+1, dtype=torch.int32, device="cuda")
        track_lengths = [prefixes[i] + min(lengths[i], 65) if lengths[i] >= 64 else -1 for i in range(n)]
        dst = torch.arange(n+1, 2*n+1, dtype=torch.int64, device="cuda")
        chunks, finals, windows = [], [], []
        for i, tracked in enumerate(track_lengths):
            if tracked < 0: continue
            length = tracked-prefixes[i]
            if length % 64: chunks.append((i, length//64))
            else: finals.append(i)
            windows.append((i, length//64*64))
        rows = KDAPrefillTrackRows(chunk_rows=chunks, final_rows=finals,
            conv_rows=windows, conv_len=3, dst=dst)
        meta.fill(extend_seq_lens=lengths, cache_indices=slots,
            extend_prefix_lens=torch.tensor(prefixes, device="cuda"), track_rows=rows)
        layer = SimpleNamespace(layer_id=0,conv_weights=weight, bias=None, q_dim=H*K, k_dim=H*K, v_dim=H*V,
            head_q_dim=K, head_k_dim=K, head_v_dim=V, A_log=al, dt_bias=dt, lower_bound=-5.0)
        before_conv, before_state = conv.clone(), state.clone()
        output = kda_extend_in_graph(layer=layer, meta=meta, conv_pool=conv, ssm_states=state,
            kernel_dispatcher=TritonKDAKernel(), mixed_qkv=inp, a=a, b=b)
        prefix = f"case{len(cases)}."
        for name, value in dict(input=inp, a=a, b=b, al=al, dt=dt, weight=weight,
            conv=before_conv, state=before_state, conv_after=conv, state_after=state,
            output=output, packed=meta.packed, slots=slots,
            initial=meta.has_initial_state, track_dst=meta.track_dst).items():
            saved[prefix+name] = value.detach().cpu().contiguous()
        records = [] if args.flashinfer else tuning()
        static = None if args.flashinfer else kda._get_k3_recompute_w_u_config(inp, a, meta.cu_seqlens, K, V, 64)
        if static is not None:
            records.append(dict(kernel="_recompute_w_u_fwd_kernel", key=[H,K,V,64,1], config=static))
        cases.append(dict(bucket=bucket, lengths=lengths, prefixes=prefixes,
            track_lengths=track_lengths, track_slots=dst.cpu().tolist(), tuning=records,
            backend="flashinfer" if args.flashinfer else "triton"))
        print(f"Recorded {prefix} bucket={bucket} lengths={lengths}", flush=True)
save_file(saved, root/"fixture.safetensors")
(root/"model.safetensors.index.json").write_text(json.dumps(dict(
    weight_map={name: "fixture.safetensors" for name in saved})))
(root/"cases.json").write_text(json.dumps(cases))
(root/"identity.json").write_text(json.dumps(dict(pin=pin, cases=len(cases),
    sources={name:hashlib.sha256(subprocess.check_output(["git","-C",str(source),"show",f"{pin}:{name}"])).hexdigest()
        for name in ("python/sglang/srt/layers/attention/linear/kda_prefill_graph.py",
            "python/sglang/srt/layers/attention/linear/kda_flashinfer_prefill_graph.py")},
    fixture_sha256=hashlib.sha256((root/"fixture.safetensors").read_bytes()).hexdigest()), indent=2))
