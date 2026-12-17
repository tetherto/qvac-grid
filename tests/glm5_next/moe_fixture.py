"""SGLang SM90 NVFP4 TP-shard fixtures: router exact, routed output vs repeat spread.

MODEL OUTPUT_DIR; claim one GPU before invoking. All four TP4 rank shards
are independent layer differentials, not a four-rank serving measurement.
"""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from sglang.srt.layers.quantization.marlin_utils_fp4 import prepare_moe_nvfp4_layer_for_marlin, prepare_nvfp4_layer_for_marlin, apply_fp4_marlin_linear
from sglang.srt.layers.moe.topk import biased_grouped_topk_gpu
from sglang.srt.layers.moe.fused_moe_triton.fused_marlin_moe import fused_marlin_moe
from sglang.srt.layers.quantization.marlin_utils import marlin_make_workspace
from sglang.kernels.ops.gemm.tiny_gemm import tiny_gemm_bf16
from sglang.kernels.ops.gemm.bf16_fp32 import linear_bf16_fp32
from sglang.kernels.ops.activation.silu_and_mul_clamp import silu_and_mul_clamp
from sglang.kernels.ops.layernorm.mhc import hc_pre, hc_post, mhc_fused_post_pre
from sglang.srt.runtime_context import get_parallel
sys.path.append(str(Path(__file__).resolve().parents[2] / "tools"))
from sglang_commit import SGLANG_COMMIT  # noqa: E402

model, out = map(Path, sys.argv[1:3])
collector_sha256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
pin = SGLANG_COMMIT
source = Path(os.environ["QVAC_GRID_TEST_UPSTREAM_SOURCE"])
assert subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip() == pin
# Rank-local arithmetic fixtures allocate ordinary tensors, without a serving
# process group or symmetric-memory pool. This changes allocation only.
get_parallel().override_permanently(tp_group=None, attn_cp_size=1)
cfg = json.loads((model / "config.json").read_text())["text_config"]
index = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
layer_id = cfg["first_k_dense_replace"]
base = f"model.language_model.layers.{layer_id}.mlp."
experts, shared = cfg["n_routed_experts"], cfg["n_shared_experts"]
assert shared == 1  # fixture covers the checkpoint's resolved fused-shared mode
# The reference SM90 Marlin split-K reduces with atomics, so routed and shared
# outputs vary run to run. Each launch keeps five raw outputs and the
# coordinate-wise envelope (.lower/.upper) of ENVELOPE_REPEATS calls,
# the raw five included; the replay's spread criterion depends only on
# coordinate-wise minima and maxima, so the envelope stands for every call.
# The routed MoE's reduction order also depends on the work queued around
# the call, so its envelope spans ENVELOPE_REPEATS calls in each of
# ROUTED_CONTEXTS: back to back with fixed routing ("eager"), after
# recomputing the router as a forward does ("routed"), and replayed from one
# CUDA graph as decode does ("graph"). The eager calls give the raw outputs.
ENVELOPE_REPEATS = 1000
ROUTED_CONTEXTS = ("eager", "routed", "graph")

def envelope(store, name, value):
    if name in store:
        torch.minimum(store[name][0], value, out=store[name][0])
        torch.maximum(store[name][1], value, out=store[name][1])
    else:
        store[name] = (value.clone(), value.clone())

def read(name):
    with safe_open(model / index[name], framework="pt", device="cpu") as f:
        return f.get_tensor(name)

def shard(prefix, rank):
    ws, ss, gs = [], [], []
    for projection in ["gate_proj", "up_proj", "down_proj"]:
        p = prefix + projection
        dim = 1 if projection == "down_proj" else 0
        ws.append(read(p + ".weight").chunk(4, dim)[rank].contiguous())
        ss.append(read(p + ".weight_scale").chunk(4, dim)[rank].contiguous())
        gs.append(read(p + ".weight_scale_2").reshape(()))
    return torch.cat(ws[:2]), ws[2], torch.cat(ss[:2]), ss[2], torch.stack(gs[:2]), gs[2]

out.mkdir(parents=True, exist_ok=True)
records = []
for rank in range(4):
    path = out / f"rank{rank}.safetensors"
    rank_index = out / f"rank{rank}/model.safetensors.index.json"
    if path.is_file() and rank_index.is_file():
        with safe_open(path, framework="pt", device="cpu") as f:
            complete = "decoder128.streams_output.upper" in f.keys()
        if complete:
            records.append(dict(rank=rank, sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
            print(f"retained completed rank {rank}", flush=True)
            continue
    tensors = {}
    raw = [shard(base + f"experts.{e}.", rank) for e in range(experts)]
    raw.append(shard(base + "shared_experts.", rank))
    w13, w2, s13, s2, g13, g2 = [torch.stack([row[i] for row in raw]).cuda() for i in range(6)]
    del raw
    layer = SimpleNamespace(w13_weight=w13, w2_weight=w2, w13_weight_scale=s13,
        w2_weight_scale=s2, w13_weight_scale_2=g13[:, 0].contiguous(), w2_weight_scale_2=g2,
        quant_config=SimpleNamespace(group_size=16), moe_runner_config=SimpleNamespace(is_gated=True),
        intermediate_size_per_partition=cfg["moe_intermediate_size"]//4, params_dtype=torch.bfloat16)
    prepare_moe_nvfp4_layer_for_marlin(layer)
    # Release serialized storage, matching native ownership.
    del w13, w2, s13, s2, g13, g2
    gate = read(base + "gate.weight").cuda()
    bias = read(base + "gate.e_score_correction_bias").cuda()

    def route(x):
        logits = (tiny_gemm_bf16(x, gate, out_dtype=torch.float32) if x.shape[0] <= 16
                  else linear_bf16_fp32(x, gate))
        weights, ids = biased_grouped_topk_gpu(x, logits, bias, cfg["num_experts_per_tok"] + shared,
            cfg["norm_topk_prob"], cfg["n_group"], cfg["topk_group"], shared,
            cfg["routed_scaling_factor"], False)
        return logits, weights, ids

    def moe(x, logits, weights, ids):
        return fused_marlin_moe(x, layer.w13_weight, layer.w2_weight,
            layer.w13_weight_scale, layer.w2_weight_scale, logits, weights, ids,
            w1_global_scale=layer.w13_weight_scale_2, w2_global_scale=layer.w2_weight_scale_2,
            workspace=marlin_make_workspace(x.device, 4), num_bits=4, inplace=False,
            routed_scaling_factor=cfg["routed_scaling_factor"], clamp_limit=cfg["swiglu_limit"])

    def routed_calls(x, logits, weights, ids):
        # ENVELOPE_REPEATS outputs per ROUTED_CONTEXTS entry, in that order.
        # A graph output is overwritten by the next replay; consume it first.
        for _ in range(ENVELOPE_REPEATS):
            yield moe(x, logits, weights, ids)
        for repeat in range(ENVELOPE_REPEATS):
            recomputed = route(x)
            if repeat == 0:
                assert all(torch.equal(a, b) for a, b in zip(recomputed, (logits, weights, ids)))
            yield moe(x, *recomputed)
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(3):
                moe(x, logits, weights, ids)
        torch.cuda.current_stream().wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            static = moe(x, logits, weights, ids)
        for _ in range(ENVELOPE_REPEATS):
            graph.replay()
            yield static
        del graph, static
    boundary = {}
    for name in ["hc_attn_fn", "hc_attn_scale", "hc_attn_base", "hc_ffn_fn", "hc_ffn_scale", "hc_ffn_base",
                 "input_layernorm.weight", "post_attention_layernorm.weight"]:
        # The model's mHC Parameters are FP32 even when the serialized
        # checkpoint stores BF16; load_weights copies into that destination.
        dtype = torch.float32 if name.startswith("hc_") else torch.bfloat16
        boundary[name] = read(base.removesuffix("mlp.") + name).to(device="cuda", dtype=dtype)
    for label, dense_prefix in [("dense", "model.language_model.layers.0.mlp."), ("shared", base + "shared_experts.")]:
        w13, w2, s13, s2, g13, g2 = shard(dense_prefix, rank)
        linears = []
        for w, s, g in [(w13, s13, g13.max()), (w2, s2, g2)]:
            l = SimpleNamespace(weight=w.cuda(), weight_scale=s.cuda(), weight_global_scale=g.cuda(),
                params_dtype=torch.bfloat16, output_size_per_partition=w.shape[0],
                input_size_per_partition=w.shape[1]*2, quant_config=SimpleNamespace(group_size=16))
            prepare_nvfp4_layer_for_marlin(l)
            linears.append(l)
        for batch in [1, 17, 128]:
            gen = torch.Generator().manual_seed(174 + batch)
            x = torch.randn(batch, cfg["hidden_size"], generator=gen, dtype=torch.bfloat16).cuda()
            up, down = linears
            key, bounds = f"{label}{batch}.", {}
            # Dense layers are deterministic; the shared expert's split-K is atomic.
            for repeat in range(ENVELOPE_REPEATS if label == "shared" else 1):
                y = apply_fp4_marlin_linear(x, up.weight, up.weight_scale, up.weight_global_scale,
                    up.workspace, up.output_size_per_partition, up.input_size_per_partition)
                act = torch.empty(batch, y.shape[1]//2, device="cuda", dtype=x.dtype)
                silu_and_mul_clamp(y, act, cfg["swiglu_limit"])
                result = apply_fp4_marlin_linear(act, down.weight, down.weight_scale,
                    down.weight_global_scale, down.workspace, down.output_size_per_partition, down.input_size_per_partition)
                if repeat == 0:
                    tensors.update({key + "input": x.cpu(), key + "gate_up": y.cpu(), key + "act": act.cpu(), key + "output": result.cpu()})
                if label == "shared":
                    envelope(bounds, "gate_up", y); envelope(bounds, "output", result)
            for name, (lower, upper) in bounds.items():
                tensors.update({key + name + ".lower": lower.cpu(), key + name + ".upper": upper.cpu()})
    # Each collector invocation is a new reference process. The original run's
    # fixtures remain usable; subsequent launches additionally compose mHC.
    for label, batch in [("batch", b) for b in [1, 2, 4, 8, 16, 17, 64, 128, 512]] + [("decoder", b) for b in [1, 8, 16, 17, 128]]:
        key = f"{label}{batch}."
        gen = torch.Generator().manual_seed(83 + batch)
        x = torch.randn(batch, cfg["hidden_size"], generator=gen, dtype=torch.bfloat16).cuda()
        if label == "decoder":
            streams = torch.randn(batch, cfg["hc_mult"] * cfg["hidden_size"], generator=gen, dtype=torch.bfloat16).cuda()
            attn_input, comb, post, _ = hc_pre(streams, boundary["hc_attn_fn"], boundary["hc_attn_scale"],
                boundary["hc_attn_base"], cfg["hc_mult"], cfg["rms_norm_eps"], cfg["hc_eps"], cfg["hc_sinkhorn_iters"],
                out_norm_weight=boundary["input_layernorm.weight"], out_norm_eps=cfg["rms_norm_eps"])
            tensors.update({key+"streams":streams.cpu(), key+"attention_output":x.cpu(), key+"attention_input":attn_input.cpu(),
                key+"attention_combine":comb.cpu(), key+"attention_post":post.cpu()})
            if batch <= 16:
                residual, post, comb, x = mhc_fused_post_pre(x, streams.view(batch,cfg["hc_mult"],-1), post, comb.view(batch,cfg["hc_mult"],-1),
                    boundary["hc_ffn_fn"], boundary["hc_ffn_scale"], boundary["hc_ffn_base"], cfg["rms_norm_eps"],cfg["hc_eps"],cfg["hc_eps"],2.0,cfg["hc_sinkhorn_iters"],
                    norm_weight=boundary["post_attention_layernorm.weight"],norm_eps=cfg["rms_norm_eps"])
            else:
                residual = hc_post(x,streams,post,comb,cfg["hc_mult"]).view(batch,cfg["hc_mult"],-1)
                x, comb, post, _ = hc_pre(residual.flatten(1),boundary["hc_ffn_fn"],boundary["hc_ffn_scale"],boundary["hc_ffn_base"],
                    cfg["hc_mult"],cfg["rms_norm_eps"],cfg["hc_eps"],cfg["hc_sinkhorn_iters"],
                    out_norm_weight=boundary["post_attention_layernorm.weight"],out_norm_eps=cfg["rms_norm_eps"])
            tensors.update({key+"ffn_residual":residual.cpu(),key+"ffn_combine":comb.reshape(batch,cfg["hc_mult"],-1).cpu(),
                key+"ffn_post":post.reshape(batch,cfg["hc_mult"]).cpu()})
        logits, weights, ids = route(x)
        tensors.update({key+"input":x.cpu(), key+"logits":logits.cpu(), key+"weights":weights.cpu(), key+"ids":ids.cpu()})
        bounds = {}
        for repeat, y in enumerate(routed_calls(x, logits, weights, ids)):
            envelope(bounds, "output", y)
            if repeat < 5:
                tensors[key+f"output{repeat}"] = y.cpu()
            if label == "decoder":
                streams_output = hc_post(y,residual.flatten(1),post,comb,cfg["hc_mult"])
                envelope(bounds, "streams_output", streams_output)
                if repeat < 5:
                    tensors[key+f"streams_output{repeat}"] = streams_output.cpu()
        for name, (lower, upper) in bounds.items():
            tensors.update({key + name + ".lower": lower.cpu(), key + name + ".upper": upper.cpu()})
    path = out / f"rank{rank}.safetensors"
    save_file(tensors, path)
    (out / f"rank{rank}").mkdir(exist_ok=True)
    (out / f"rank{rank}/model.safetensors.index.json").write_text(json.dumps({"weight_map":{name:"../"+path.name for name in tensors}}))
    records.append(dict(rank=rank, sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    del layer, tensors, gate, bias, boundary
    torch.cuda.empty_cache()
    print(f"recorded rank {rank}", flush=True)
(out / "identity.json").write_text(json.dumps(dict(pin=pin, model=str(model), ranks=records,
    checkpoint_config_sha256=hashlib.sha256((model/"config.json").read_bytes()).hexdigest(),
    collector_sha256=collector_sha256,
    torch=torch.__version__, cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(),
    routed_repeats=5, envelope_repeats=ENVELOPE_REPEATS, routed_contexts=list(ROUTED_CONTEXTS)), indent=2)+"\n")
