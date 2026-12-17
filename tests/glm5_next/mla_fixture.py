"""Freeze SGLang GLM MLA projections/absorption using real checkpoint TP shards.

Run on a claimed GPU: MODEL OUTPUT. No full-model reference is relaunched.
The original model's projection methods, post-loader, norms, linears and MLA
output core run unchanged; only the attention output is a supplied tensor.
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
from sglang.srt.layers import linear as L
from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.models.deepseek_v2 import DeepseekV2AttentionMLA
from sglang.srt.models.deepseek_common.deepseek_weight_loader import DeepseekV2WeightLoaderMixin
from sglang.srt.mem_cache.kv.layout.mla import MLAView
from sglang.srt.runtime_context import get_parallel, publish
from sglang.srt.server_args import prepare_server_args
sys.path.append(str(Path(__file__).resolve().parents[2] / "tools"))
from sglang_commit import SGLANG_COMMIT  # noqa: E402

pin = SGLANG_COMMIT
source = Path(os.environ["QVAC_GRID_TEST_UPSTREAM_SOURCE"])
assert subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip() == pin
files = ["python/sglang/srt/models/deepseek_v2.py",
         "python/sglang/srt/models/deepseek_common/deepseek_weight_loader.py",
         "python/sglang/srt/models/deepseek_common/attention_forward_methods/forward_mla.py",
         "python/sglang/srt/models/deepseek_common/attention_forward_methods/forward_mha.py",
         "python/sglang/srt/mem_cache/kv/layout/mla.py",
         "python/sglang/kernels/ops/gemm/fused_a_gemm.py",
         "python/sglang/srt/layers/layernorm.py", "python/sglang/srt/layers/linear.py"]
for name in files:
    assert (source / name).read_bytes() == subprocess.check_output(["git", "-C", str(source), "show", f"{pin}:{name}"])
model, out = map(Path, sys.argv[1:3])
nextn = len(sys.argv) == 4 and sys.argv[3] == "--nextn"
assert len(sys.argv) == 3 or nextn, "expected MODEL OUTPUT [--nextn]"
out.mkdir(parents=True, exist_ok=True)
root = json.loads((model / "config.json").read_text())
c = root["text_config"]
index = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
layer_id = c["num_hidden_layers"] if nextn else c["linear_attn_config"]["full_attn_layers"][0]
prefix = f"model.language_model.layers.{layer_id}.self_attn."
raw = {}
for name in index:
    if name.startswith(prefix):
        with safe_open(model / index[name], framework="pt", device="cpu") as f:
            raw[name] = f.get_tensor(name)
save_file(raw, str(out / "weights.safetensors"))
(out / "config.json").write_text(json.dumps(root))
torch.set_default_dtype(torch.bfloat16)
torch.backends.cuda.matmul.allow_tf32 = False
args = prepare_server_args(["--model-path", str(model), "--tp-size", "4"])
args.resolve_once()
publish(args, role="scheduler")
get_parallel().override_permanently(tp_group=None, attn_cp_size=1)
cases = []
with torch.inference_mode():
    for tp, rank in [(4, r) for r in range(4)] + [(1, 0), (2, 1)]:
        # Reference logical partition group; allocates no process group.
        L._resolve_linear_group = lambda *a, **kw: L._LogicalGroup(rank, tp)
        layer = DeepseekV2AttentionMLA.__new__(DeepseekV2AttentionMLA)
        torch.nn.Module.__init__(layer)
        layer.num_local_heads = heads = c["num_attention_heads"] // tp
        layer.dcp_size = 1
        layer.q_lora_rank, layer.kv_lora_rank = qr, kr = c["q_lora_rank"], c["kv_lora_rank"]
        qd, vd = c["qk_nope_head_dim"], c["v_head_dim"]
        layer.qk_nope_head_dim, layer.qk_rope_head_dim = qd, 0
        layer.qk_head_dim, layer.v_head_dim = qd, vd
        layer.fused_qkv_a_proj_with_mqa = L.ReplicatedLinear(c["hidden_size"], qr + kr, bias=False).cuda()
        layer.q_b_proj = L.ColumnParallelLinear(qr, c["num_attention_heads"] * qd, bias=False).cuda()
        layer.kv_b_proj = L.ColumnParallelLinear(kr, c["num_attention_heads"] * (qd + vd), bias=False).cuda()
        layer.o_proj = L.RowParallelLinear(c["num_attention_heads"] * vd, c["hidden_size"], bias=False,
                                          reduce_results=False).cuda()
        layer.q_a_layernorm = RMSNorm(qr, eps=c["rms_norm_eps"]).cuda()
        layer.kv_a_layernorm = RMSNorm(kr, eps=c["rms_norm_eps"]).cuda()
        layer.fused_qkv_a_proj_with_mqa.weight.copy_(torch.cat([raw[prefix + "q_a_proj.weight"], raw[prefix + "kv_a_proj_with_mqa.weight"]]))
        for name in ("q_b_proj", "kv_b_proj", "o_proj"):
            linear = getattr(layer, name)
            linear.weight.weight_loader(linear.weight, raw[prefix + name + ".weight"])
        for name in ("q_a_layernorm", "kv_a_layernorm"):
            getattr(layer, name).weight.copy_(raw[prefix + name + ".weight"])
        layer.has_fused_proj, layer.is_packed_weight = True, False
        layer._use_min_latency_fused_a_gemm = None
        layer.has_q_b_proj = True
        layer._q_b_proj_verified_shape = tuple(layer.q_b_proj.weight.shape) in {(2048, 2048), (4096, 2048)}
        layer._use_min_latency_q_b_gemm = None
        layer.fused_a_gemm_backend = "auto"
        layer.w_kc = layer.w_vc = None
        layer.w_scale = 1.0
        layer.use_deep_gemm_bmm = False
        layer.rotary_emb = None
        layer.current_attention_backend = "dsa"
        layer.skip_topk, layer.is_nextn = nextn, nextn
        selector = [layer.should_run_indexer(), layer.should_run_indexer(torch.empty(0, device="cuda"))]
        assert selector == [True, not nextn]
        layer.next_skip_topk = None
        fake = SimpleNamespace(config=SimpleNamespace(architectures=["Glm5NextForConditionalGeneration"],
                                                     num_hidden_layers=c["num_hidden_layers"]), quant_config=None,
                               model=SimpleNamespace(start_layer=0, end_layer=1, layers=[SimpleNamespace(self_attn=layer)],
                                                     decoder=SimpleNamespace(self_attn=layer)))
        DeepseekV2WeightLoaderMixin.post_load_weights(fake, is_nextn=nextn)
        values = {}
        values["indexer_selector"] = torch.tensor(selector, dtype=torch.bool)
        for length in (1, 8, 16, 17, 65, 257):
            torch.manual_seed(905350 + length)
            hidden = torch.randn(length, c["hidden_size"], device="cuda")
            a = layer.prepare_qkv_latent(hidden, None)
            q_lora = layer.q_a_layernorm(a[:, :qr])
            latent = layer.kv_a_layernorm(a[:, qr:])
            query = layer.q_b_proj_forward(q_lora)
            absorbed = torch.bmm(query.transpose(0, 1), layer.w_kc).transpose(0, 1)
            expanded = layer.kv_b_proj(latent)[0].view(length, heads, qd + vd)
            # Exercise the original cache reader's FP8 -> BF16 boundary before
            # the unchanged kv_b projection, with reordered physical rows.
            cache = MLAView.__new__(MLAView)
            cache.dtype = cache.store_dtype = torch.float8_e4m3fn
            cache.kv_lora_rank, cache.qk_rope_head_dim = kr, 0
            cache.layer_transfer_counter = None
            cache.kv_buffer = [latent.to(torch.float8_e4m3fn).unsqueeze(1)]
            loc = torch.arange(length - 1, -1, -1, device="cuda")
            cached, _ = cache.get_mla_kv_buffer(SimpleNamespace(layer_id=0), loc, torch.bfloat16)
            cached_expanded = layer.kv_b_proj(cached.squeeze(1))[0].view(length, heads, qd + vd)
            cached_latent = cache.get_key_buffer(0).index_select(0, loc).squeeze(1)
            attention = torch.randn(length, heads, kr, device="cuda")
            # Run the original full MLA core with an injected attention output;
            # this preserves its BMM out= strides and O projection.
            layer.attn_mqa = lambda *a, **kw: attention.flatten(1)
            output = layer.forward_absorb_core(None, None, absorbed, latent.unsqueeze(1),
                                              SimpleNamespace(), None, None, None, None)
            dense_attention = torch.randn(length, heads, vd, device="cuda")
            dense_output = layer.o_proj(dense_attention.flatten(1))[0]
            for name, t in dict(hidden=hidden, q_lora=q_lora, query=query, latent=latent,
                                absorbed=absorbed, expanded=expanded, cached_latent=cached_latent,
                                cached_expanded=cached_expanded, attention=attention, output=output,
                                dense_attention=dense_attention, dense_output=dense_output).items():
                values[f"case{length}.{name}"] = t.detach().cpu().contiguous().clone()
        file = f"tp{tp}-rank{rank}.safetensors"
        save_file(values, str(out / file))
        cases.append(dict(tp=tp, rank=rank, file=file, sha256=hashlib.sha256((out / file).read_bytes()).hexdigest()))
        print("recorded", tp, rank, flush=True)
        del layer
# TorchCheckpoint needs each response file's actual key names. Native opens
# the files through per-case directories so identical local keys stay local.
for r in cases:
    directory = out / f"tp{r['tp']}-rank{r['rank']}"
    directory.mkdir(exist_ok=True)
    with safe_open(out / r["file"], framework="pt", device="cpu") as f:
        keys = list(f.keys())
    (directory / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {k: "../" + r["file"] for k in keys}}))
weights = out / "weights"
weights.mkdir(exist_ok=True)
(weights / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {k: "../weights.safetensors" for k in raw}}))
(out / "identity.json").write_text(json.dumps(dict(upstream=pin, model=str(model), layer_id=layer_id, nextn=nextn, cases=cases,
    source_sha256={f: hashlib.sha256((source / f).read_bytes()).hexdigest() for f in files}), indent=2) + "\n")
